"""Full experimental suite for CausalConformal-Edge on IEEE 33-bus & MV Oberrhein.

Runs 3 random seeds across:
  - case33bw (Normal & Distribution Shift)
  - mv_oberrhein 179-bus (Distribution Shift)
  - 3 Ablations on case33bw (Distribution Shift):
      1. w/o Causal (ERM + ACI + Safe-Proj)
      2. w/o ACI (Causal + Offline-CP + Safe-Proj)
      3. w/o Safe-Proj (Causal + PtO)

Saves:
  - results/metrics_summary.json
  - results/metrics_table.csv
  - results/trajectories_33_shift.npz
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from conformal_control import (
    AdaptiveConformalCalibrator,
    FastLinDistFlowController,
    IEEE1547DroopController,
    OfflineConformalCalibrator,
    V_MAX,
    V_MIN,
)
from grid_sim import DistributionGridBenchmark, EnvData
from models import (
    CNNBiLSTMForecaster,
    CausalInvariantEdgeNet,
    PatchTSTEdge,
    count_parameters,
    model_size_kb,
    train_causal_model,
    train_erm_model,
)

FEATURE_NAMES = [
    "irradiance",
    "temperature",
    "sin_hour",
    "cos_hour",
    "net_load_lag",
    "ev_curve",
    "tariff_proxy",
    "mobility_proxy",
]


def precompute_unctrl_voltages(bench: DistributionGridBenchmark, env: EnvData) -> np.ndarray:
    """Compute ground-truth uncontrolled AC voltages for an environment."""
    zero = np.zeros(bench.n_ctrl, dtype=float)
    T = len(env.y_net)
    V = np.zeros((T, len(bench.monitored_buses)), dtype=float)
    for t in range(T):
        v, _ = bench.evaluate_ac_voltage(
            env.p_load[t], env.q_load[t], env.p_pv[t],
            env.p_bg_load[t], env.q_bg_load[t],
            env.p_bg_sgen[t], env.q_bg_sgen[t],
            zero, zero,
        )
        V[t] = v
    return V


def predict_batch(model: torch.nn.Module, X: np.ndarray, scale: np.ndarray) -> Tuple[np.ndarray, float]:
    """Predict normalized net load, denormalize to MW, and return ms/sample latency."""
    torch.set_num_threads(1)
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        # Warmup
        _ = model(X_t[:1])
        t0 = time.perf_counter()
        # Time realistic single-step edge inference over first 100 steps
        n_time = min(100, len(X_t))
        for i in range(n_time):
            _ = model(X_t[i : i + 1])
        infer_ms = (time.perf_counter() - t0) / n_time * 1000.0
        y_hat_norm = model(X_t).numpy()
    return y_hat_norm * scale[None, :], infer_ms


def compute_voltage_scores(
    y_hat_mw: np.ndarray,
    env: EnvData,
    v_unctrl: np.ndarray,
    S_p: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal one-step voltage predictions and scalar nonconformity scores."""
    T = len(y_hat_mw)
    v_pred = np.zeros_like(v_unctrl)
    scores = np.zeros(T, dtype=float)
    v_pred[0] = v_unctrl[0]
    scores[0] = 0.0
    for t in range(1, T):
        dy = y_hat_mw[t] - env.y_net[t - 1]
        v_pred[t] = v_unctrl[t - 1] - S_p @ dy
        scores[t] = float(np.max(np.abs(v_unctrl[t] - v_pred[t])))
    return v_pred, scores


def evaluate_method(
    bench: DistributionGridBenchmark,
    env: EnvData,
    v_unctrl: np.ndarray,
    y_hat_mw: np.ndarray,
    val_scores: np.ndarray,
    mode: str,
    infer_ms: float,
    alpha: float = 0.05,
    aci_gamma: float = 0.04,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate a controller/calibrator pairing using exact nonlinear AC power flow."""
    T = len(env.y_net)
    n_m = len(bench.monitored_buses)
    V_ctrl = np.zeros((T, n_m), dtype=float)
    V_ctrl[0] = v_unctrl[0]
    q_hist = np.zeros((T, bench.n_ctrl), dtype=float)
    p_curt_hist = np.zeros((T, bench.n_ctrl), dtype=float)
    radii = np.zeros(T, dtype=float)
    covered = np.zeros(T, dtype=float)

    # Strictly causal voltage prediction
    v_pred, scores = compute_voltage_scores(y_hat_mw, env, v_unctrl, bench.S_p)

    # Instantiate controller and calibrator
    droop = IEEE1547DroopController(bench.q_max_mvar, damping=0.5)
    droop.reset()
    qp = FastLinDistFlowController(
        bench.S_p,
        bench.S_q,
        bench.q_max_mvar,
        bench.p_curt_max_mw,
        w_q=0.02,
        w_curt=1.25,
        w_viol=35000.0,
        ac_margin=0.0008,
    )
    off_cp = OfflineConformalCalibrator(alpha=alpha)
    off_cp.calibrate(val_scores[1:])
    aci = AdaptiveConformalCalibrator(alpha=alpha, gamma=aci_gamma, buffer_size=48)
    aci.initialize(val_scores[1:])

    ctrl_bus_pos = [int(np.where(bench.monitored_buses == b)[0][0]) for b in bench.ctrl_buses]
    ctrl_times = []

    for t in range(1, T):
        t0 = time.perf_counter()
        if mode == "no_control":
            q_inv = np.zeros(bench.n_ctrl)
            p_curt = np.zeros(bench.n_ctrl)
            radii[t] = 0.0
            covered[t] = 0.0
        elif mode == "droop":
            # Realistic closed-loop local Volt-VAR measurement (previous achieved bus voltage)
            q_inv, p_curt = droop.act(V_ctrl[t - 1, ctrl_bus_pos])
            radii[t] = 0.0
            covered[t] = 0.0
        elif mode == "pto":
            q_inv, p_curt = qp.act(v_pred[t], q_tube=0.0, p_pv_avail=env.p_pv[t])
            radii[t] = 0.0
            covered[t] = float(scores[t] <= 0.0)
        elif mode == "offline_cp":
            r = off_cp.get_radius()
            q_inv, p_curt = qp.act(v_pred[t], q_tube=r, p_pv_avail=env.p_pv[t])
            radii[t] = r
            covered[t] = float(off_cp.update(scores[t]))
        elif mode == "aci_safe":
            r = aci.get_radius()
            q_inv, p_curt = qp.act(v_pred[t], q_tube=r, p_pv_avail=env.p_pv[t])
            radii[t] = r
            covered[t] = float(aci.update(scores[t]))
        else:
            raise ValueError(mode)
        ctrl_times.append((time.perf_counter() - t0) * 1000.0)

        q_hist[t] = q_inv
        p_curt_hist[t] = p_curt
        if mode == "no_control":
            V_ctrl[t] = v_unctrl[t]
        else:
            v_ac, _ = bench.evaluate_ac_voltage(
                env.p_load[t], env.q_load[t], env.p_pv[t],
                env.p_bg_load[t], env.q_bg_load[t],
                env.p_bg_sgen[t], env.q_bg_sgen[t],
                q_inv, p_curt,
            )
            V_ctrl[t] = v_ac

    # Focus evaluation metrics on active period (if shift env, compute both overall and post-onset)
    # Using full test window keeps comparisons fair and shows recovery!
    eval_sl = slice(1, T)
    if np.any(env.shift_mask > 0.5):
        onset = int(np.argmax(env.shift_mask > 0.5))
        shift_sl = slice(onset, T)
    else:
        shift_sl = eval_sl

    rmse_mw = float(np.sqrt(np.mean((y_hat_mw[shift_sl] - env.y_net[shift_sl]) ** 2)))
    rmse_pct = float(rmse_mw / bench.norm_scale * 100.0)

    v_eval = V_ctrl[shift_sl]
    bus_viol = float(np.mean((v_eval < V_MIN) | (v_eval > V_MAX)) * 100.0)
    step_viol = float(np.mean(np.any((v_eval < V_MIN) | (v_eval > V_MAX), axis=1)) * 100.0)
    dev_hi = np.maximum(v_eval - V_MAX, 0.0)
    dev_lo = np.maximum(V_MIN - v_eval, 0.0)
    max_dev_pu = float(np.max(np.maximum(dev_hi, dev_lo)))
    mean_dev_milli = float(np.mean(dev_hi + dev_lo) * 1000.0)

    pv_total = float(np.sum(env.p_pv[shift_sl])) + 1e-9
    curt_pct = float(np.sum(p_curt_hist[shift_sl]) / pv_total * 100.0)
    q_rms = float(np.sqrt(np.mean(q_hist[shift_sl] ** 2)))

    cov_pct = float(np.mean(covered[shift_sl]) * 100.0) if mode in ("offline_cp", "aci_safe") else 0.0
    mean_rad_milli = float(np.mean(radii[shift_sl]) * 1000.0) if mode in ("offline_cp", "aci_safe") else 0.0
    ctrl_ms = float(np.mean(ctrl_times)) if ctrl_times else 0.0

    metrics = {
        "rmse_pct": rmse_pct,
        "coverage_pct": cov_pct,
        "radius_mp_u": mean_rad_milli,
        "bus_viol_pct": bus_viol,
        "step_viol_pct": step_viol,
        "max_dev_pu": max_dev_pu,
        "mean_dev_mp_u": mean_dev_milli,
        "curt_pct": curt_pct,
        "q_rms_mvar": q_rms,
        "infer_ms": infer_ms,
        "ctrl_ms": ctrl_ms,
        "total_ms": infer_ms + ctrl_ms,
    }
    traj = {
        "v_min": np.min(V_ctrl, axis=1),
        "v_max": np.max(V_ctrl, axis=1),
        "radii": radii,
        "covered": covered,
        "scores": scores,
        "shift_mask": env.shift_mask,
    }
    return metrics, traj


def run_single_seed(grid_name: str, seed: int, save_traj: bool = False):
    print(f"\n=== Grid: {grid_name} | Seed: {seed} ===")
    bench = DistributionGridBenchmark(grid_name, seed=seed)
    lin_mae = bench.verify_linearization()
    train_envs, val_env, test_normal, test_shift = bench.build_dataset(
        seed=seed, n_train_days=10, n_val_days=3, n_test_days=6
    )

    scale = bench.pv_cap_mw.astype(np.float32)
    X_train_list = [e.X for e in train_envs]
    y_train_list = [e.y_net / scale[None, :] for e in train_envs]
    X_val = val_env.X
    y_val = val_env.y_net / scale[None, :]

    in_f = X_val.shape[-1]
    out_d = bench.n_ctrl
    seq_len = X_val.shape[1]

    # Train 4 models: CNN-BiLSTM, PatchTST, ERM-EdgeNet (same arch w/o causal loss), CausalInvariantEdgeNet
    cnn = train_erm_model(
        CNNBiLSTMForecaster(in_f, out_d, hidden=32),
        X_train_list, y_train_list, X_val, y_val, epochs=55, lr=2.5e-3, seed=seed,
    )
    patch = train_erm_model(
        PatchTSTEdge(in_f, out_d, seq_len=seq_len, patch_len=4, stride=2, d_model=32, nhead=4, num_layers=2),
        X_train_list, y_train_list, X_val, y_val, epochs=55, lr=2e-3, seed=seed,
    )
    erm_same = train_erm_model(
        CausalInvariantEdgeNet(in_f, out_d, seq_len=seq_len, hidden=32, z_dim=24),
        X_train_list, y_train_list, X_val, y_val, epochs=55, lr=2.5e-3, seed=seed,
    )
    causal_net, causal_info = train_causal_model(
        CausalInvariantEdgeNet(in_f, out_d, seq_len=seq_len, hidden=32, z_dim=24),
        X_train_list, y_train_list, X_val, y_val,
        epochs=65, lr=2.5e-3, lambda_inv=2.0, lambda_orth=0.15,
        lambda_gate=0.0, lambda_spu_var=0.18, seed=seed,
    )

    disp_str = ", ".join(f"{n}:{d:.2f}" for n, d in zip(FEATURE_NAMES, causal_info["slope_dispersion"]))
    print(f"  Ridge slope disp.   : {disp_str}")
    gate_str = ", ".join(f"{n}:{g:.2f}" for n, g in zip(FEATURE_NAMES, causal_info["gate_weights"]))
    print(f"  Learned causal gates: {gate_str}")

    model_meta = {
        "CNN-BiLSTM": {"params": count_parameters(cnn), "size_kb": model_size_kb(cnn)},
        "PatchTST": {"params": count_parameters(patch), "size_kb": model_size_kb(patch)},
        "ERM-EdgeNet": {"params": count_parameters(erm_same), "size_kb": model_size_kb(erm_same)},
        "CausalConformal-Edge": {"params": count_parameters(causal_net), "size_kb": model_size_kb(causal_net)},
    }

    # Precompute uncontrolled AC voltages
    v_val_unctrl = precompute_unctrl_voltages(bench, val_env)
    v_norm_unctrl = precompute_unctrl_voltages(bench, test_normal)
    v_shift_unctrl = precompute_unctrl_voltages(bench, test_shift)

    # Validation predictions & calibration scores
    yhat_val = {}
    val_scores = {}
    for mname, model in [("cnn", cnn), ("patch", patch), ("erm", erm_same), ("causal", causal_net)]:
        yh, _ = predict_batch(model, X_val, scale)
        yhat_val[mname] = yh
        _, vs = compute_voltage_scores(yh, val_env, v_val_unctrl, bench.S_p)
        val_scores[mname] = vs

    regimes = [("Normal", test_normal, v_norm_unctrl)] if grid_name == "case33bw" else []
    regimes.append(("Shift", test_shift, v_shift_unctrl))

    seed_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    saved_trajs: Dict[str, np.ndarray] = {}

    for rname, env, v_un in regimes:
        preds = {}
        inf_ms = {}
        for mname, model in [("cnn", cnn), ("patch", patch), ("erm", erm_same), ("causal", causal_net)]:
            yh, ms = predict_batch(model, env.X, scale)
            preds[mname] = yh
            inf_ms[mname] = ms

        configs = [
            ("No Control", "causal", "no_control"),
            ("IEEE-1547 Droop", "causal", "droop"),
            ("CNN-BiLSTM + PtO", "cnn", "pto"),
            ("PatchTST + PtO", "patch", "pto"),
            ("PatchTST + Offline-CP", "patch", "offline_cp"),
            ("CausalConformal-Edge (Ours)", "causal", "aci_safe"),
        ]
        if grid_name == "case33bw" and rname == "Shift":
            configs.extend([
                ("Abl: w/o Causal (ERM+ACI)", "erm", "aci_safe"),
                ("Abl: w/o ACI (Causal+OffCP)", "causal", "offline_cp"),
                ("Abl: w/o Safe-Proj (Causal+PtO)", "causal", "pto"),
            ])

        res_r = {}
        for label, mname, mode in configs:
            m, tr = evaluate_method(
                bench, env, v_un, preds[mname], val_scores[mname],
                mode=mode, infer_ms=0.0 if mode in ("no_control", "droop") else inf_ms[mname],
                alpha=0.05, aci_gamma=0.025,
            )
            res_r[label] = m
            print(
                f"  [{rname:6s}] {label:32s} | RMSE={m['rmse_pct']:5.1f}% | "
                f"Cov={m['coverage_pct']:5.1f}% | r={m['radius_mp_u']:4.1f}mp | "
                f"StepV={m['step_viol_pct']:5.1f}% | BusV={m['bus_viol_pct']:4.2f}% | "
                f"Curt={m['curt_pct']:4.2f}% | Q={m['q_rms_mvar']:.3f} | t={m['total_ms']:4.2f}ms"
            )
            if save_traj and grid_name == "case33bw" and rname == "Shift":
                key = label.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").replace("+", "p").replace(":", "")
                for k_arr, v_arr in tr.items():
                    saved_trajs[f"{key}__{k_arr}"] = v_arr

        seed_results[rname] = res_r

    if save_traj and saved_trajs:
        np.savez("results/trajectories_33_shift.npz", **saved_trajs)

    return seed_results, model_meta, causal_info, lin_mae


def aggregate_and_save(all_runs, model_meta, gate_records, lin_maes):
    summary = {
        "linearization_mae_pu": lin_maes,
        "model_meta": model_meta,
        "learned_causal_gates_mean": {},
        "results": {},
    }
    for gname, gates in gate_records.items():
        arr = np.array([g["gate_weights"] for g in gates])
        summary["learned_causal_gates_mean"][gname] = {
            f: {"mean": float(arr[:, i].mean()), "std": float(arr[:, i].std())}
            for i, f in enumerate(FEATURE_NAMES)
        }

    rows = []
    for gname, seed_list in all_runs.items():
        summary["results"][gname] = {}
        regimes = seed_list[0].keys()
        for rname in regimes:
            summary["results"][gname][rname] = {}
            methods = seed_list[0][rname].keys()
            for method in methods:
                m_keys = seed_list[0][rname][method].keys()
                agg = {}
                row = {"grid": gname, "regime": rname, "method": method}
                for mk in m_keys:
                    vals = [s[rname][method][mk] for s in seed_list]
                    agg[mk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
                    row[f"{mk}_mean"] = float(np.mean(vals))
                    row[f"{mk}_std"] = float(np.std(vals))
                summary["results"][gname][rname][method] = agg
                rows.append(row)

    os.makedirs("results", exist_ok=True)
    with open("results/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(rows).to_csv("results/metrics_table.csv", index=False)
    print("\nSaved results/metrics_summary.json and results/metrics_table.csv")


def main():
    seeds = [42, 43, 44]
    all_runs = {"case33bw": [], "mv_oberrhein": []}
    gate_records = {"case33bw": [], "mv_oberrhein": []}
    lin_maes = {}
    model_meta = {}

    for gname in ["case33bw", "mv_oberrhein"]:
        for idx, seed in enumerate(seeds):
            res, mmeta, cinfo, lmae = run_single_seed(
                gname, seed, save_traj=(gname == "case33bw" and idx == 0)
            )
            all_runs[gname].append(res)
            gate_records[gname].append(cinfo)
            lin_maes[gname] = lmae
            model_meta[gname] = mmeta

    aggregate_and_save(all_runs, model_meta, gate_records, lin_maes)


if __name__ == "__main__":
    main()
