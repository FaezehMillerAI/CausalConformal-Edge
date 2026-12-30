"""Generate 4 publication-grade IEEE vector PDF figures from experiment outputs.

Outputs in results/figures/:
  - fig1_architecture.pdf
  - fig2_shift_trajectory.pdf
  - fig3_ablation_comparison.pdf
  - fig4_edge_efficiency.pdf
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


# Clean IEEE-style typography & colorblind-safe palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#5C636A"
C_DARK = "#1F2937"


def make_fig1_architecture(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle, fc, ec, title_color="#111827", lw=1.1):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=5.8, color="#374151", linespacing=1.18)

    def arrow(x1, y1, x2, y2, color=C_DARK, style="-|>", rad=0.0, ls="-"):
        a = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle=f"{style},head_width=2.6,head_length=3.2",
            linewidth=1.05, color=color, linestyle=ls,
        )
        ax.add_patch(a)

    # Outer edge gateway dashed box
    edge_bg = FancyBboxPatch(
        (20.0, 8.2), 58.6, 18.8,
        boxstyle="round,pad=0.4,rounding_size=1.5",
        facecolor="#F8FAFC", edgecolor="#64748B", linewidth=0.9, linestyle="--",
    )
    ax.add_patch(edge_bg)
    ax.text(49.3, 25.9, "IoT Edge Gateway (Single-Thread CPU, < 1 ms/step)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="#334155")

    # Stage 0: Input Telemetry
    box(1.0, 11.4, 15.2, 10.6,
        "Edge Telemetry",
        "NWP weather, lag load\n+ spurious proxies\n(tariff, mobility)",
        "#EEF2FF", "#4F46E5")

    # Stage 1: Causal Invariant Encoder
    box(21.5, 11.4, 15.5, 10.6,
        "1. Causal Encoder",
        "Soft gate + IRM\nSplit ($z^{\\mathrm{inv}}$, $z^{\\mathrm{spu}}$)\nPredict $\\hat{y}_t$ from $z^{\\mathrm{inv}}$",
        "#E0F2FE", C_BLUE)

    # Stage 2: Online ACI
    box(41.5, 11.4, 15.5, 10.6,
        "2. Physics-Space ACI",
        "Voltage residual $s_t$\nOnline $\\alpha_t$ update\nSafety radius $q_t$",
        "#FEF3C7", C_YELLOW)

    # Stage 3: Safe LinDistFlow QP
    box(61.5, 11.4, 15.5, 10.6,
        "3. Safe Projection",
        "LinDistFlow QP\nEnforce [0.95, 1.05] pu\nover tube $[-q_t, +q_t]$",
        "#DCFCE7", C_GREEN)

    # Stage 4: Physical Grid
    box(82.3, 11.4, 16.5, 10.6,
        "Distribution Grid",
        "Smart inverters\n($Q_{\\mathrm{inv}}$, $P_{\\mathrm{curt}}$)\nExact AC power flow",
        "#FEE2E2", C_ORANGE)

    # Forward arrows
    arrow(16.6, 16.7, 21.1, 16.7)
    arrow(37.4, 16.7, 41.1, 16.7)
    arrow(57.4, 16.7, 61.1, 16.7)
    arrow(77.4, 16.7, 81.9, 16.7)

    # Labels cleanly above arrows
    ax.text(18.85, 18.0, "$X_t$", ha="center", fontsize=6.4, color=C_DARK)
    ax.text(39.25, 18.0, "$\\hat{y}_t$", ha="center", fontsize=6.4, color=C_DARK)
    ax.text(59.25, 18.0, "$q_t$", ha="center", fontsize=6.4, color=C_DARK)
    ax.text(79.65, 18.0, "$u_t^*$", ha="center", fontsize=6.4, color=C_DARK)

    # Feedback loop: physical voltage & net load back to ACI and Telemetry
    ax.plot([90.5, 90.5, 49.25, 49.25], [11.0, 3.6, 3.6, 10.9], color=C_GRAY, linewidth=0.95, zorder=1)
    arrow(49.25, 8.8, 49.25, 11.0, color=C_GRAY)
    ax.plot([49.25, 8.6, 8.6], [3.6, 3.6, 10.9], color=C_GRAY, linewidth=0.95, linestyle=":", zorder=1)
    arrow(8.6, 8.8, 8.6, 11.0, color=C_GRAY, ls=":")
    ax.text(69.8, 2.0, "Real-time feedback: measured voltage $v_{t-1}$ and residual $s_{t-1}$ (no future leakage)",
            ha="center", va="center", fontsize=5.9, color="#374151")
    ax.text(28.9, 2.0, "Closed-loop state history", ha="center", va="center", fontsize=5.8, color="#4B5563")

    # Small side notes with opaque background so feedback line never crosses text
    note_kw = dict(ha="center", fontsize=5.4, style="italic",
                   bbox=dict(boxstyle="square,pad=0.12", fc="#F8FAFC", ec="none"))
    ax.text(29.25, 9.6, "Multi-env IRM (offline)", color=C_BLUE, **note_kw)
    ax.text(49.25, 9.6, "Distribution-free", color="#B45309", **note_kw)
    ax.text(69.25, 9.6, "IEEE 1547 limits", color="#047857", **note_kw)

    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig2_shift_trajectory(npz_path: str, out_path: str) -> None:
    data = np.load(npz_path)
    keys = list(data.keys())

    def get(prefix, field):
        matches = [k for k in keys if k.startswith(prefix) and k.endswith(f"__{field}")]
        if not matches:
            raise KeyError(f"No key for {prefix} / {field} in {keys[:10]}")
        return data[matches[0]]

    shift_mask = get("No_Control", "shift_mask")
    T = len(shift_mask)
    days = np.arange(T) / 96.0
    onset_day = float(np.argmax(shift_mask > 0.5)) / 96.0 if np.any(shift_mask > 0.5) else 1.5

    # Show zoomed 5-day window covering pre-shift -> shift onset -> active shift recovery
    s_idx = max(0, int(np.argmax(shift_mask > 0.5)) - 96)
    e_idx = min(T, s_idx + 5 * 96)
    sl = slice(s_idx, e_idx)
    x = days[sl]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.52, 3.65), sharex=True,
                                    gridspec_kw={"height_ratios": [1.35, 1.0]})

    # (a) Voltage envelope (min & max across all 32 monitored buses)
    ax1.axhspan(0.95, 1.05, color="#E2E8F0", alpha=0.45, label="Safe band [0.95, 1.05]")
    ax1.axhline(1.05, color=C_DARK, linestyle="--", linewidth=0.75)
    ax1.axhline(0.95, color=C_DARK, linestyle="--", linewidth=0.75)
    ax1.axvline(onset_day, color=C_ORANGE, linestyle=":", linewidth=1.0)

    # No Control
    nc_lo = get("No_Control", "v_min")[sl]
    nc_hi = get("No_Control", "v_max")[sl]
    ax1.plot(x, nc_hi, color="#9CA3AF", linewidth=0.8, alpha=0.9, label="No Control")
    ax1.plot(x, nc_lo, color="#9CA3AF", linewidth=0.8, alpha=0.9)

    # PatchTST + PtO
    pt_lo = get("PatchTST_p_PtO", "v_min")[sl]
    pt_hi = get("PatchTST_p_PtO", "v_max")[sl]
    ax1.plot(x, pt_hi, color=C_ORANGE, linewidth=0.95, linestyle="-.", label="PatchTST + PtO")
    ax1.plot(x, pt_lo, color=C_ORANGE, linewidth=0.95, linestyle="-.")

    # Ours
    ou_lo = get("CausalConformal-Edge_Ours", "v_min")[sl]
    ou_hi = get("CausalConformal-Edge_Ours", "v_max")[sl]
    ax1.plot(x, ou_hi, color=C_BLUE, linewidth=1.25, label="CausalConformal-Edge")
    ax1.plot(x, ou_lo, color=C_BLUE, linewidth=1.25)

    ax1.text(onset_day + 0.05, 1.073, "Shift onset", fontsize=6.0, color=C_ORANGE, va="top")
    ax1.set_ylabel("Bus Voltage (p.u.)")
    ax1.set_ylim(0.915, 1.080)
    ax1.set_title("(a) Feeder Min/Max Voltage Envelope (IEEE 33-Bus)", pad=3)
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92,
               borderpad=0.25, handlelength=1.2, fontsize=5.6, columnspacing=0.8)
    ax1.grid(True)

    # (b) Rolling 48-step (12-hour) empirical conformal coverage
    def rolling_cov(arr, w=48):
        kernel = np.ones(w) / w
        out = np.convolve(arr, kernel, mode="same") * 100.0
        # Edge fix
        for i in range(min(w, len(arr))):
            lo = max(0, i - w // 2)
            hi = min(len(arr), i + w // 2 + 1)
            out[i] = np.mean(arr[lo:hi]) * 100.0
        return out

    cov_off = rolling_cov(get("PatchTST_p_Offline-CP", "covered"))[sl]
    cov_aci = rolling_cov(get("CausalConformal-Edge_Ours", "covered"))[sl]

    ax2.axhline(95.0, color=C_DARK, linestyle="--", linewidth=0.8, label="Target (95%)")
    ax2.axvline(onset_day, color=C_ORANGE, linestyle=":", linewidth=1.0)
    ax2.plot(x, cov_off, color=C_ORANGE, linewidth=1.1, linestyle="-.", label="PatchTST + Offline-CP")
    ax2.plot(x, cov_aci, color=C_BLUE, linewidth=1.3, label="CausalConformal-Edge (ACI)")
    ax2.set_ylabel("Rolling Coverage (%)")
    ax2.set_xlabel("Test Horizon (Days)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 12-Hour Rolling Empirical Coverage Under Shift", pad=3)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, borderpad=0.25, fontsize=5.8)
    ax2.grid(True)

    plt.tight_layout(h_pad=0.6)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig3_ablation_comparison(summary_path: str, out_path: str) -> None:
    with open(summary_path) as f:
        s = json.load(f)

    r33 = s["results"]["case33bw"]["Shift"]
    r179 = s["results"]["mv_oberrhein"]["Shift"]

    labels_ab = [
        ("No\nCtrl", "No Control", "#9CA3AF"),
        ("IEEE\nDroop", "IEEE-1547 Droop", "#64748B"),
        ("CNN-BiL.\n+ PtO", "CNN-BiLSTM + PtO", C_YELLOW),
        ("PatchTST\n+ PtO", "PatchTST + PtO", C_ORANGE),
        ("PatchTST\n+ OffCP", "PatchTST + Offline-CP", C_PURPLE),
        ("w/o\nCausal", "Abl: w/o Causal (ERM+ACI)", C_SKY),
        ("w/o\nACI", "Abl: w/o ACI (Causal+OffCP)", "#8B5CF6"),
        ("w/o\nSafe", "Abl: w/o Safe-Proj (Causal+PtO)", "#FB7185"),
        ("Ours\n(Full)", "CausalConformal-Edge (Ours)", C_BLUE),
    ]

    x = np.arange(len(labels_ab))
    step_means = [r33[k]["step_viol_pct"]["mean"] for _, k, _ in labels_ab]
    step_stds = [r33[k]["step_viol_pct"]["std"] for _, k, _ in labels_ab]
    colors = [c for _, _, c in labels_ab]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.45),
                                    gridspec_kw={"width_ratios": [1.65, 1.0]})

    bars = ax1.bar(x, step_means, yerr=step_stds, color=colors, edgecolor="#1F2937",
                   linewidth=0.45, capsize=2.0, error_kw={"linewidth": 0.7})
    ax1.axhline(5.0, color=C_GREEN, linestyle="--", linewidth=0.9, label="Target alpha = 5%")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for l, _, _ in labels_ab], fontsize=6.2)
    ax1.set_ylabel("Step Voltage Violation Rate (%)")
    ax1.set_title("(a) IEEE 33-Bus Distribution Shift & Ablations", pad=4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax1.grid(axis="y")
    ax1.set_ylim(0, max(m + sd for m, sd in zip(step_means, step_stds)) + 7.5)

    for b, v, sd in zip(bars, step_means, step_stds):
        ax1.text(b.get_x() + b.get_width() / 2, v + sd + 0.8, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_DARK)

    # Panel (b): Learned causal gate weights vs spurious features
    gates = s["learned_causal_gates_mean"]["case33bw"]
    feat_order = [
        ("irradiance", "Irradiance*", C_GREEN),
        ("temperature", "Temp.*", C_GREEN),
        ("sin_hour", "sin(h)*", C_GREEN),
        ("cos_hour", "cos(h)*", C_GREEN),
        ("net_load_lag", "Load lag*", C_GREEN),
        ("ev_curve", "EV profile*", C_GREEN),
        ("tariff_proxy", "Tariff (spu.)", C_ORANGE),
        ("mobility_proxy", "Mobility (spu.)", C_ORANGE),
    ]
    y_pos = np.arange(len(feat_order))
    g_means = [gates[k]["mean"] for k, _, _ in feat_order]
    g_stds = [gates[k]["std"] for k, _, _ in feat_order]
    g_cols = [c for _, _, c in feat_order]

    ax2.barh(y_pos, g_means, xerr=g_stds, color=g_cols, edgecolor="#1F2937",
             linewidth=0.45, capsize=2.0, error_kw={"linewidth": 0.7})
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _ in feat_order], fontsize=6.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Learned Gate Weight (0 to 1)")
    ax2.set_xlim(0, 1.08)
    ax2.set_title("(b) Learned Causal Gate (* = Physical)", pad=4)
    ax2.grid(axis="x")

    # Legend patches for panel b
    p_phys = mpatches.Patch(color=C_GREEN, label="Physical drivers")
    p_spu = mpatches.Patch(color=C_ORANGE, label="Spurious proxies")
    ax2.legend(handles=[p_phys, p_spu], loc="lower right", frameon=True, framealpha=0.9, fontsize=6.0)

    plt.tight_layout(w_pad=1.1)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig4_edge_efficiency(summary_path: str, out_path: str) -> None:
    with open(summary_path) as f:
        s = json.load(f)

    r33 = s["results"]["case33bw"]["Shift"]
    meta = s["model_meta"]["case33bw"]

    entries = [
        ("IEEE-1547 Droop", r33["IEEE-1547 Droop"], 12.0, C_GRAY, (9, 0), "left"),
        ("CNN-BiLSTM + PtO", r33["CNN-BiLSTM + PtO"], meta["CNN-BiLSTM"]["size_kb"], C_YELLOW, (10, -20), "left"),
        ("PatchTST + PtO", r33["PatchTST + PtO"], meta["PatchTST"]["size_kb"], C_ORANGE, (-10, 18), "right"),
        ("PatchTST + Offline-CP", r33["PatchTST + Offline-CP"], meta["PatchTST"]["size_kb"], C_PURPLE, (12, 16), "left"),
        ("CausalConformal-Edge\n(Ours)", r33["CausalConformal-Edge (Ours)"], meta["CausalConformal-Edge"]["size_kb"], C_BLUE, (11, -3), "left"),
    ]

    fig, ax = plt.subplots(figsize=(3.52, 2.40))
    ax.axhline(5.0, color=C_GREEN, linestyle="--", linewidth=0.85, label="Target safety alpha = 5%")
    ax.axvspan(-0.08, 0.78, color="#DCFCE7", alpha=0.20, zorder=0)

    for label, m, sz_kb, col, offset, ha in entries:
        lat = m["total_ms"]["mean"]
        viol = m["step_viol_pct"]["mean"]
        size_pt = max(38.0, sz_kb * 2.1)
        ax.scatter(lat, viol, s=size_pt, color=col, edgecolor="#111827", linewidth=0.7, alpha=0.92, zorder=4)
        txt = f"{label}\n({sz_kb:.0f} KB)" if "Droop" not in label else label
        ax.annotate(
            txt,
            xy=(lat, viol),
            xytext=offset,
            textcoords="offset points",
            fontsize=5.6,
            color=C_DARK,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
        )

    ax.set_xlabel("Total Edge Latency: Inference + Control (ms/step)")
    ax.set_ylabel("Step Voltage Violation Rate (%)")
    ax.set_title("Edge Deployability Trade-Off (IEEE 33-Bus Shift)", pad=4)
    ax.set_xlim(-0.06, 0.76)
    ax.set_ylim(-2.5, 36.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)
    ax.grid(True)

    plt.tight_layout(pad=0.35)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("results/figures", exist_ok=True)
    make_fig1_architecture("results/figures/fig1_architecture.pdf")
    make_fig2_shift_trajectory("results/trajectories_33_shift.npz", "results/figures/fig2_shift_trajectory.pdf")
    make_fig3_ablation_comparison("results/metrics_summary.json", "results/figures/fig3_ablation_comparison.pdf")
    make_fig4_edge_efficiency("results/metrics_summary.json", "results/figures/fig4_edge_efficiency.pdf")
    print("Generated all 4 figures in results/figures/")


if __name__ == "__main__":
    main()
