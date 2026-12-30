"""Distribution grid simulator and multi-environment benchmark using pandapower.

Supports two built-in distribution grids:
- "case33bw": IEEE 33-bus radial distribution feeder (primary testbed)
- "mv_oberrhein": 179-bus real-world medium-voltage grid (scalability testbed)

All ground-truth voltages are evaluated using exact nonlinear AC power flow
via pandapower.runpp. A linearized voltage sensitivity model (LinDistFlow-style
Jacobian approximation around the nominal operating point) is also computed
for the fast edge safety projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandapower as pp
import pandapower.networks as pn


V_MIN = 0.95
V_MAX = 1.05
STEPS_PER_DAY = 96  # 15-minute resolution


@dataclass
class GridConfig:
    name: str
    slack_vm_pu: float
    base_load_scale: float
    pv_scale: float
    q_inv_max_ratio: float
    p_curt_max_ratio: float
    num_ctrl_buses: int


GRID_CONFIGS: Dict[str, GridConfig] = {
    "case33bw": GridConfig(
        name="case33bw",
        slack_vm_pu=1.012,
        base_load_scale=0.68,
        pv_scale=0.95,
        q_inv_max_ratio=0.80,
        p_curt_max_ratio=0.35,
        num_ctrl_buses=10,
    ),
    "mv_oberrhein": GridConfig(
        name="mv_oberrhein",
        slack_vm_pu=0.984,
        base_load_scale=0.80,
        pv_scale=0.95,
        q_inv_max_ratio=0.90,
        p_curt_max_ratio=0.35,
        num_ctrl_buses=20,
    ),
}


@dataclass
class EnvData:
    name: str
    X: np.ndarray          # (T, W, F) input window features
    y_net: np.ndarray      # (T, K) target net active power (MW) at controlled buses
    p_load: np.ndarray     # (T, K) gross active load (MW) at controlled buses
    q_load: np.ndarray     # (T, K) gross reactive load (MVAr) at controlled buses
    p_pv: np.ndarray       # (T, K) BTM PV active generation (MW) at controlled buses
    p_bg_load: np.ndarray  # (T, L_bg) background uncontrolled loads (MW)
    q_bg_load: np.ndarray  # (T, L_bg) background uncontrolled reactive loads (MVAr)
    p_bg_sgen: np.ndarray  # (T, S_bg) background static generators (MW)
    q_bg_sgen: np.ndarray  # (T, S_bg) background static generators (MVAr)
    irradiance: np.ndarray # (T,) normalized solar irradiance [0, 1]
    temperature: np.ndarray # (T,) ambient temperature (C)
    shift_mask: np.ndarray # (T,) 1 where distribution shift is active


class DistributionGridBenchmark:
    """Wraps a pandapower feeder with controlled BTM PV/EV buses and AC PF."""

    def __init__(self, grid_name: str = "case33bw", seed: int = 42):
        if grid_name not in GRID_CONFIGS:
            raise ValueError(f"Unknown grid {grid_name}. Choose from {list(GRID_CONFIGS)}")
        self.cfg = GRID_CONFIGS[grid_name]
        self.grid_name = grid_name
        self.rng = np.random.default_rng(seed)

        self.net = self._build_base_net()
        self.base_load_p = self.net.load["p_mw"].to_numpy(dtype=float).copy() * self.cfg.base_load_scale
        self.base_load_q = self.net.load["q_mvar"].to_numpy(dtype=float).copy() * self.cfg.base_load_scale
        self.base_sgen_p = (
            self.net.sgen["p_mw"].to_numpy(dtype=float).copy()
            if len(self.net.sgen) > 0
            else np.zeros(0, dtype=float)
        )
        self.base_sgen_q = (
            self.net.sgen["q_mvar"].to_numpy(dtype=float).copy()
            if len(self.net.sgen) > 0
            else np.zeros(0, dtype=float)
        )

        # Select controlled buses (downstream load buses with highest voltage sensitivity)
        self.ctrl_buses, self.ctrl_load_idx = self._select_controlled_buses()
        self.n_ctrl = len(self.ctrl_buses)
        self.bg_load_idx = np.array(
            [i for i in range(len(self.net.load)) if i not in set(self.ctrl_load_idx)],
            dtype=int,
        )

        # Add dedicated smart inverter sgens on controlled buses
        self.inv_sgen_idx: List[int] = []
        for b in self.ctrl_buses:
            idx = pp.create_sgen(self.net, bus=int(b), p_mw=0.0, q_mvar=0.0, name=f"inv_{b}")
            self.inv_sgen_idx.append(int(idx))
        self.inv_sgen_idx = np.array(self.inv_sgen_idx, dtype=int)

        # Nominal capacities (MW / MVAr) for controlled DER/inverter nodes
        self.pv_cap_mw = np.maximum(self.base_load_p[self.ctrl_load_idx] * 2.1 * self.cfg.pv_scale, 0.08)
        if grid_name == "case33bw":
            # Give downstream buses realistic concentrated rooftop PV adoption
            self.pv_cap_mw = np.maximum(self.base_load_p[self.ctrl_load_idx] * 2.4 * self.cfg.pv_scale, 0.14)
        self.q_max_mvar = self.pv_cap_mw * self.cfg.q_inv_max_ratio
        self.p_curt_max_mw = self.pv_cap_mw * self.cfg.p_curt_max_ratio

        # Compute base nominal load vector for linearization
        self.net.load.loc[:, "p_mw"] = self.base_load_p
        self.net.load.loc[:, "q_mvar"] = self.base_load_q
        if len(self.base_sgen_p) > 0:
            self.net.sgen.iloc[: len(self.base_sgen_p), self.net.sgen.columns.get_loc("p_mw")] = self.base_sgen_p * 0.20
            self.net.sgen.iloc[: len(self.base_sgen_q), self.net.sgen.columns.get_loc("q_mvar")] = self.base_sgen_q * 0.15
        self.net.sgen.loc[self.inv_sgen_idx, "p_mw"] = 0.0
        self.net.sgen.loc[self.inv_sgen_idx, "q_mvar"] = 0.0
        self.net.ext_grid.loc[:, "vm_pu"] = self.cfg.slack_vm_pu
        pp.runpp(self.net, numba=False)

        self.monitored_buses = self._select_monitored_buses()
        self.v_nom = self.net.res_bus.loc[self.monitored_buses, "vm_pu"].to_numpy(dtype=float).copy()
        self.S_p, self.S_q = self._compute_sensitivity_matrices()

        # Check typical load/PV scale so nominal voltage stays safe
        self.norm_scale = float(np.mean(self.pv_cap_mw))

    def _build_base_net(self) -> pp.pandapowerNet:
        if self.grid_name == "case33bw":
            net = pn.case33bw()
            # Keep only active radial lines (exclude open tie lines if any)
            net.ext_grid.loc[:, "vm_pu"] = self.cfg.slack_vm_pu
            return net
        elif self.grid_name == "mv_oberrhein":
            net = pn.mv_oberrhein()
            net.ext_grid.loc[:, "vm_pu"] = self.cfg.slack_vm_pu
            return net
        raise ValueError(self.grid_name)

    def _select_controlled_buses(self) -> Tuple[np.ndarray, np.ndarray]:
        """Select downstream load buses with strongest voltage response."""
        pp.runpp(self.net, numba=False)
        load_buses = self.net.load["bus"].to_numpy(dtype=int)
        load_vm = self.net.res_bus.loc[load_buses, "vm_pu"].to_numpy(dtype=float)
        # Prefer unique buses with largest voltage drop (electrically furthest downstream)
        order = np.argsort(load_vm)
        chosen_buses: List[int] = []
        chosen_idx: List[int] = []
        seen = set()
        for idx in order:
            b = int(load_buses[idx])
            if b in seen:
                continue
            if self.base_load_p[idx] <= 0.01:
                continue
            seen.add(b)
            chosen_buses.append(b)
            chosen_idx.append(int(idx))
            if len(chosen_buses) >= self.cfg.num_ctrl_buses:
                break
        return np.array(chosen_buses, dtype=int), np.array(chosen_idx, dtype=int)

    def _select_monitored_buses(self) -> np.ndarray:
        """Monitor all non-slack in-service buses."""
        slack_buses = set(self.net.ext_grid["bus"].to_numpy(dtype=int).tolist())
        buses = [int(b) for b in self.net.bus.index if int(b) not in slack_buses]
        return np.array(buses, dtype=int)

    def _compute_sensitivity_matrices(self, eps_mw: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Compute LinDistFlow-style dV/dP_inj and dV/dQ_inj via finite differences.

        Convention: positive P_inj or Q_inj means net injection INTO the bus
        (e.g., inverter generation or capacitive reactive support), which raises voltage.
        Therefore net load p_net = p_load - p_pv enters as -p_net.
        """
        n_m = len(self.monitored_buses)
        S_p = np.zeros((n_m, self.n_ctrl), dtype=float)
        S_q = np.zeros((n_m, self.n_ctrl), dtype=float)

        pp.runpp(self.net, numba=False, init="results")
        v0 = self.net.res_bus.loc[self.monitored_buses, "vm_pu"].to_numpy(dtype=float).copy()

        for k, sgen_i in enumerate(self.inv_sgen_idx):
            # Active power perturbation
            self.net.sgen.at[sgen_i, "p_mw"] = eps_mw
            pp.runpp(self.net, numba=False, init="results")
            vp = self.net.res_bus.loc[self.monitored_buses, "vm_pu"].to_numpy(dtype=float)
            S_p[:, k] = (vp - v0) / eps_mw
            self.net.sgen.at[sgen_i, "p_mw"] = 0.0

            # Reactive power perturbation
            self.net.sgen.at[sgen_i, "q_mvar"] = eps_mw
            pp.runpp(self.net, numba=False, init="results")
            vq = self.net.res_bus.loc[self.monitored_buses, "vm_pu"].to_numpy(dtype=float)
            S_q[:, k] = (vq - v0) / eps_mw
            self.net.sgen.at[sgen_i, "q_mvar"] = 0.0

        return S_p, S_q

    def evaluate_ac_voltage(
        self,
        p_load_k: np.ndarray,
        q_load_k: np.ndarray,
        p_pv_k: np.ndarray,
        p_bg: np.ndarray,
        q_bg: np.ndarray,
        p_bg_sgen: np.ndarray,
        q_bg_sgen: np.ndarray,
        q_inv_k: np.ndarray,
        p_curt_k: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """Run exact nonlinear AC power flow and return monitored bus voltages (p.u.)."""
        self.net.load.loc[self.ctrl_load_idx, "p_mw"] = p_load_k
        self.net.load.loc[self.ctrl_load_idx, "q_mvar"] = q_load_k
        if len(self.bg_load_idx) > 0:
            self.net.load.loc[self.bg_load_idx, "p_mw"] = p_bg
            self.net.load.loc[self.bg_load_idx, "q_mvar"] = q_bg
        if len(p_bg_sgen) > 0:
            self.net.sgen.iloc[: len(p_bg_sgen), self.net.sgen.columns.get_loc("p_mw")] = p_bg_sgen
            self.net.sgen.iloc[: len(q_bg_sgen), self.net.sgen.columns.get_loc("q_mvar")] = q_bg_sgen

        # Smart inverter net injection = (PV generation - curtailment) + j*q_inv
        p_inj = np.maximum(p_pv_k - p_curt_k, 0.0)
        self.net.sgen.loc[self.inv_sgen_idx, "p_mw"] = p_inj
        self.net.sgen.loc[self.inv_sgen_idx, "q_mvar"] = q_inv_k

        try:
            pp.runpp(self.net, numba=False, init="results", max_iteration=30)
            v = self.net.res_bus.loc[self.monitored_buses, "vm_pu"].to_numpy(dtype=float).copy()
            return v, True
        except Exception:
            try:
                pp.runpp(self.net, numba=False, init="flat", max_iteration=50)
                v = self.net.res_bus.loc[self.monitored_buses, "vm_pu"].to_numpy(dtype=float).copy()
                return v, True
            except Exception:
                return self.v_nom.copy(), False

    def verify_linearization(self) -> float:
        """Compute MAE between LinDistFlow prediction and exact AC power flow."""
        rng = np.random.default_rng(0)
        errs = []
        p_bg = self.base_load_p[self.bg_load_idx]
        q_bg = self.base_load_q[self.bg_load_idx]
        p_bgs = self.base_sgen_p * 0.20
        q_bgs = self.base_sgen_q * 0.15
        p_load_k = self.base_load_p[self.ctrl_load_idx]
        q_load_k = self.base_load_q[self.ctrl_load_idx]
        for _ in range(20):
            dp = rng.uniform(0.0, 0.8, size=self.n_ctrl) * self.pv_cap_mw
            dq = rng.uniform(-0.5, 0.5, size=self.n_ctrl) * self.q_max_mvar
            v_true, ok = self.evaluate_ac_voltage(
                p_load_k, q_load_k, dp, p_bg, q_bg, p_bgs, q_bgs, dq, np.zeros(self.n_ctrl),
            )
            if ok:
                v_lin = self.v_nom + self.S_p @ dp + self.S_q @ dq
                errs.append(np.mean(np.abs(v_true - v_lin)))
        return float(np.mean(errs)) if errs else 0.0

    def generate_environment(
        self,
        name: str,
        n_days: int,
        seed: int,
        temp_base: float = 24.0,
        pv_mult: float = 1.0,
        ev_mult: float = 0.0,
        cloud_prob: float = 0.10,
        spurious_strength: float = 0.85,
        spurious_noise: float = 0.12,
        is_shift: bool = False,
        window: int = 16,
    ) -> EnvData:
        """Generate a multi-bus smart grid time series with causal + spurious features.

        Feature vector at each timestep t (used in sliding window [t-W, ..., t-1]
        plus contemporaneous exogenous weather forecast available at dispatch):
          0: solar irradiance (physical / causal)
          1: temperature normalized (physical / causal)
          2: sin(hour) (physical diurnal cycle)
          3: cos(hour) (physical diurnal cycle)
          4: mean controlled net-load history (physical inertia)
          5: EV/evening load indicator (physical)
          6: tariff/demand-response signal (SPURIOUS environment-dependent proxy)
          7: neighborhood mobility proxy (SPURIOUS environment-dependent proxy)
        """
        rng = np.random.default_rng(seed)
        total_steps = n_days * STEPS_PER_DAY + window
        t_idx = np.arange(total_steps)
        hour = (t_idx % STEPS_PER_DAY) * 0.25  # 0 to 23.75

        # Solar irradiance curve with smooth cloud dips
        clear_sky = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0)) ** 1.4
        cloud = np.ones(total_steps)
        c_state = 0
        for t in range(total_steps):
            if c_state == 0 and rng.random() < cloud_prob:
                c_state = rng.integers(2, 7)
            if c_state > 0:
                cloud[t] = rng.uniform(0.35, 0.72)
                c_state -= 1
        irradiance = np.clip(clear_sky * cloud * (1.0 + rng.normal(0, 0.03, total_steps)), 0.0, 1.15)

        # Ambient temperature with daily cycle + slow synoptic drift
        synoptic = np.zeros(total_steps)
        for t in range(1, total_steps):
            synoptic[t] = 0.985 * synoptic[t - 1] + rng.normal(0, 0.35)
        temperature = temp_base + 7.5 * np.sin(np.pi * (hour - 8.5) / 12.0) + synoptic

        # Physical base diurnal demand profile
        diurnal = (
            0.52
            + 0.16 * np.exp(-0.5 * ((hour - 8.5) / 2.2) ** 2)
            + 0.24 * np.exp(-0.5 * ((hour - 19.5) / 2.5) ** 2)
            + 0.06 * np.sin(2 * np.pi * hour / 24.0)
        )
        hvac_factor = np.maximum(0.0, (temperature - 22.0) / 12.0) * 0.36
        ev_curve = np.exp(-0.5 * ((hour - 19.75) / 1.8) ** 2)

        # Shift ramp: if is_shift, first 20% of eval days are mild, then full shift activates
        shift_mask = np.zeros(total_steps, dtype=float)
        if is_shift:
            onset = window + int(0.18 * n_days * STEPS_PER_DAY)
            shift_mask[onset:] = 1.0
        pv_mult_t = 1.0 + (pv_mult - 1.0) * (shift_mask if is_shift else np.ones(total_steps))
        ev_mult_t = ev_mult * (shift_mask if is_shift else np.ones(total_steps))
        hvac_boost_t = 1.0 + (0.45 * shift_mask if is_shift else np.zeros(total_steps))

        # Controlled bus loads and BTM PV (correlated physical drivers + per-bus variation)
        bus_load_base = self.base_load_p[self.ctrl_load_idx][None, :]  # (1, K)
        bus_q_base = self.base_load_q[self.ctrl_load_idx][None, :]
        bus_het = rng.uniform(0.88, 1.12, size=(1, self.n_ctrl))
        bus_pv_het = rng.uniform(0.88, 1.12, size=(1, self.n_ctrl))

        # Common unpredictable shock (cloud microburst / neighborhood load surge)
        # Shared partly across buses so voltage swings are coherent
        common_shock = np.zeros(total_steps)
        for t in range(1, total_steps):
            common_shock[t] = 0.65 * common_shock[t - 1] + rng.normal(0, 0.055)
        ind_noise = rng.normal(0, 0.035, size=(total_steps, self.n_ctrl))

        # Gross active load (MW)
        load_mult = (
            diurnal[:, None]
            + hvac_factor[:, None] * hvac_boost_t[:, None]
            + 0.65 * ev_mult_t[:, None] * ev_curve[:, None]
            + 0.7 * common_shock[:, None]
            + ind_noise
        )
        load_mult = np.clip(load_mult, 0.25, 2.35)
        p_load = bus_load_base * bus_het * load_mult
        pf_ratio = np.where(bus_load_base > 1e-6, bus_q_base / np.maximum(bus_load_base, 1e-6), 0.35)
        q_load = p_load * pf_ratio

        # BTM rooftop PV generation (MW)
        pv_gen_factor = irradiance[:, None] * pv_mult_t[:, None] * (1.0 + rng.normal(0, 0.03, (total_steps, self.n_ctrl)))
        pv_gen_factor = np.clip(pv_gen_factor, 0.0, 2.2)
        p_pv = self.pv_cap_mw[None, :] * bus_pv_het * pv_gen_factor

        # Net load (MW): load - PV
        y_net = p_load - p_pv

        # Background uncontrolled loads & sgens
        bg_mult = np.clip(diurnal + 0.55 * hvac_factor * hvac_boost_t + 0.3 * ev_mult_t * ev_curve + 0.4 * common_shock, 0.25, 1.85)
        p_bg_load = self.base_load_p[self.bg_load_idx][None, :] * bg_mult[:, None]
        q_bg_load = self.base_load_q[self.bg_load_idx][None, :] * bg_mult[:, None]
        if len(self.base_sgen_p) > 0:
            p_bg_sgen = self.base_sgen_p[None, :] * (0.12 + 0.20 * irradiance[:, None])
            q_bg_sgen = np.repeat((self.base_sgen_q * 0.15)[None, :], total_steps, axis=0)
        else:
            p_bg_sgen = np.zeros((total_steps, 0))
            q_bg_sgen = np.zeros((total_steps, 0))

        # Normalized mean net-load (dimensionless, used as causal history & spurious target proxy)
        y_mean_norm = np.mean(y_net / self.pv_cap_mw[None, :], axis=1)

        # SPURIOUS behavioral proxy features (correlated with target in train, shifted/reversed in OOD)
        # In normal training environments: tariff_sig = +s_e * y_mean_norm + noise
        # In shift environment: after onset, utility changes TOU pricing so correlation flips/breaks!
        if is_shift:
            s_coeff = np.where(shift_mask > 0.5, -0.75, 0.80)
            m_coeff = np.where(shift_mask > 0.5, -0.60, 0.72)
        else:
            s_coeff = np.full(total_steps, spurious_strength)
            m_coeff = np.full(total_steps, spurious_strength * 0.9)

        # Slight 1-step forward leakage in training-era TOU/proxy correlation (mimicking
        # spurious anticipation of routine peaks that breaks when habits/tariffs change)
        y_lead = np.roll(y_mean_norm, -1)
        y_lead[-1] = y_mean_norm[-1]
        tariff_sig = s_coeff * y_lead + rng.normal(0, spurious_noise, total_steps)
        mobility_sig = m_coeff * y_lead + rng.normal(0, spurious_noise * 1.25, total_steps)

        # Build feature matrix (total_steps, 8)
        temp_norm = (temperature - 24.0) / 12.0
        sin_h = np.sin(2 * np.pi * hour / 24.0)
        cos_h = np.cos(2 * np.pi * hour / 24.0)

        # For step t prediction, weather (irradiance, temp, hour) at t is available via short-term NWP
        # (with realistic 5% forecast noise), while net-load history is strictly causal (up to t-1).
        irr_nwp = np.clip(irradiance + rng.normal(0, 0.04, total_steps), 0.0, 1.2)
        temp_nwp = temp_norm + rng.normal(0, 0.04, total_steps)

        # Construct sliding window X[i] of shape (W, 8) to predict y_net[t] where t = i + window
        T = n_days * STEPS_PER_DAY
        n_feat = 8
        X = np.zeros((T, window, n_feat), dtype=np.float32)
        for i in range(T):
            t = i + window
            s = i
            # Physical history up to t-1
            X[i, :, 0] = irr_nwp[s + 1 : t + 1]   # NWP aligned to target
            X[i, :, 1] = temp_nwp[s + 1 : t + 1]
            X[i, :, 2] = sin_h[s + 1 : t + 1]
            X[i, :, 3] = cos_h[s + 1 : t + 1]
            X[i, :, 4] = y_mean_norm[s:t]         # strictly lagged net load
            X[i, :, 5] = ev_curve[s + 1 : t + 1]
            # Spurious behavioral signals aligned at t-1 (predictive in train via routine correlation)
            X[i, :, 6] = tariff_sig[s:t]
            X[i, :, 7] = mobility_sig[s:t]

        sl = slice(window, window + T)
        return EnvData(
            name=name,
            X=X,
            y_net=y_net[sl].astype(np.float32),
            p_load=p_load[sl].astype(np.float32),
            q_load=q_load[sl].astype(np.float32),
            p_pv=p_pv[sl].astype(np.float32),
            p_bg_load=p_bg_load[sl].astype(np.float32),
            q_bg_load=q_bg_load[sl].astype(np.float32),
            p_bg_sgen=p_bg_sgen[sl].astype(np.float32),
            q_bg_sgen=q_bg_sgen[sl].astype(np.float32),
            irradiance=irradiance[sl].astype(np.float32),
            temperature=temperature[sl].astype(np.float32),
            shift_mask=shift_mask[sl].astype(np.float32),
        )

    def build_dataset(self, seed: int = 42, n_train_days: int = 12, n_val_days: int = 4, n_test_days: int = 6):
        """Build 3 training environments, 1 calibration/val env, 1 normal test, 1 shift test."""
        train_envs = [
            self.generate_environment(
                "train_e1", n_train_days, seed + 10,
                temp_base=22.0, pv_mult=0.95, ev_mult=0.05, cloud_prob=0.08,
                spurious_strength=0.92, spurious_noise=0.08, is_shift=False,
            ),
            self.generate_environment(
                "train_e2", n_train_days, seed + 20,
                temp_base=25.5, pv_mult=1.05, ev_mult=0.10, cloud_prob=0.12,
                spurious_strength=0.78, spurious_noise=0.12, is_shift=False,
            ),
            self.generate_environment(
                "train_e3", n_train_days, seed + 30,
                temp_base=23.5, pv_mult=1.00, ev_mult=0.08, cloud_prob=0.10,
                spurious_strength=0.64, spurious_noise=0.16, is_shift=False,
            ),
        ]
        val_env = self.generate_environment(
            "val_cal", n_val_days, seed + 40,
            temp_base=24.0, pv_mult=1.0, ev_mult=0.08, cloud_prob=0.10,
            spurious_strength=0.78, spurious_noise=0.12, is_shift=False,
        )
        test_normal = self.generate_environment(
            "test_normal", n_test_days, seed + 50,
            temp_base=24.5, pv_mult=1.05, ev_mult=0.10, cloud_prob=0.10,
            spurious_strength=0.80, spurious_noise=0.12, is_shift=False,
        )
        test_shift = self.generate_environment(
            "test_shift", n_test_days, seed + 60,
            temp_base=30.5, pv_mult=2.00, ev_mult=0.88, cloud_prob=0.22,
            spurious_strength=-0.75, spurious_noise=0.14, is_shift=True,
        )
        return train_envs, val_env, test_normal, test_shift


if __name__ == "__main__":
    for gname in ["case33bw", "mv_oberrhein"]:
        bench = DistributionGridBenchmark(gname, seed=42)
        lin_mae = bench.verify_linearization()
        _, _, test_n, test_s = bench.build_dataset(seed=42, n_train_days=2, n_val_days=1, n_test_days=2)
        zero = np.zeros(bench.n_ctrl)
        for label, env in [("Normal", test_n), ("Shift", test_s)]:
            vs = []
            for t in range(len(env.y_net)):
                v, _ = bench.evaluate_ac_voltage(
                    env.p_load[t], env.q_load[t], env.p_pv[t],
                    env.p_bg_load[t], env.q_bg_load[t],
                    env.p_bg_sgen[t], env.q_bg_sgen[t],
                    zero, zero,
                )
                vs.append(v)
            vs = np.array(vs)
            viol = np.mean((vs < V_MIN) | (vs > V_MAX)) * 100
            step_viol = np.mean(np.any((vs < V_MIN) | (vs > V_MAX), axis=1)) * 100
            print(
                f"{gname} [{label}]: K={bench.n_ctrl}, lin_MAE={lin_mae:.5f} pu, "
                f"vmin={vs.min():.4f}, vmax={vs.max():.4f}, "
                f"bus_viol={viol:.2f}%, step_viol={step_viol:.2f}%"
            )
