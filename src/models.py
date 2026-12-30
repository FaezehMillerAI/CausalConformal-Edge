"""Lightweight edge-ready forecasting models for smart distribution grids.

All models take the exact same input tensor X of shape (B, W, F) and predict
next-step net active power y_hat of shape (B, K) normalized by PV capacity.

Models:
1. CNNBiLSTMForecaster: Standard Conv1D + BiLSTM hybrid baseline.
2. PatchTSTEdge: Lightweight patched Transformer (inspired by Nie et al., ICLR 2023).
3. CausalInvariantEdgeNet: Learns a soft channel gate and splits representations
   into invariant (z_inv) and spurious (z_spu) subspaces using multi-environment
   IRM gradient penalty + orthogonality + gate sparsity.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBiLSTMForecaster(nn.Module):
    def __init__(self, in_features: int, out_dim: int, hidden: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, F)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        last = out[:, -1, :]
        return self.head(last)


class PatchTSTEdge(nn.Module):
    """Compact patched Transformer forecaster suitable for edge gateways."""

    def __init__(
        self,
        in_features: int,
        out_dim: int,
        seq_len: int = 16,
        patch_len: int = 4,
        stride: int = 2,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        n_patches = (seq_len - patch_len) // stride + 1
        self.patch_proj = nn.Linear(patch_len * in_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(n_patches * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, F)
        B, W, F_dim = x.shape
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # patches: (B, n_patches, F, patch_len)
        patches = patches.reshape(B, patches.shape[1], -1)
        tokens = self.patch_proj(patches) + self.pos_emb
        enc = self.encoder(tokens)
        return self.head(enc.reshape(B, -1))


class CausalInvariantEdgeNet(nn.Module):
    """Lightweight encoder with learnable causal feature gate and z_inv / z_spu split.

    During inference, ONLY the invariant branch z_inv drives the prediction,
    so environment-specific spurious correlations cannot corrupt OOD forecasts.
    """

    def __init__(
        self,
        in_features: int,
        out_dim: int,
        seq_len: int = 16,
        hidden: int = 32,
        z_dim: int = 24,
    ):
        super().__init__()
        self.in_features = in_features
        # Learnable gate logits (initialized near neutral 0.0 -> sigmoid 0.5)
        self.gate_logits = nn.Parameter(torch.ones(in_features) * 0.5)

        # Invariant physical encoder (lightweight temporal Conv + GRU-like pooling)
        self.inv_conv = nn.Sequential(
            nn.Conv1d(in_features, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.inv_proj = nn.Linear(hidden * 2, z_dim)  # last step + mean pool

        # Spurious context encoder (absorbs residual environment-specific cues in training)
        self.spu_conv = nn.Sequential(
            nn.Conv1d(in_features, hidden // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.spu_proj = nn.Linear(hidden // 2, z_dim)

        self.inv_head = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        self.spu_head = nn.Linear(z_dim, out_dim)

        # Scalar dummy multiplier for IRM gradient penalty
        self.irm_scale = 1.0

    def get_gate(self) -> torch.Tensor:
        return torch.sigmoid(2.5 * self.gate_logits)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.get_gate()  # (F,)
        x_inv = x * g.view(1, 1, -1)
        x_spu = x * (1.0 - g).view(1, 1, -1)

        h_inv = self.inv_conv(x_inv.transpose(1, 2)).transpose(1, 2)
        h_inv_cat = torch.cat([h_inv[:, -1, :], h_inv.mean(dim=1)], dim=-1)
        z_inv = self.inv_proj(h_inv_cat)

        h_spu = self.spu_conv(x_spu.transpose(1, 2)).transpose(1, 2)
        z_spu = self.spu_proj(h_spu[:, -1, :])
        return z_inv, z_spu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_inv, _ = self.encode(x)
        return self.inv_head(z_inv)

    def forward_with_aux(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_inv, z_spu = self.encode(x)
        y_inv = self.inv_head(z_inv)
        y_spu = self.spu_head(z_spu)
        return y_inv, y_spu, z_inv, z_spu


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_kb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1024.0


def _irm_penalty(y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    scale = torch.tensor(1.0, requires_grad=True, device=y_hat.device)
    loss = F.mse_loss(y_hat * scale, y_true)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return torch.sum(grad ** 2)


def _orthogonality_penalty(z_inv: torch.Tensor, z_spu: torch.Tensor) -> torch.Tensor:
    zi = F.normalize(z_inv - z_inv.mean(dim=0, keepdim=True), dim=0, eps=1e-6)
    zs = F.normalize(z_spu - z_spu.mean(dim=0, keepdim=True), dim=0, eps=1e-6)
    cov = zi.T @ zs
    return torch.mean(cov ** 2)


def train_erm_model(
    model: nn.Module,
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    device: str = "cpu",
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_all = torch.tensor(np.concatenate(X_list, axis=0), dtype=torch.float32, device=device)
    y_all = torch.tensor(np.concatenate(y_list, axis=0), dtype=torch.float32, device=device)
    X_v = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_v = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_loss = float("inf")
    best_state = None
    n = len(X_all)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            pred = model(X_all[idx])
            loss = F.mse_loss(pred, y_all[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = F.mse_loss(model(X_v), y_v).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def train_causal_model(
    model: CausalInvariantEdgeNet,
    X_list: List[np.ndarray],
    y_list: List[np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 65,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    lambda_inv: float = 2.0,
    lambda_orth: float = 0.15,
    lambda_gate: float = 0.0,
    lambda_spu_var: float = 0.18,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[CausalInvariantEdgeNet, Dict[str, float]]:
    """Train CausalInvariantEdgeNet using multi-environment IRM + orthogonality.

    Uses thresholded excess ridge-regression partial-slope dispersion across
    training environments so stable physical drivers receive zero penalty while
    unstable spurious proxies are smoothly gated out.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    other_params = [p for n, p in model.named_parameters() if n != "gate_logits"]
    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr, "weight_decay": 1e-4},
            {"params": [model.gate_logits], "lr": 0.025, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    env_X = [torch.tensor(x, dtype=torch.float32, device=device) for x in X_list]
    env_y = [torch.tensor(y, dtype=torch.float32, device=device) for y in y_list]
    X_v = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_v = torch.tensor(y_val, dtype=torch.float32, device=device)

    # Per-environment ridge-regression partial-slope dispersion (strictly train-only)
    n_f = env_X[0].shape[-1]
    eye = 0.1 * torch.eye(n_f, device=device)
    env_slopes = []
    for xe, ye in zip(env_X, env_y):
        xf = xe[:, -1, :]  # (N, F)
        xf_s = (xf - xf.mean(dim=0, keepdim=True)) / (xf.std(dim=0, keepdim=True) + 1e-6)
        ym = ye.mean(dim=1)
        ym_c = ym - ym.mean()
        w_e = torch.linalg.solve(xf_s.T @ xf_s + eye, xf_s.T @ ym_c)
        env_slopes.append(w_e)
    slope_mat = torch.stack(env_slopes, dim=0)  # (E, F)
    slope_disp = slope_mat.std(dim=0) / (slope_mat.abs().mean(dim=0) + 0.05)
    slope_disp = (slope_disp / (slope_disp.max() + 1e-6)).detach()
    thresh = slope_disp.mean() + 0.35 * slope_disp.std()
    excess = (torch.relu(slope_disp - thresh) / (1.0 - thresh + 1e-6)).detach()

    best_score = float("inf")
    best_state = None
    n_envs = len(env_X)
    n_per = min(len(xe) for xe in env_X)

    for ep in range(epochs):
        model.train()
        # Anneal IRM weight smoothly after brief warmup so representation stabilizes
        w_irm = lambda_inv * min(1.0, ep / 20.0)
        perms = [torch.randperm(len(xe), device=device) for xe in env_X]
        for start in range(0, n_per, batch_size):
            opt.zero_grad()
            erm_losses = []
            irm_pens = []
            orth_pens = []
            spu_losses = []
            for e in range(n_envs):
                idx = perms[e][start : start + batch_size]
                if len(idx) < 4:
                    continue
                y_inv, y_spu, z_inv, z_spu = model.forward_with_aux(env_X[e][idx])
                ye = env_y[e][idx]
                l_inv = F.mse_loss(y_inv, ye)
                l_spu = F.mse_loss(y_spu, ye)
                erm_losses.append(l_inv)
                spu_losses.append(l_spu)
                irm_pens.append(_irm_penalty(y_inv, ye))
                orth_pens.append(_orthogonality_penalty(z_inv, z_spu))

            if not erm_losses:
                continue
            g = model.get_gate()
            loss_erm = torch.stack(erm_losses).mean()
            loss_irm = torch.stack(irm_pens).mean()
            loss_orth = torch.stack(orth_pens).mean()
            loss_spu = torch.stack(spu_losses).mean()
            loss_gate = lambda_gate * g.sum() + lambda_spu_var * torch.sum((g ** 2) * (excess ** 2))

            loss = loss_erm + w_irm * loss_irm + lambda_orth * loss_orth + 0.08 * loss_spu + loss_gate
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Select checkpoint using worst-environment + validation risk
        model.eval()
        with torch.no_grad():
            env_val_losses = [F.mse_loss(model(xe), ye).item() for xe, ye in zip(env_X, env_y)]
            val_loss = F.mse_loss(model(X_v), y_v).item()
            score = 0.5 * val_loss + 0.5 * max(env_val_losses)
        if ep >= 25 and score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    gates = model.get_gate().detach().cpu().numpy()
    info = {
        "gate_weights": gates.tolist(),
        "slope_dispersion": slope_disp.detach().cpu().numpy().tolist(),
    }
    return model, info
