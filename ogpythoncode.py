"""
=============================================================================
Physics-Informed Neural Network (PINN) — Inverse Parameter Discovery
Target Cell: Molicel P45B  (21700, NMC, 4.5 Ah)
Author: Group 17 — ID5030 Project (IITM / CBEEV)
=============================================================================

Governing Equation (Lumped-Capacity Thermal Model):
    dT/dt = (1 / m·c_p) · [ I²·R_θ(x)  +  I·T_θ·(dU/dT)_θ(x)  −  h·(T_θ − T_amb) ]

The network jointly outputs THREE quantities at every timestep:
    T_θ      — cell temperature                  (supervised by thermistor data)
    R_θ      — internal DC resistance [Ω]        (discovered via physics residual)
    dU/dT_θ  — entropic heat coefficient [V/K]   (discovered via physics residual)

Loss Function:
    L = MSE_Data  +  λ₁·MSE_Physics  +  λ₂·MSE_InitCond
      + λ₃·Penalty_R  +  λ₄·Penalty_dUdT

KPI Targets:
    Max Error   ≤ 1 °C
    MSE         ≤ 0.5 °C²
    Ops/inference ≤ 500 MACs  (for embedded MCU deployment)
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import math
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")



# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURABLE CONSTANTS
#    ↳ Inject your measured / datasheet values here before running.
# ─────────────────────────────────────────────────────────────────────────────

# ── Physical constants ────────────────────────────────────────────────────────
MASS_KG         = 0.0680        # [kg]     Molicel P45B cell mass       ← INJECT
CP_J_PER_KG_K   = 830.0         # [J/kg·K] specific heat capacity       ← INJECT
H_W_PER_M2_K    = 10.0          # [W/m²·K] convective coeff (natural)   ← INJECT
SURFACE_AREA_M2 = 0.00206       # [m²]     21700 cylinder: π·d·l + 2·π·(d/2)²

# Effective lumped thermal conductance: h_eff = H · A  [W/K]
H_EFF = H_W_PER_M2_K * SURFACE_AREA_M2

# ── Training hyper-parameters ─────────────────────────────────────────────────
LAMBDA_PHYSICS  = 0.002         # λ₁ — keep small; data loss must dominate early
LAMBDA_INIT     = 0.05          # λ₂ — initial-condition weight
LEARNING_RATE   = 1e-3
EPOCHS          = 1500
BATCH_SIZE      = 64
LR_STEP_SIZE    = 400           # StepLR scheduler step
LR_GAMMA        = 0.5           # StepLR decay factor
SEQ_LEN         = 1             # set >1 to enable LSTM path (e.g. 10)
HIDDEN_DIM      = 64
NUM_LAYERS      = 3

# ── Training augmentation ─────────────────────────────────────────────────────
AUGMENT_NOISE_STD = 0.01        # Gaussian noise σ added to scaled inputs during training

# ── Model output activation constants ────────────────────────────────────────
# Controls the physics-plausible prior range of each discovered parameter.
R_SOFTPLUS_BETA  = 1.0          # Softplus sharpness; output ∈ (0, ∞)
R_SCALE          = 0.05         # Softplus(0)·R_SCALE ≈ 34.7 mΩ prior centre
DUDT_TANH_SCALE  = 1e-3         # Bounds dU/dT_θ to ±1 mV/K

# ── Physical parameter bounds — Molicel P45B (NMC, HPPC-derived) ─────────────
R_MIN_OHM       =  0.001       # [Ω]    DC-IR lower bound
R_MAX_OHM       =  0.030        # [Ω]    DC-IR upper bound
DUDT_MIN_V_K    = -1e-3         # [V/K]  entropic coeff floor
DUDT_MAX_V_K    = +1e-3         # [V/K]  entropic coeff ceiling

# ── Penalty weights ──────────────────────────────────────────────────────────
# λ₄ ≫ λ₃ compensates for the (V/K)² vs Ω² magnitude gap so that a 1 mV/K
# entropic violation generates a corrective gradient matching a 1 mΩ violation.
LAMBDA_PENALTY_R    = 10.0      # λ₃ — resistance bound weight
LAMBDA_PENALTY_DUDT = 1e3       # λ₄ — entropic coeff bound weight

# ── File ──────────────────────────────────────────────────────────────────────
CSV_DIR    = "."           # ← folder containing the CSV files
OUTPUT_DIR = "pinn_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING & PRE-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "Current(Amps)",
    "SoC",
    "Voltage",
    "Current temp(C)",
    "time(s)",
    "Ambient Temperature",
]
TARGET_COL = "Temp to predict(C)"

# Exhaustive list of CSV files to load (must live in CSV_DIR)
CSV_FILES = [
    "charge30c1c.csv",
    "charge40c1c.csv",
    "charge50c1c.csv",
    "discharge30c1c.csv",
    "discharge30c2c.csv",
    "discharge30c3c.csv",
    "discharge40c2c.csv",
    "discharge40c3c.csv",
    "discharge50c1c.csv",
    "discharge50c3c.csv",
]


def load_all_csvs(csv_dir: str) -> pd.DataFrame:
    """
    Load each CSV listed in CSV_FILES from csv_dir.
    Applies the SoC correction (negative SoC → 1 + SoC) on the fly.
    Returns a concatenated DataFrame tagged with a '_sheet' column
    (stem of the filename) so the rest of the pipeline is unchanged.
    """
    print(f"\n[Data] Loading CSV files from: {os.path.abspath(csv_dir)}")
    frames = []
    for fname in CSV_FILES:
        fpath = os.path.join(csv_dir, fname)
        if not os.path.exists(fpath):
            print(f"  ✗  Not found — skipping: {fpath}")
            continue
        df = pd.read_csv(fpath)
        missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
        if missing:
            print(f"  ✗  Skipping '{fname}' — missing columns: {missing}")
            continue
        df = df[FEATURE_COLS + [TARGET_COL]].dropna()
        # If SoC is negative, apply correction: SoC = 1 + SoC
        df["SoC"] = df["SoC"].where(df["SoC"] >= 0, 1 + df["SoC"])
        stem = os.path.splitext(fname)[0]   # e.g. "charge30c1c"
        df["_sheet"] = stem
        print(f"  ✓  Loaded: {fname}  ({len(df):,} rows)")
        frames.append(df)

    if not frames:
        raise ValueError(
            "No CSV files were loaded. Check CSV_DIR and that CSV_FILES exist."
        )

    combined = pd.concat(frames, ignore_index=True)
    print(f"[Data] Total samples loaded: {len(combined):,}")
    return combined


def build_sequences(df: pd.DataFrame, seq_len: int = 1):
    """
    Build input sequences X, target y, timestamps t, and a boolean
    boundary_mask that is False at the first sample of every file group.
    Boundary samples must not contribute to the finite-difference physics loss
    because t[i] and t[i-1] belong to different experiments.

    Returns
    -------
    X_raw         : np.ndarray [N, seq_len, n_features]
    y_raw         : np.ndarray [N]
    t_raw         : np.ndarray [N]   — unscaled time, needed for dT/dt
    boundary_mask : np.ndarray [N]   — bool, False at file boundaries
    """
    X_all, y_all, t_all, m_all = [], [], [], []

    for sheet, grp in df.groupby("_sheet"):
        grp = grp.sort_values("time(s)").reset_index(drop=True)
        X = grp[FEATURE_COLS].values.astype(np.float32)
        y = grp[TARGET_COL].values.astype(np.float32)
        t = grp["time(s)"].values.astype(np.float32)

        if seq_len == 1:
            X_all.append(X[:, np.newaxis, :])   # [N, 1, F]
            y_all.append(y)
            t_all.append(t)
            # First sample of each file is a boundary — FD invalid there
            m = np.ones(len(y), dtype=bool)
            m[0] = False
            m_all.append(m)
        else:
            n_windows = len(grp) - seq_len + 1
            if n_windows <= 0:
                continue
            for i in range(n_windows):
                X_all.append(X[i:i + seq_len][np.newaxis])        # [1, seq, F]
                y_all.append(y[i + seq_len - 1 : i + seq_len])    # [1]
                t_all.append(t[i + seq_len - 1 : i + seq_len])    # [1]
            # First window of each file spans the boundary
            m = np.ones(n_windows, dtype=bool)
            m[0] = False
            m_all.append(m)

    X_raw         = np.concatenate(X_all, axis=0)
    y_raw         = np.concatenate(y_all, axis=0)
    t_raw         = np.concatenate(t_all, axis=0)
    boundary_mask = np.concatenate(m_all, axis=0)

    return X_raw, y_raw, t_raw, boundary_mask


def split_and_scale(X_raw, y_raw, t_raw, boundary_mask, train_frac=0.8):
    """
    Chronological train/test split + StandardScaler on inputs AND targets.
    Time values are NOT scaled (required for physics derivative).
    boundary_mask is split alongside data so each loader knows its boundaries.
    """
    N = len(y_raw)
    split = int(N * train_frac)

    X_tr, X_te = X_raw[:split], X_raw[split:]
    y_tr, y_te = y_raw[:split], y_raw[split:]
    t_tr, t_te = t_raw[:split], t_raw[split:]
    m_tr, m_te = boundary_mask[:split], boundary_mask[split:]

    n_seq, seq_len, n_feat = X_tr.shape
    scaler = StandardScaler()
    X_tr_flat = scaler.fit_transform(X_tr.reshape(-1, n_feat))
    X_te_flat = scaler.transform(X_te.reshape(-1, n_feat))
    X_tr = X_tr_flat.reshape(n_seq, seq_len, n_feat)
    X_te = X_te_flat.reshape(-1, seq_len, n_feat)

    # Scale targets — keeps MSE loss in a normalised, gradient-friendly range
    y_scaler = StandardScaler()
    y_tr = y_scaler.fit_transform(y_tr.reshape(-1, 1)).ravel().astype(np.float32)
    y_te = y_scaler.transform(y_te.reshape(-1, 1)).ravel().astype(np.float32)

    return X_tr, X_te, y_tr, y_te, t_tr, t_te, m_tr, m_te, scaler, y_scaler


# ─────────────────────────────────────────────────────────────────────────────
# 3. PYTORCH DATASET
# ─────────────────────────────────────────────────────────────────────────────

class BatteryDataset(Dataset):
    """
    Each sample: (X_seq, y, t, boundary_valid)
    X_seq          : [seq_len, n_features]  — scaled features
    y              : scalar temperature target (scaled)
    t              : scalar time in seconds (unscaled, for dT/dt)
    boundary_valid : bool — False at file-start boundaries (FD physics invalid)

    augment=True adds small Gaussian noise to X during training to improve
    generalisation on the limited dataset.
    """
    def __init__(self, X, y, t, boundary_mask, augment: bool = False):
        self.X    = torch.tensor(X, dtype=torch.float32)
        self.y    = torch.tensor(y, dtype=torch.float32)
        self.t    = torch.tensor(t, dtype=torch.float32)
        self.mask = torch.tensor(boundary_mask, dtype=torch.bool)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = x + torch.randn_like(x) * AUGMENT_NOISE_STD
        return x, self.y[idx], self.t[idx], self.mask[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 4. MODEL ARCHITECTURE  (Inverse Parameter-Discovery PINN)
#    Each model jointly predicts THREE quantities per timestep:
#      • T_θ      — cell temperature          [°C]
#      • R_θ      — internal resistance       [Ω]    > 0  via Softplus
#      • dUdT_θ   — entropic coefficient      [V/K]       via scaled Tanh
#
#    The external DifferentiableResistance and DifferentiableEntropicCoeff
#    lookup tables have been fully removed.  R_θ and dU/dT_θ are discovered
#    purely through the physics residual loss — they receive no direct
#    data supervision.
#
#    Two pathways selectable by SEQ_LEN:
#      SEQ_LEN == 1  →  MLP-PINN  (point-wise, lightest, MCU-friendly)
#      SEQ_LEN  > 1  →  LSTM-PINN (captures temporal dynamics)
# ─────────────────────────────────────────────────────────────────────────────

class LightweightMLP(nn.Module):
    """
    Ultra-compact MLP for embedded deployment — inverse PINN variant.

    Architecture  :  in_dim → hidden × n_layers → [head_T | head_R | head_dUdT]
    Output contract:
        T_θ      = head_T(feat)                         raw linear  [°C]
        R_θ      = R_SCALE · Softplus(head_R(feat))     always > 0  [Ω]
        dUdT_θ   = DUDT_TANH_SCALE · Tanh(head_dUdT(feat))  ∈ ±1 mV/K

    Parameter count (default hidden=16, n_layers=2):
        trunk : (6×16+16) + (16×16+16) = 384
        heads : 3 × (16×1+1)           =  51
        total :                          435 params
    """
    def __init__(self, in_dim: int, hidden_dim: int = 16, n_layers: int = 2):
        super().__init__()

        # ── Shared trunk ─────────────────────────────────────────────────────
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        self.trunk = nn.Sequential(*layers)

        # ── Three independent output heads ────────────────────────────────────
        self.head_T    = nn.Linear(hidden_dim, 1)   # T_θ     — raw
        self.head_R    = nn.Linear(hidden_dim, 1)   # R_θ     — pre-Softplus
        self.head_dUdT = nn.Linear(hidden_dim, 1)   # dUdT_θ  — pre-Tanh

        self.softplus = nn.Softplus(beta=R_SOFTPLUS_BETA)

        # Bias init: Softplus(0) · R_SCALE ≈ 34.7 mΩ; Tanh(0) = 0 V/K
        with torch.no_grad():
            self.head_R.bias.fill_(0.0)
            self.head_dUdT.bias.fill_(0.0)

    def forward(self, x: torch.Tensor):
        """
        x : [N, seq_len, F]
        Returns (T_pred [N], R_pred [N], dUdT_pred [N])
        """
        feat = self.trunk(x[:, -1, :])                           # [N, hidden]

        T_pred    = self.head_T(feat).squeeze(-1)                # [N]
        R_pred    = R_SCALE * self.softplus(
                        self.head_R(feat).squeeze(-1))           # [N]  > 0
        dUdT_pred = DUDT_TANH_SCALE * torch.tanh(
                        self.head_dUdT(feat).squeeze(-1))        # [N]

        return T_pred, R_pred, dUdT_pred


class LightweightLSTMPINN(nn.Module):
    """
    Minimal LSTM encoder + three independent prediction heads — inverse PINN.

    Architecture  :  LSTM(in_dim → hidden) → h_n → bottleneck(8) →
                     [head_T | head_R | head_dUdT]
    Output activations: identical to LightweightMLP.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 16):
        super().__init__()

        self.lstm = nn.LSTM(in_dim, hidden_dim, num_layers=1, batch_first=True)

        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, 8),
            nn.Tanh(),
        )

        self.head_T    = nn.Linear(8, 1)
        self.head_R    = nn.Linear(8, 1)
        self.head_dUdT = nn.Linear(8, 1)

        self.softplus = nn.Softplus(beta=R_SOFTPLUS_BETA)

        with torch.no_grad():
            self.head_R.bias.fill_(0.0)
            self.head_dUdT.bias.fill_(0.0)

    def forward(self, x: torch.Tensor):
        """
        x : [N, seq_len, F]
        Returns (T_pred [N], R_pred [N], dUdT_pred [N])
        """
        _, (h_n, _) = self.lstm(x)            # h_n: [1, N, hidden]
        feat = self.bottleneck(h_n[-1])        # [N, 8]

        T_pred    = self.head_T(feat).squeeze(-1)                # [N]
        R_pred    = R_SCALE * self.softplus(
                        self.head_R(feat).squeeze(-1))           # [N]  > 0
        dUdT_pred = DUDT_TANH_SCALE * torch.tanh(
                        self.head_dUdT(feat).squeeze(-1))        # [N]

        return T_pred, R_pred, dUdT_pred


def build_model(in_dim: int, seq_len: int, hidden_dim: int, n_layers: int):
    if seq_len == 1:
        model = LightweightMLP(in_dim, hidden_dim, n_layers)
        print(f"[Model] Using MLP-PINN  (seq_len=1, hidden={hidden_dim}, layers={n_layers})")
    else:
        model = LightweightLSTMPINN(in_dim, hidden_dim)
        print(f"[Model] Using LSTM-PINN (seq_len={seq_len}, hidden={hidden_dim})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Total parameters: {n_params}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 5. PHYSICS COMPONENTS
# ─────────────────────────────────────────────────────────────────────────────

def get_dT_dt_autograd(model, X_batch, t_batch):
    """
    Compute dT_θ/dt and run the full forward pass.

    Because the scaler obscures the raw-time → feature mapping, dT/dt is
    computed via finite differences of consecutive model outputs.  The
    autograd scaffolding (t_leaf) is retained so the graph stays intact for
    gradient flow through T_pred back to shared trunk weights.

    Returns
    -------
    T_pred    : [N]  temperature predictions
    R_pred    : [N]  resistance predictions
    dUdT_pred : [N]  entropic coefficient predictions
    dT_dt     : [N]  finite-difference time derivative of T_θ
    """
    # Forward pass — model now returns a 3-tuple
    T_pred, R_pred, dUdT_pred = model(X_batch)      # each [N]

    # ── Finite-difference dT/dt ───────────────────────────────────────────────
    dt      = t_batch[1:] - t_batch[:-1]             # [N-1]
    dt      = torch.clamp(dt, min=1e-3)              # guard against zero Δt
    dT_dt_fd = (T_pred[1:] - T_pred[:-1]) / dt      # [N-1]

    # Pad first sample by repeating the first valid derivative → shape [N]
    dT_dt = torch.cat([dT_dt_fd[:1], dT_dt_fd], dim=0)

    return T_pred, R_pred, dUdT_pred, dT_dt


def physics_residual(
    T_pred:    torch.Tensor,   # [N]  T_θ
    R_pred:    torch.Tensor,   # [N]  R_θ      (> 0 by construction)
    dUdT_pred: torch.Tensor,   # [N]  dU/dT_θ
    dT_dt:     torch.Tensor,   # [N]  dT_θ/dt
    batch_raw: dict,           # raw (unscaled) physics scalars
) -> torch.Tensor:
    """
    Lumped-capacity thermal residual — no external lookup tables.

    Governing ODE:
        dT/dt = (1/m·c_p) · [ I²·R_θ  +  I·T_θ·dUdT_θ  −  h_eff·(T_θ − T_amb) ]

    Residual (→ 0 when physics is satisfied):
        R(t) = dT_θ/dt  −  dT_physics

    Parameters
    ----------
    batch_raw : dict with keys
        "current"  — applied current I   [A]  (positive = charge convention)
        "T_amb"    — ambient temperature [°C]

    Returns
    -------
    residual : [N]  [°C/s]
    """
    I     = batch_raw["current"]   # [N]
    T_amb = batch_raw["T_amb"]     # [N]

    inv_mcp = 1.0 / (MASS_KG * CP_J_PER_KG_K)   # [K/J]

    T_K     = T_pred + 273.15                     # °C → K for entropic term
    Q_joule = I ** 2 * R_pred                    # Joule heating       [W]
    Q_entr  = I * T_K * dUdT_pred               # Reversible heat     [W]  (needs K)
    Q_conv  = H_EFF * (T_pred - T_amb)           # Convective loss     [W]

    dT_physics = inv_mcp * (Q_joule + Q_entr - Q_conv)

    return dT_dt - dT_physics                    # [N]


# ─────────────────────────────────────────────────────────────────────────────
# 6. PINN LOSS FUNCTION  (Inverse PINN with physical-bound enforcement)
# ─────────────────────────────────────────────────────────────────────────────

def pinn_loss(
    T_pred:      torch.Tensor,   # [N]  T_θ
    R_pred:      torch.Tensor,   # [N]  R_θ       [Ω]
    dUdT_pred:   torch.Tensor,   # [N]  dU/dT_θ   [V/K]
    T_data:      torch.Tensor,   # [N]  measured thermistor readings (scaled)
    residual:    torch.Tensor,   # [N]  physics residual
    T_init_pred: torch.Tensor,   # scalar — T_θ at first timestep
    T_0:         torch.Tensor,   # scalar — measured initial temperature
    boundary_mask: torch.Tensor, # [N]  bool — False at file boundaries
    lambda_physics:      float = LAMBDA_PHYSICS,
    lambda_init:         float = LAMBDA_INIT,
    lambda_penalty_R:    float = LAMBDA_PENALTY_R,
    lambda_penalty_dUdT: float = LAMBDA_PENALTY_DUDT,
) -> tuple:
    """
    Composite loss:
        L = MSE_Data + λ₁·MSE_Physics + λ₂·MSE_InitCond
          + λ₃·Penalty_R + λ₄·Penalty_dUdT

    MSE_Physics only includes samples where boundary_mask is True — file-start
    samples have invalid finite-difference dT/dt and are excluded.
    """
    F = torch.nn.functional

    # 1. Data fidelity — temperature head only
    mse_data    = torch.mean((T_pred - T_data) ** 2)

    # 2. Physics residual — only valid (non-boundary) timesteps
    valid   = boundary_mask.float()
    n_valid = valid.sum().clamp(min=1.0)
    mse_physics = ((residual ** 2) * valid).sum() / n_valid

    # 3. Initial-condition anchor
    mse_init    = (T_init_pred - T_0) ** 2

    # 4. Resistance squared-ReLU hinge  [Ω²]
    r_lo       = F.relu(R_MIN_OHM   - R_pred)
    r_hi       = F.relu(R_pred      - R_MAX_OHM)
    penalty_R  = torch.mean(r_lo ** 2 + r_hi ** 2)

    # 5. Entropic coefficient squared-ReLU hinge  [(V/K)²]
    d_lo          = F.relu(DUDT_MIN_V_K - dUdT_pred)
    d_hi          = F.relu(dUdT_pred    - DUDT_MAX_V_K)
    penalty_dUdT  = torch.mean(d_lo ** 2 + d_hi ** 2)

    # 6. Weighted sum
    total = (
        mse_data
        + lambda_physics      * mse_physics
        + lambda_init         * mse_init
        + lambda_penalty_R    * penalty_R
        + lambda_penalty_dUdT * penalty_dUdT
    )

    return (
        total,
        mse_data.item(),
        mse_physics.item(),
        mse_init.item(),
        penalty_R.item(),
        penalty_dUdT.item(),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. HELPER — raw-tensor extractor
# ─────────────────────────────────────────────────────────────────────────────

def extract_raw_tensors(X_raw_batch, scaler, seq_len, device):
    """
    Recover un-scaled I, SOC, T_amb from a scaled batch.
    We need original values for the physics terms.
    """
    mean_ = torch.tensor(scaler.mean_,  dtype=torch.float32, device=device)
    std_  = torch.tensor(scaler.scale_, dtype=torch.float32, device=device)

    x_last = X_raw_batch[:, -1, :]    # [N, F] — prediction timestep
    x_orig = x_last * std_ + mean_    # un-scale

    raw = {
        "current": x_orig[:, FEATURE_COLS.index("Current(Amps)")],
        "soc"    : x_orig[:, FEATURE_COLS.index("SoC")],
        "T_amb"  : x_orig[:, FEATURE_COLS.index("Ambient Temperature")],
    }
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# 8. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train(model, train_loader, val_loader, scaler, y_scaler, device):
    """
    Full training loop for the inverse PINN.

    The single `model` is the only learnable object — no external R_model or
    dUdT_model.  The optimizer drives all three output heads jointly.

    Logs per epoch (printed every 50 epochs):
        Total Loss | Data MSE | Physics MSE | Penalty R | Penalty dUdT | Val MSE | LR
    """
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA
    )

    history = {
        "loss"       : [],
        "mse_data"   : [],
        "mse_phys"   : [],
        "penalty_R"  : [],
        "penalty_dUdT": [],
        "val_mse"    : [],
    }

    for epoch in range(1, EPOCHS + 1):
        model.train()
        ep_loss = ep_data = ep_phys = ep_pR = ep_pdU = 0.0
        n_batches = 0

        for X_batch, y_batch, t_batch, mask_batch in train_loader:
            X_batch    = X_batch.to(device)
            y_batch    = y_batch.to(device)
            t_batch    = t_batch.to(device)
            mask_batch = mask_batch.to(device)

            optimizer.zero_grad()

            # ── Forward pass — unpack all three outputs + dT/dt ──────────────
            T_pred, R_pred, dUdT_pred, dT_dt = get_dT_dt_autograd(
                model, X_batch, t_batch
            )

            # ── Physics residual — uses network's own R_θ and dU/dT_θ ────────
            raw = extract_raw_tensors(X_batch, scaler, SEQ_LEN, device)
            res = physics_residual(T_pred, R_pred, dUdT_pred, dT_dt, raw)

            # ── Initial condition: anchor to first measured temperature ────────
            T_0 = y_batch[0].detach()

            # ── Composite loss ────────────────────────────────────────────────
            loss, l_d, l_p, _, l_pR, l_pdU = pinn_loss(
                T_pred, R_pred, dUdT_pred,
                y_batch, res,
                T_pred[0], T_0,
                mask_batch
            )

            loss.backward()
            # Gradient clipping — all params live in a single model now
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            ep_loss += loss.item()
            ep_data += l_d
            ep_phys += l_p
            ep_pR   += l_pR
            ep_pdU  += l_pdU
            n_batches += 1

        scheduler.step()

        # ── Validation pass (temperature MSE only) ────────────────────────────
        model.eval()
        val_mse = 0.0
        n_val   = 0
        with torch.no_grad():
            for X_v, y_v, _, _m in val_loader:
                X_v = X_v.to(device)
                y_v = y_v.to(device)
                T_v, _, _ = model(X_v)            # only need T_θ for val MSE
                val_mse += torch.mean((T_v - y_v) ** 2).item()
                n_val   += 1

        avg = lambda x: x / max(n_batches, 1)
        history["loss"].append(avg(ep_loss))
        history["mse_data"].append(avg(ep_data))
        history["mse_phys"].append(avg(ep_phys))
        history["penalty_R"].append(avg(ep_pR))
        history["penalty_dUdT"].append(avg(ep_pdU))
        history["val_mse"].append(val_mse / max(n_val, 1))

        if epoch % 50 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:4d}/{EPOCHS}  "
                f"Loss={avg(ep_loss):.4f}  "
                f"DataMSE={avg(ep_data):.4f}  "
                f"PhysMSE={avg(ep_phys):.4f}  "
                f"PenR={avg(ep_pR):.2e}  "
                f"PendUdT={avg(ep_pdU):.2e}  "
                f"ValMSE={val_mse/max(n_val,1):.4f}  "
                f"LR={scheduler.get_last_lr()[0]:.2e}"
            )

    return history


# ─────────────────────────────────────────────────────────────────────────────
# 9. EVALUATION & KPI REPORT
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, test_loader, scaler, y_scaler, device):
    """
    Run inference on the test split and report:
      • Temperature KPIs: Max Absolute Error, MSE, RMSE, MAE
      • Physics residual statistics (mean, std)
      • Discovered parameter statistics: R_θ and dU/dT_θ mean ± std

    Returns
    -------
    T_pred_np : [N]  predicted temperatures
    T_true_np : [N]  measured temperatures
    res_np    : [N]  physics residuals
    t_np      : [N]  timestamps
    R_np      : [N]  discovered resistance values
    dUdT_np   : [N]  discovered entropic coefficient values
    """
    model.eval()

    all_pred, all_true, all_res, all_t = [], [], [], []
    all_R,    all_dUdT                 = [], []

    with torch.no_grad():
        for X_batch, y_batch, t_batch, _mask in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            t_batch = t_batch.to(device)

            # Unpack all three outputs
            T_pred, R_pred, dUdT_pred, dT_dt = get_dT_dt_autograd(
                model, X_batch, t_batch
            )
            raw = extract_raw_tensors(X_batch, scaler, SEQ_LEN, device)
            res = physics_residual(T_pred, R_pred, dUdT_pred, dT_dt, raw)

            all_pred.append(T_pred.cpu().numpy())
            all_true.append(y_batch.cpu().numpy())
            all_res.append(res.cpu().numpy())
            all_t.append(t_batch.cpu().numpy())
            all_R.append(R_pred.cpu().numpy())
            all_dUdT.append(dUdT_pred.cpu().numpy())

    T_pred_np = np.concatenate(all_pred)
    T_true_np = np.concatenate(all_true)
    res_np    = np.concatenate(all_res)
    t_np      = np.concatenate(all_t)
    R_np      = np.concatenate(all_R)
    dUdT_np   = np.concatenate(all_dUdT)

    # Unscale temperatures back to °C for interpretable KPIs
    T_pred_np = y_scaler.inverse_transform(T_pred_np.reshape(-1, 1)).ravel()
    T_true_np = y_scaler.inverse_transform(T_true_np.reshape(-1, 1)).ravel()

    errors  = np.abs(T_pred_np - T_true_np)
    max_err = errors.max()
    mse     = np.mean((T_pred_np - T_true_np) ** 2)
    mae     = errors.mean()
    rmse    = math.sqrt(mse)

    kpi_max_ok = "✓ PASS" if max_err <= 1.0 else "✗ FAIL"
    kpi_mse_ok = "✓ PASS" if mse     <= 0.5 else "✗ FAIL"

    print("\n" + "=" * 60)
    print("         EVALUATION REPORT — INVERSE PINN (P45B)")
    print("=" * 60)
    print(f"  Samples evaluated       : {len(T_true_np):,}")
    print(f"  MSE   (°C²)             : {mse:.4f}   Target ≤ 0.50  [{kpi_mse_ok}]")
    print(f"  RMSE  (°C)              : {rmse:.4f}")
    print(f"  MAE   (°C)              : {mae:.4f}")
    print(f"  Max Abs Error (°C)      : {max_err:.4f}  Target ≤ 1.00  [{kpi_max_ok}]")
    print(f"  Physics residual  μ     : {res_np.mean():.4f}  °C/s")
    print(f"  Physics residual  σ     : {res_np.std():.4f}  °C/s")
    print(f"  Discovered R_θ    μ±σ   : {R_np.mean()*1e3:.2f} ± {R_np.std()*1e3:.2f}  mΩ"
          f"   (bounds [{R_MIN_OHM*1e3:.0f}, {R_MAX_OHM*1e3:.0f}] mΩ)")
    print(f"  Discovered dU/dT  μ±σ   : {dUdT_np.mean()*1e3:.3f} ± {dUdT_np.std()*1e3:.3f}  mV/K"
          f"   (bounds [{DUDT_MIN_V_K*1e3:.0f}, {DUDT_MAX_V_K*1e3:.0f}] mV/K)")
    print("=" * 60)

    return T_pred_np, T_true_np, res_np, t_np, R_np, dUdT_np


# ─────────────────────────────────────────────────────────────────────────────
# 10. OPS COUNT ESTIMATOR
#     Target: ≤ 500 multiply-accumulate operations per inference pass
#     Note:  This runs on the architecture alone — independent of the GPU
#            training pipeline.  It does NOT interrupt training.
# ─────────────────────────────────────────────────────────────────────────────

def estimate_ops(model):
    """
    Count approximate MACs for a single inference pass.
    For Linear layers  : MACs = in_features × out_features
    For LSTM           : MACs = 4 gates × (in + hidden) × hidden
    Target (MCU)       : ≤ 500 MACs / inference
    """
    total_macs = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            macs = module.in_features * module.out_features
            total_macs += macs
        elif isinstance(module, nn.LSTM):
            h    = module.hidden_size
            i    = module.input_size
            macs = 4 * (i + h) * h
            total_macs += macs

    kpi_ops = "✓ PASS" if total_macs <= 500 else "✗ FAIL (consider reducing hidden_dim)"
    print(f"\n[Compute] Estimated MACs / inference: {total_macs}  "
          f"Target ≤ 500  [{kpi_ops}]")
    return total_macs


# ─────────────────────────────────────────────────────────────────────────────
# 11. PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(T_pred, T_true, res_np, t_np, R_np, dUdT_np, history, out_dir):
    """
    Four-panel diagnostic plot:
      1. Predicted vs Measured temperature
      2. Absolute prediction error
      3. Physics residual over time
      4. Discovered R_θ and dU/dT_θ over time
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 14))
    fig.suptitle("Inverse PINN — Molicel P45B Parameter Discovery",
                 fontsize=14, fontweight="bold")

    # ── Panel 1: Temperature ─────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(t_np, T_true, label="Measured (thermistor)", color="royalblue",  lw=1.2)
    ax.plot(t_np, T_pred, label="PINN Prediction",       color="tomato",     lw=1.2, ls="--")
    ax.fill_between(t_np, T_true, T_pred, alpha=0.15, color="orange", label="Error band")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Temperature: Predicted vs Measured")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)

    # ── Panel 2: Absolute error ───────────────────────────────────────────────
    ax2 = axes[1]
    err = np.abs(T_pred - T_true)
    ax2.plot(t_np, err, color="darkorange", lw=1.0)
    ax2.axhline(1.0, color="red", ls="--", lw=1.5, label="Target ≤ 1 °C")
    ax2.set_ylabel("|Error| (°C)")
    ax2.set_title("Absolute Prediction Error")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # ── Panel 3: Physics residual ─────────────────────────────────────────────
    ax3 = axes[2]
    ax3.plot(t_np, res_np, color="seagreen", lw=1.0)
    ax3.axhline(0, color="black", lw=0.8, ls="--")
    ax3.set_ylabel("Residual (°C/s)")
    ax3.set_title("Physics Residual — should converge to ≈ 0")
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Discovered parameters ───────────────────────────────────────
    ax4 = axes[3]
    color_R    = "steelblue"
    color_dUdT = "mediumorchid"
    ax4.plot(t_np, R_np * 1e3, color=color_R, lw=1.0, label="R_θ (mΩ)")
    ax4.axhline(R_MIN_OHM * 1e3, color=color_R, ls=":", lw=1.0, alpha=0.6)
    ax4.axhline(R_MAX_OHM * 1e3, color=color_R, ls=":", lw=1.0, alpha=0.6,
                label=f"R bounds [{R_MIN_OHM*1e3:.0f}, {R_MAX_OHM*1e3:.0f}] mΩ")
    ax4_twin = ax4.twinx()
    ax4_twin.plot(t_np, dUdT_np * 1e3, color=color_dUdT, lw=1.0, ls="--",
                  label="dU/dT_θ (mV/K)")
    ax4_twin.axhline(DUDT_MIN_V_K * 1e3, color=color_dUdT, ls=":", lw=1.0, alpha=0.6)
    ax4_twin.axhline(DUDT_MAX_V_K * 1e3, color=color_dUdT, ls=":", lw=1.0, alpha=0.6)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("R_θ (mΩ)", color=color_R)
    ax4_twin.set_ylabel("dU/dT_θ (mV/K)", color=color_dUdT)
    ax4.set_title("Discovered Parameters — R_θ and dU/dT_θ")
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(out_dir, "pinn_prediction.png")
    plt.savefig(save_path, dpi=150)
    print(f"[Plot] Saved → {save_path}")
    plt.close()

    # ── Training loss curve ───────────────────────────────────────────────────
    fig2, ax5 = plt.subplots(figsize=(10, 4))
    epochs_x = list(range(1, len(history["loss"]) + 1))
    ax5.plot(epochs_x, history["loss"],          label="Total Loss",      color="black")
    ax5.plot(epochs_x, history["mse_data"],      label="Data MSE",        color="royalblue",    ls="--")
    ax5.plot(epochs_x, history["mse_phys"],      label="Physics MSE",     color="tomato",       ls="--")
    ax5.plot(epochs_x, history["penalty_R"],     label="Penalty R",       color="steelblue",    ls="-.")
    ax5.plot(epochs_x, history["penalty_dUdT"],  label="Penalty dU/dT",   color="mediumorchid", ls="-.")
    ax5.plot(epochs_x, history["val_mse"],       label="Val MSE",         color="seagreen",     ls=":")
    ax5.set_xlabel("Epoch"); ax5.set_ylabel("Loss")
    ax5.set_title("Training Loss Breakdown — Inverse PINN")
    ax5.legend(ncol=2); ax5.set_yscale("log"); ax5.grid(True, alpha=0.3)
    plt.tight_layout()
    lp = os.path.join(out_dir, "training_loss.png")
    plt.savefig(lp, dpi=150)
    print(f"[Plot] Saved → {lp}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 12. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] Using device: {device}")

    # ── Load data ─────────────────────────────────────────────────────────────
    df = load_all_csvs(CSV_DIR)

    # ── Build sequences ───────────────────────────────────────────────────────
    X_raw, y_raw, t_raw, boundary_mask = build_sequences(df, seq_len=SEQ_LEN)
    print(f"[Data] X_raw shape: {X_raw.shape}  y_raw shape: {y_raw.shape}")

    X_tr, X_te, y_tr, y_te, t_tr, t_te, m_tr, m_te, scaler, y_scaler = \
        split_and_scale(X_raw, y_raw, t_raw, boundary_mask)

    train_ds     = BatteryDataset(X_tr, y_tr, t_tr, m_tr, augment=True)
    test_ds      = BatteryDataset(X_te, y_te, t_te, m_te, augment=False)
    # shuffle=False is required — finite-difference dT/dt needs temporal order
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # ── Build single unified model ────────────────────────────────────────────
    # No external R_model or dUdT_model — all three outputs come from `model`.
    n_features = X_raw.shape[2]
    model      = build_model(n_features, SEQ_LEN, HIDDEN_DIM, NUM_LAYERS).to(device)

    # ── MCU ops estimate (informational — does NOT block GPU training) ─────────
    estimate_ops(model)

    # ── Train ─────────────────────────────────────────────────────────────────
    print("\n[Training] Starting …")
    t0 = time.time()
    history = train(model, train_loader, test_loader, scaler, y_scaler, device)
    print(f"[Training] Done in {time.time() - t0:.1f}s")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    T_pred, T_true, res_np, t_np, R_np, dUdT_np = evaluate(
        model, test_loader, scaler, y_scaler, device
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_results(T_pred, T_true, res_np, t_np, R_np, dUdT_np, history, OUTPUT_DIR)

    # ── Save checkpoint ───────────────────────────────────────────────────────
    # Checkpoint now stores only the single unified model — no separate
    # R_state / dUdT_state keys needed.
    ckpt_path = os.path.join(OUTPUT_DIR, "pinn_inverse_model.pt")
    torch.save({
        "model_state"   : model.state_dict(),
        "scaler_mean"   : scaler.mean_,
        "scaler_scale"  : scaler.scale_,
        "y_scaler_mean" : y_scaler.mean_,
        "y_scaler_scale": y_scaler.scale_,
        "config"       : {
            "seq_len"   : SEQ_LEN,
            "hidden_dim": HIDDEN_DIM,
            "n_layers"  : NUM_LAYERS,
            "n_features": n_features,
        },
        # Snapshot the discovered parameter stats for provenance
        "discovered"   : {
            "R_mean_ohm"    : float(R_np.mean()),
            "R_std_ohm"     : float(R_np.std()),
            "dUdT_mean_vk"  : float(dUdT_np.mean()),
            "dUdT_std_vk"   : float(dUdT_np.std()),
        },
    }, ckpt_path)
    print(f"[Save] Checkpoint → {ckpt_path}")

    # ── Inference speed benchmark (GPU/CPU) ───────────────────────────────────
    model.eval()
    dummy  = torch.zeros(1, SEQ_LEN, n_features, device=device)
    warmup, runs = 20, 500
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(dummy)
    t_start = time.perf_counter()
    for _ in range(runs):
        with torch.no_grad():
            _ = model(dummy)
    fps = runs / (time.perf_counter() - t_start)
    print(
        f"\n[Benchmark] Inference throughput: {fps:.0f} inferences/s  "
        f"(GPU/CPU ≠ MCU speed — export to ONNX/TFLite for real MCU profiling)"
    )


if __name__ == "__main__":
    main()