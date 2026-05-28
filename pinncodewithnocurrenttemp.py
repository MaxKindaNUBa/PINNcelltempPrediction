"""
=============================================================================
Physics-Informed Neural Network (PINN) — Battery Cell Temperature Prediction
Production-Ready Single-File Implementation

Governing Equation (Lumped-Capacity Thermal Model):
  dT/dt = (1/m·c_p) · [ I²·R(SoC,T) + I·T·(dU/dT)(SoC) − h_eff·(T − T_amb) ]

Architecture Change (v2):
  The network now predicts dT/dt (°C/s) instead of absolute temperature.
  For each datapoint, the absolute prediction is reconstructed as:
      T_pred_absolute = T_current + (dTdt_pred * dt)
  where T_current is the measured temperature at time t, and dt is derived
  from the raw time column. No recurrence / rollout is used.

Usage:
  python pinn.py          ← that's it

The script auto-detects CSV files and column names, splits data, trains,
evaluates, saves plots to outputs/, and saves the final model checkpoint.
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os, sys, math, time, glob, warnings, random, shutil
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.preprocessing import RobustScaler
from collections import defaultdict

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL CONSTANTS — adjust if you have better measurements
# ─────────────────────────────────────────────────────────────────────────────
MASS_KG         = 0.070      # [kg]      Molicel P45B cell mass
CP_J_PER_KG_K   = 900.0       # [J/kg·K]  specific heat capacity
H_W_PER_M2_K    = 10.0        # [W/m²·K]  convective coefficient (natural conv.)
SURFACE_AREA_M2 = 0.005480     # [m²]      21700 cylinder surface area
H_EFF           = H_W_PER_M2_K * SURFACE_AREA_M2  # [W/K]

# Physical parameter prior ranges (for soft constraints)
R_PRIOR_OHM     = 0.010       # [Ω]  prior mean for internal resistance
R_SIGMA_OHM     = 0.015       # [Ω]  prior std  (covers 1–30 mΩ range)
DUDT_PRIOR      = 0.0         # [V/K] prior mean for dU/dT
DUDT_SIGMA      = 5e-4        # [V/K] prior std

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
HIDDEN_DIM       = 64
NUM_LAYERS       = 2
DROPOUT          = 0.30
BATCH_SIZE       = 32
MAX_EPOCHS       = 2000
LR_INIT          = 5e-4
LR_MIN           = 1e-6
WEIGHT_DECAY     = 1e-3
GRAD_CLIP        = 1.0
EARLY_STOP_PAT   = 300        # patience in epochs
WARMUP_EPOCHS    = 10         # linear LR warmup
TRAIN_FRAC       = 0.70
VAL_FRAC         = 0.15
# TEST_FRAC = 1 - TRAIN_FRAC - VAL_FRAC = 0.15

# Loss weights — data loss always dominates; physics weight is adaptive
# NOTE: LAMBDA_IC removed — no longer needed since we predict dT/dt and
#       add it to the true T_current, making an IC loss physically redundant.
LAMBDA_PHYSICS_INIT = 0.01    # starting physics weight, adapted each epoch
PHYSICS_ADAPT_FREQ  = 10      # re-balance physics weight every N epochs

OUTPUT_DIR = "outputs"
LOG_LOSS_SCALE = 10000.0
FINAL_CKPT_PATH = os.path.join(OUTPUT_DIR, "final_pinn.pt")

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN AUTO-DETECTION
# ─────────────────────────────────────────────────────────────────────────────

# Keyword maps for fuzzy column detection
_TEMP_KEYWORDS    = ["temp to predict", "cell temp", "surface temp", "t_cell",
                     "temperature", "temp_out", "target_temp"]
_CURRENT_KEYWORDS = ["current", "amps", "amp", "i(a)", "current(a"]
_VOLTAGE_KEYWORDS = ["voltage", "volt", "v(v", "u(v"]
_SOC_KEYWORDS     = ["soc", "state of charge", "capacity"]
_TAMB_KEYWORDS    = ["ambient", "t_amb", "temp_amb", "room temp", "env"]
_TIME_KEYWORDS    = ["time", "t(s", "timestamp", "seconds", "elapsed"]
_TINPUT_KEYWORDS  = ["current temp", "input temp", "sensor temp", "t_in",
                     "thermocouple", "ntc"]


def _fuzzy_find(cols, keywords, exclude=None):
    """Return the first column whose lower-case name contains any keyword."""
    exclude = exclude or []
    cols_lower = [c.lower() for c in cols]
    for kw in keywords:
        for i, cl in enumerate(cols_lower):
            if kw in cl and cols[i] not in exclude:
                return cols[i]
    return None


def detect_columns(df: pd.DataFrame):
    """
    Auto-detect which columns serve as target, current, voltage, SoC,
    ambient temperature, time, and input temperature sensor.

    Returns a dict mapping role → column_name (or None if not found).
    """
    cols = list(df.columns)

    target  = _fuzzy_find(cols, _TEMP_KEYWORDS)
    current = _fuzzy_find(cols, _CURRENT_KEYWORDS)
    voltage = _fuzzy_find(cols, _VOLTAGE_KEYWORDS)
    soc     = _fuzzy_find(cols, _SOC_KEYWORDS)
    t_amb   = _fuzzy_find(cols, _TAMB_KEYWORDS)
    time_c  = _fuzzy_find(cols, _TIME_KEYWORDS)
    t_in    = _fuzzy_find(cols, _TINPUT_KEYWORDS, exclude=[target] if target else [])

    return dict(target=target, current=current, voltage=voltage,
                soc=soc, t_amb=t_amb, time_col=time_c, t_in=t_in)

class BatteryLookupTables:
    def __init__(self, dudt_csv="dudt_table.csv", r_csv="Rtable.csv", device="cpu"):
        self.device = device
        
        # ─── 1. Load and process dU/dT table (1D) ───
        # User requested: add headings and drop ambient temp (column 1)
        dudt_df = pd.read_csv(dudt_csv, header=None, names=['dUdT', 'Temp', 'SoC'])
        dudt_df = dudt_df.drop(columns=['Temp'])
        dudt_df = dudt_df.sort_values('SoC').reset_index(drop=True)
        
        self.dudt_soc = torch.tensor(dudt_df['SoC'].values, dtype=torch.float32, device=device)
        self.dudt_val = torch.tensor(dudt_df['dUdT'].values, dtype=torch.float32, device=device)
        
        # ─── 2. Load and process R table (2D) ───
        # First col is Temp, headers are SoC
        r_df = pd.read_csv(r_csv, index_col=0)
        
        # Convert axes to tensors
        self.r_temp = torch.tensor(r_df.index.values.astype(float), dtype=torch.float32, device=device)
        self.r_soc = torch.tensor(r_df.columns.values.astype(float), dtype=torch.float32, device=device)
        
        # Convert values to 2D tensor (Values are in mΩ, multiply by 1e-3 to get pure Ohms)
        self.r_val = torch.tensor(r_df.values, dtype=torch.float32, device=device) * 1e-3 

    def get_dUdT(self, soc_batch):
        """1D Linear Interpolation in PyTorch (maintains gradients if needed)"""
        idx = torch.bucketize(soc_batch, self.dudt_soc)
        idx = torch.clamp(idx, 1, len(self.dudt_soc) - 1)
        
        x0, x1 = self.dudt_soc[idx - 1], self.dudt_soc[idx]
        y0, y1 = self.dudt_val[idx - 1], self.dudt_val[idx]
        
        weight = torch.clamp((soc_batch - x0) / (x1 - x0), 0.0, 1.0)
        return y0 + weight * (y1 - y0)

    def get_R(self, temp_batch, soc_batch):
        """2D Bilinear Interpolation in PyTorch (crucial for propagating T_pred gradients)"""
        x_idx = torch.clamp(torch.bucketize(temp_batch, self.r_temp), 1, len(self.r_temp) - 1)
        y_idx = torch.clamp(torch.bucketize(soc_batch, self.r_soc), 1, len(self.r_soc) - 1)
        
        x0, x1 = self.r_temp[x_idx - 1], self.r_temp[x_idx]
        wx = torch.clamp((temp_batch - x0) / (x1 - x0), 0.0, 1.0)
        
        y0, y1 = self.r_soc[y_idx - 1], self.r_soc[y_idx]
        wy = torch.clamp((soc_batch - y0) / (y1 - y0), 0.0, 1.0)
        
        # 4 corners of the grid cell
        z00 = self.r_val[x_idx - 1, y_idx - 1]
        z10 = self.r_val[x_idx, y_idx - 1]
        z01 = self.r_val[x_idx - 1, y_idx]
        z11 = self.r_val[x_idx, y_idx]
        
        # Bilinear mix
        z_x0 = z00 + wx * (z10 - z00)
        z_x1 = z01 + wx * (z11 - z01)
        return z_x0 + wy * (z_x1 - z_x0)
    
    
# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_csvs(csv_dir: str = "."):
    """
    Auto-discover and load all CSVs in csv_dir.
    Returns list of (stem, DataFrame) tuples, each with validated columns.
    """
    csv_files = (sorted(glob.glob(os.path.join(csv_dir, "*.csv"))) +
                 sorted(glob.glob(os.path.join(csv_dir, "*.xlsx"))) +
                 sorted(glob.glob(os.path.join(csv_dir, "*.xls"))))
    if not csv_files:
        print(f"[ERROR] No CSV/XLSX files found in '{os.path.abspath(csv_dir)}'.")
        print("        Place your dataset file(s) in the same folder as pinn.py")
        sys.exit(1)

    print(f"\n[Data] Found {len(csv_files)} file(s) in: {os.path.abspath(csv_dir)}")

    datasets = []
    col_map_global = None

    for fpath in csv_files:
        stem = os.path.splitext(os.path.basename(fpath))[0]
        try:
            ext = os.path.splitext(fpath)[1].lower()
            if ext in (".xlsx", ".xls"):
                df = pd.read_excel(fpath)
            else:
                df = pd.read_csv(fpath)
        except Exception as e:
            print(f"  ✗ Could not read '{fpath}': {e}")
            continue

        cm = detect_columns(df)

        if cm["target"] is None:
            print(f"  ✗ Skipping '{stem}': could not find a temperature target column")
            continue
        if cm["current"] is None:
            print(f"  ✗ Skipping '{stem}': could not find a current column")
            continue
        if cm["time_col"] is None:
            # Synthesize a time column from row index
            df["_time_synth"] = np.arange(len(df), dtype=np.float32)
            cm["time_col"] = "_time_synth"
            print(f"  ⚠  '{stem}': no time column found — synthesising from row index")
        if cm["t_amb"] is None:
            # Use mean of target as a rough ambient approximation
            df["_t_amb_synth"] = df[cm["target"]].iloc[0]
            cm["t_amb"] = "_t_amb_synth"
            print(f"  ⚠  '{stem}': no ambient temp column — using mean target temp")

        # Validate column map is consistent across files
        if col_map_global is None:
            col_map_global = cm
            print(f"  ✓  Detected column roles from '{stem}':")
            for role, col in cm.items():
                print(f"       {role:12s} → {col}")
        else:
            # Allow per-file overrides but keep role names consistent
            for role in ["target", "current"]:
                if cm[role] != col_map_global[role]:
                    print(f"  ⚠  '{stem}': column for '{role}' differs "
                          f"({cm[role]} vs {col_map_global[role]}) — skipping file")
                    cm = None
                    break
            if cm is None:
                continue

        # Build a clean dataframe with standardised column names
        keep = {
            "target":   cm["target"],
            "current":  cm["current"],
            "time":     cm["time_col"],
            "t_amb":    cm["t_amb"],
        }
        optional = {"voltage": cm["voltage"], "soc": cm["soc"], "t_in": cm["t_in"]}
        for role, col in optional.items():
            if col is not None:
                keep[role] = col

        rename = {v: k for k, v in keep.items()}
        df2 = df[list(keep.values())].rename(columns=rename).copy()

        # SoC correction (some datasets encode SoC as negative)
        if "soc" in df2.columns:
            df2["soc"] = df2["soc"].where(df2["soc"] >= 0, 1 + df2["soc"])
            df2["soc"] = df2["soc"].clip(0, 1)

        # Drop rows with NaN in any used column
        n_before = len(df2)
        df2.dropna(inplace=True)
        n_dropped = n_before - len(df2)

        if len(df2) < 10:
            print(f"  ✗ Skipping '{stem}': too few valid rows ({len(df2)})")
            continue

        # Sort by time
        df2.sort_values("time", inplace=True)
        df2.reset_index(drop=True, inplace=True)

        df2["_exp"] = stem   # experiment identifier
        datasets.append((stem, df2))
        print(f"  ✓  Loaded '{stem}': {len(df2):,} rows"
              + (f" (dropped {n_dropped} NaN rows)" if n_dropped else ""))

    if not datasets:
        print("[ERROR] No usable CSV files. Exiting.")
        sys.exit(1)

    return datasets, col_map_global


def build_feature_matrix(datasets):
    """
    Concatenate all experiments into a single DataFrame.
    Returns (full_df, feature_cols, raw_cols).

    feature_cols : columns fed into the neural network as inputs.
                   't_in' (current temp) is intentionally excluded so the
                   network cannot use temperature continuity as a shortcut
                   and is forced to learn current/SoC-driven heating.

    raw_cols     : columns stored in X_r (unscaled) for use in physics
                   residual computation and T_pred reconstruction.
                   Always includes 't_in' when available, because:
                     T_pred_absolute = T_current + dTdt_pred * dt
                   requires T_current at every step regardless of whether
                   the NN sees it.
    """
    all_dfs = []
    for stem, df in datasets:
        all_dfs.append(df)
    full_df = pd.concat(all_dfs, ignore_index=True)

    # ── NN input features (t_in deliberately excluded) ───────────────────
    feature_cols = ["current", "t_amb"]
    for col in ["voltage", "soc"]:          # t_in intentionally omitted
        if col in full_df.columns and full_df[col].notna().all():
            feature_cols.append(col)

    # ── Raw columns for X_r (physics + reconstruction) ───────────────────
    # Always mirrors feature_cols PLUS t_in (needed for T_current).
    raw_cols = list(feature_cols)           # start with NN features
    if "t_in" in full_df.columns and full_df["t_in"].notna().all():
        raw_cols.append("t_in")            # append t_in for reconstruction
    else:
        raise ValueError(
            "[build_feature_matrix] 't_in' (current temp) column is required "
            "for dT/dt reconstruction (T_pred = T_current + dTdt*dt) but was "
            "not found or contains NaN values in the dataset."
        )

    print(f"\n[Data] NN input features : {feature_cols}  (t_in excluded — no shortcut)")
    print(f"[Data] Raw cols (X_r)    : {raw_cols}  (t_in available for reconstruction)")
    print(f"[Data] Target column     : 'target'")
    print(f"[Data] Total samples     : {len(full_df):,}")

    return full_df, feature_cols, raw_cols


# ─────────────────────────────────────────────────────────────────────────────
# CHRONOLOGICAL SPLIT — no leakage
# ─────────────────────────────────────────────────────────────────────────────

def chronological_split(full_df, feature_cols, raw_cols,
                        train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """
    Split chronologically within each experiment, then pool.
    This prevents future data from leaking into training or validation.

    X   is built from feature_cols — scaled NN inputs (no t_in).
    X_r is built from raw_cols     — unscaled physics/reconstruction values
                                     (includes t_in for T_current).

    Returns numpy arrays:
        X_tr, X_val, X_te      [N, len(feature_cols)]  scaled NN inputs
        Xr_tr, Xr_val, Xr_te  [N, len(raw_cols)]      unscaled raw values
        y_tr, y_val, y_te      [N]
        t_tr, t_val, t_te      [N]  raw time in seconds
        exp_tr, exp_val, exp_te [N] experiment labels
    """
    splits = defaultdict(list)

    for exp, grp in full_df.groupby("_exp", sort=False):
        grp = grp.sort_values("time").reset_index(drop=True)
        n = len(grp)
        i_val  = int(n * train_frac)
        i_test = int(n * (train_frac + val_frac))

        X  = grp[feature_cols].values.astype(np.float32)   # NN inputs
        Xr = grp[raw_cols].values.astype(np.float32)       # raw for physics
        y  = grp["target"].values.astype(np.float32)
        t  = grp["time"].values.astype(np.float32)
        e  = np.array([exp] * n)

        splits["X_tr"].append(X[:i_val]);          splits["Xr_tr"].append(Xr[:i_val])
        splits["y_tr"].append(y[:i_val]);          splits["t_tr"].append(t[:i_val])
        splits["e_tr"].append(e[:i_val])

        splits["X_val"].append(X[i_val:i_test]);   splits["Xr_val"].append(Xr[i_val:i_test])
        splits["y_val"].append(y[i_val:i_test]);   splits["t_val"].append(t[i_val:i_test])
        splits["e_val"].append(e[i_val:i_test])

        splits["X_te"].append(X[i_test:]);         splits["Xr_te"].append(Xr[i_test:])
        splits["y_te"].append(y[i_test:]);         splits["t_te"].append(t[i_test:])
        splits["e_te"].append(e[i_test:])

    def cat(key): return np.concatenate(splits[key], axis=0)

    X_tr,  Xr_tr,  y_tr,  t_tr,  e_tr  = cat("X_tr"),  cat("Xr_tr"),  cat("y_tr"),  cat("t_tr"),  cat("e_tr")
    X_val, Xr_val, y_val, t_val, e_val = cat("X_val"), cat("Xr_val"), cat("y_val"), cat("t_val"), cat("e_val")
    X_te,  Xr_te,  y_te,  t_te,  e_te  = cat("X_te"),  cat("Xr_te"),  cat("y_te"),  cat("t_te"),  cat("e_te")

    print(f"\n[Split] Train:  {len(y_tr):>6,} samples")
    print(f"[Split] Val:    {len(y_val):>6,} samples")
    print(f"[Split] Test:   {len(y_te):>6,} samples")

    return (X_tr,  Xr_tr,  y_tr,  t_tr,  e_tr,
            X_val, Xr_val, y_val, t_val, e_val,
            X_te,  Xr_te,  y_te,  t_te,  e_te)


# ─────────────────────────────────────────────────────────────────────────────
# SCALING — fit ONLY on train, transform val/test
# ─────────────────────────────────────────────────────────────────────────────

def fit_scalers(X_tr, y_tr):
    """
    RobustScaler on inputs (robust to outliers/spikes in current).
    StandardScaler equivalent via RobustScaler on target.
    Returns scalers and transformed arrays.
    NOTE: we do NOT scale y for physics computation — only for data loss.
    """
    x_scaler = RobustScaler()
    X_tr_s = x_scaler.fit_transform(X_tr)

    # Keep y in physical °C — data loss will use MSE in °C² (interpretable)
    # No y scaling: avoids the unit mismatch bug in the original.
    return x_scaler, X_tr_s


def apply_scalers(x_scaler, X):
    return x_scaler.transform(X).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# BOUNDARY MASK — marks valid physics positions (not across experiment edges)
# ─────────────────────────────────────────────────────────────────────────────

def make_boundary_mask(exp_labels):
    """
    Returns bool array [N]: True where physics residual evaluation is valid.
    False at index 0 of each experiment group (state before this step is
    from a different experiment, so physics context is ambiguous).

    NOTE: In the dT/dt architecture, there are no finite differences, so
    all interior points are valid. Only the first sample per experiment is
    masked out as a conservative choice.
    """
    mask = np.ones(len(exp_labels), dtype=bool)
    prev = None
    for i, e in enumerate(exp_labels):
        if e != prev:
            mask[i] = False
        prev = e
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# DT EXTRACTION HELPER
# ─────────────────────────────────────────────────────────────────────────────

def extract_dt(t: torch.Tensor) -> torch.Tensor:
    """
    Return per-sample dt directly from the raw time column.

    The dataset's time(s) column stores the recording interval between
    datapoints (e.g. 5 s or 10 s), NOT cumulative elapsed time.
    Each value IS the dt for that sample, so we use it as-is.

    Args:
        t : [N] raw time values from the dataloader (seconds)

    Returns:
        dt : [N] positive time deltas in seconds, clamped to >= 0.1 s
    """
    return t.clamp(min=0.1)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class BatteryDataset(Dataset):
    """
    Each sample: (X_scaled, y_celsius, t_seconds, boundary_valid, X_raw)
    X_raw is kept for physics computation (unscaled current, T_amb, T_current, etc.)
    """
    def __init__(self, X_scaled, X_raw, y, t, mask, augment=False, noise_std=0.005):
        self.X  = torch.tensor(X_scaled, dtype=torch.float32)
        self.Xr = torch.tensor(X_raw,    dtype=torch.float32)
        self.y  = torch.tensor(y,        dtype=torch.float32)
        self.t  = torch.tensor(t,        dtype=torch.float32)
        self.m  = torch.tensor(mask,     dtype=torch.bool)
        self.augment   = augment
        self.noise_std = noise_std

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return x, self.Xr[idx], self.y[idx], self.t[idx], self.m[idx]


def make_loader(X_s, X_r, y, t, mask, batch_size, shuffle=False, augment=False):
    ds = BatteryDataset(X_s, X_r, y, t, mask, augment=augment)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=(shuffle), pin_memory=True, num_workers=0)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """Pre-activated residual block with LayerNorm."""
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class PINNMLP(nn.Module):
    """
    Forward MLP-PINN with residual connections.

    Outputs:
        dTdt_pred [N] — predicted rate of temperature change [°C/s].

    The absolute temperature prediction is reconstructed OUTSIDE the model:
        T_pred_absolute = T_current + dTdt_pred * dt

    Design notes:
    - The final output layer (head_T) is initialised with weights and biases
      very close to zero.  This is critical because physically correct dT/dt
      values are very small (≈ 0.01–0.10 °C/s).  Without near-zero init the
      first few forward passes produce massive dT/dt values, which multiply by
      dt and cause huge temperature spikes that destabilise early training.
    - R and dU/dT are supplied at runtime by BatteryLookupTables.
    - LayerNorm stabilises training with the physics loss term.
    """
    def __init__(self, in_dim, hidden_dim=128, n_layers=4, dropout=0.15):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )

        self.trunk = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(hidden_dim)

        # dT/dt head — predicts rate of change in °C/s
        # NOTE: Intermediate linear uses default init for representation capacity.
        #       Only the final output layer is zeroed to prevent epoch-1 spikes.
        self.head_T = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # ── Near-zero initialisation of the output layer ───────────────────
        # Physical dT/dt is O(1e-2) °C/s. Kaiming/Xavier init would produce
        # O(1) outputs, leading to enormous temperature jumps (dTdt * dt ≈ 5°C
        # per step) that cause exploding physics residuals in epoch 1.
        # We scale the final Linear down so initial outputs ≈ 0.
        final_linear = self.head_T[-1]                        # nn.Linear(32, 1)
        nn.init.normal_(final_linear.weight, mean=0.0, std=1e-2)
        nn.init.constant_(final_linear.bias,              val=0.0)

    def forward(self, x):
        feat = self.input_proj(x)               # [N, H]
        feat = self.trunk(feat)                 # [N, H]
        feat = self.norm_out(feat)              # [N, H]

        dTdt_pred = self.head_T(feat).squeeze(-1)   # [N]  °C/s

        return dTdt_pred


# ─────────────────────────────────────────────────────────────────────────────
# PHYSICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_physics_residual(dTdt_pred, T_current, SoC, lookup_tables, I, T_amb, mask):
    """
    Compute the lumped-capacity thermal ODE residual in physical units (°C/s).

    ODE RHS:
        dT_physics = (1/m·c_p) · [I²·R(T,SoC) + I·(T+273.15)·dU/dT(SoC)
                                   − h_eff·(T − T_amb)]

    Because the model now directly predicts dT/dt, no finite differences are
    needed.  The residual is simply the gap between the network's prediction
    and what the physics ODE says the derivative should be:

        residual = (dTdt_pred − dT_physics) * mask

    R and dU/dT are obtained via differentiable bilinear / linear interpolation
    from BatteryLookupTables, so gradients still flow back into the network
    through the physics loss term.

    Args:
        dTdt_pred   : [N] model output (°C/s)
        T_current   : [N] measured temperature at time t (°C)  — used for R
                          look-up and the entropic / convection terms
        SoC         : [N] state of charge [0, 1]
        lookup_tables: BatteryLookupTables instance
        I           : [N] current (A)
        T_amb       : [N] ambient temperature (°C)
        mask        : [N] bool — False at experiment boundaries

    Returns:
        residual : [N] in °C/s, zeroed at masked positions
    """
    inv_mcp = 1.0 / (MASS_KG * CP_J_PER_KG_K)

    # ── Look up R and dU/dT from tables ───────────────────────────────────
    # Convert SoC from [0, 1] scale to [0, 100] % scale for the tables
    SoC_percent = SoC * 100.0

    # T_current drives the R(T, SoC) look-up; gradients back-prop through
    # the bilinear interpolation weight wx if autograd is active.
    R_actual    = lookup_tables.get_R(T_current, SoC_percent)    # [N], Ω
    dUdT_actual = lookup_tables.get_dUdT(SoC_percent)            # [N], V/K

    # ── RHS of the ODE ───────────────────────────────────────────────────
    T_K      = T_current + 273.15            # °C → K (entropic term needs K)
    Q_joule  = I**2 * R_actual              # Joule heating [W]
    Q_entr   = I * T_K * dUdT_actual       # Reversible (Peltier) heat [W]
    Q_conv   = H_EFF * (T_current - T_amb)  # Convective loss [W]

    dT_physics = inv_mcp * (Q_joule + Q_entr - Q_conv)   # [N], °C/s

    # ── Residual ─────────────────────────────────────────────────────────
    # No finite differences needed: the model predicts dTdt directly.
    residual = (dTdt_pred - dT_physics) * mask.float()   # [N]

    return residual


# ─────────────────────────────────────────────────────────────────────────────
# LOSS FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_loss(dTdt_pred, T_current, dt, y_true, residual, mask, lambda_physics):
    """
    Composite Forward-PINN loss (all terms in interpretable physical units).

    Architecture change: the network predicts dT/dt, so we reconstruct the
    absolute temperature once before computing the data loss:
        T_pred_absolute = T_current + dTdt_pred * dt

    L = MSE_data       → MSE( T_pred_absolute , y_true )  [°C²]
      + λ_p · MSE_phys → MSE( residual )                  [(°C/s)²]

    NOTE: The Initial Condition loss (L_ic) has been removed.  It was an
    anchor that pulled T_pred toward y_true at experiment boundaries.  In
    the dT/dt formulation this is no longer needed: adding dT/dt * dt to
    the *true* T_current already guarantees the prediction is anchored to the
    real measurement at every single step.

    Args:
        dTdt_pred    : [N] network output (°C/s)
        T_current    : [N] unscaled current temperature (°C)  — from X_r
        dt           : [N] time delta for this step (s)       — from extract_dt
        y_true       : [N] target temperature at t+1 (°C)
        residual     : [N] physics residual (°C/s), zeros at boundaries
        mask         : [N] bool — True at valid (non-boundary) positions
        lambda_physics: scalar physics loss weight

    Returns:
        (total_loss, dict_of_components)
    """
    # ── Reconstruct absolute temperature prediction ───────────────────────
    T_pred_absolute = T_current + dTdt_pred * dt       # [N], °C

    # 1. Data loss — MSE between reconstructed T and next-step ground truth
    L_data = torch.mean((T_pred_absolute - y_true) ** 2)

    # 2. Physics loss — only valid (non-boundary) positions
    n_valid = mask.float().sum().clamp(min=1)
    L_phys = (residual ** 2 * mask.float()).sum() / n_valid

    total = L_data + lambda_physics * L_phys

    components = dict(
        data=L_data.item(),
        phys=L_phys.item(),
        total=total.item(),
    )
    return total, components


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE PHYSICS WEIGHT
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveWeight:
    """
    Keeps physics loss contribution ≈ target_ratio × data loss.
    Adapts lambda_physics so neither loss dominates inappropriately.
    """
    def __init__(self, init_weight=LAMBDA_PHYSICS_INIT, target_ratio=0.1, clip=(1e-4, 1.0)):
        self.w = init_weight
        self.ratio = target_ratio
        self.clip = clip

    def update(self, L_data, L_phys):
        if L_phys > 1e-8:
            desired = self.ratio * L_data / L_phys
            # Exponential moving average — smooth update
            self.w = 0.9 * self.w + 0.1 * desired
            self.w = float(np.clip(self.w, *self.clip))
        return self.w


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, feature_cols, raw_cols,
                lookup_tables, device):
    """
    Full training loop with:
    - LR warmup + cosine annealing
    - Adaptive physics weight
    - Gradient clipping
    - NaN detection
    - Early stopping
    - Verbose progress logging

    Key design:
    - feature_cols drives the NN input (no t_in).
    - raw_cols drives X_r index lookups for physics and reconstruction.
      tin_idx, current_idx, tamb_idx, soc_idx all index into raw_cols
      so they are independent of what the NN sees.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    optimizer = optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)

    # Cosine annealing with linear warmup
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return epoch / max(WARMUP_EPOCHS, 1)
        progress = (epoch - WARMUP_EPOCHS) / max(MAX_EPOCHS - WARMUP_EPOCHS, 1)
        return LR_MIN/LR_INIT + 0.5 * (1 - LR_MIN/LR_INIT) * (1 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    adaptive_w = AdaptiveWeight()

    # ── Column index resolution — all against raw_cols, NOT feature_cols ─
    # This is the critical decoupling: the NN input (X_s) uses feature_cols,
    # but all physical quantities are extracted from X_r via raw_cols indices.
    if "current" not in raw_cols:
        raise ValueError("[train_model] 'current' not found in raw_cols.")
    if "t_amb" not in raw_cols:
        raise ValueError("[train_model] 't_amb' not found in raw_cols.")
    if "soc" not in raw_cols:
        raise ValueError("[train_model] 'soc' is required for lookup-table "
                         "interpolation but was not found in raw_cols.")
    if "t_in" not in raw_cols:
        raise ValueError("[train_model] 't_in' (current temp) is required for "
                         "T_pred reconstruction but was not found in raw_cols.")

    current_idx = raw_cols.index("current")
    tamb_idx    = raw_cols.index("t_amb")
    soc_idx     = raw_cols.index("soc")
    tin_idx     = raw_cols.index("t_in")    # index of 'current temp' in X_r

    history = defaultdict(list)
    lowest_val_mse = float("inf")
    lowest_epoch   = 0
    patience_ctr = 0

    print(f"\n{'='*68}")
    print(f"  Training Forward PINN (dT/dt) — {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"  Device: {device} | Epochs: {MAX_EPOCHS} | Batch: {BATCH_SIZE}")
    print(f"{'='*68}")
    print(f"  Loss logs below are scaled by x{LOG_LOSS_SCALE:.0f}")
    print(f"  {'Epoch':>6}  {'LR':>8}  {'λ_phys':>8}  {'L_data (x1e4)':>12}  "
          f"{'L_phys (x1e4)':>12}  {'L_total (x1e4)':>13}  {'Val_MSE (x1e4)':>13}")
    print(f"  {'-'*88}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ep = defaultdict(float)
        n_batches = 0

        for X_s, X_r, y, t, mask in train_loader:
            X_s  = X_s.to(device);  X_r = X_r.to(device)
            y    = y.to(device);    t   = t.to(device)
            mask = mask.to(device)

            # ── Extract raw physical quantities from unscaled X_r ─────────
            I         = X_r[:, current_idx]          # [N], A
            T_amb     = X_r[:, tamb_idx]             # [N], °C
            SoC       = X_r[:, soc_idx]              # [N], [0, 1]
            T_current = X_r[:, tin_idx]              # [N], °C  ← 'current temp'

            # ── dt: time delta for this step (time is NOT a NN feature) ───
            dt = extract_dt(t).to(device)            # [N], s

            optimizer.zero_grad(set_to_none=True)

            # ── Forward pass: network predicts dT/dt ─────────────────────
            dTdt_pred = model(X_s)                   # [N], °C/s

            # ── Physics residual: no FD needed, point-wise comparison ─────
            residual = compute_physics_residual(
                dTdt_pred, T_current, SoC, lookup_tables, I, T_amb, mask)

            # ── Loss ──────────────────────────────────────────────────────
            lam_p = adaptive_w.w
            loss, comps = compute_loss(
                dTdt_pred, T_current, dt, y, residual, mask,
                lambda_physics=lam_p,
            )

            # NaN guard
            if torch.isnan(loss):
                print(f"\n  [WARNING] NaN loss at epoch {epoch}, batch {n_batches}. Skipping.")
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            for k, v in comps.items():
                ep[k] += v
            n_batches += 1

        scheduler.step()

        # Adaptive physics weight update (every PHYSICS_ADAPT_FREQ epochs)
        if epoch % PHYSICS_ADAPT_FREQ == 0 and n_batches > 0:
            adaptive_w.update(ep["data"] / n_batches, ep["phys"] / n_batches)

        # ── Validation ────────────────────────────────────────────────────
        # Validation MSE is computed on T_pred_absolute (°C²) so the metric
        # is directly comparable to the previous absolute-T architecture and
        # the early-stopping threshold remains in the same scale.
        model.eval()
        val_mse_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for X_s, X_r, y, t, mask in val_loader:
                X_s  = X_s.to(device);  X_r = X_r.to(device)
                y    = y.to(device);    t   = t.to(device)

                T_current_v = X_r[:, tin_idx]
                dt_v        = extract_dt(t).to(device)

                dTdt_v            = model(X_s)
                T_pred_absolute_v = T_current_v + dTdt_v * dt_v

                val_mse_sum += ((T_pred_absolute_v - y) ** 2).mean().item()
                val_n += 1

        val_mse = val_mse_sum / max(val_n, 1)

        # Record history
        for k in ["data", "phys", "total"]:
            history[k].append(ep[k] / max(n_batches, 1))
        history["val_mse"].append(val_mse)
        history["lr"].append(scheduler.get_last_lr()[0])
        history["lambda_phys"].append(adaptive_w.w)

        # ── Early stopping & checkpoint ───────────────────────────────────
        if val_mse < lowest_val_mse - 1e-4:
            lowest_val_mse = val_mse
            lowest_epoch   = epoch
            patience_ctr = 0
        else:
            patience_ctr += 1

        # ── Print progress ────────────────────────────────────────────────
        if epoch % 50 == 0 or epoch == 1 or epoch <= WARMUP_EPOCHS:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  {epoch:>6}  {lr_now:>8.2e}  {adaptive_w.w:>8.2e}  " + "    "+
                  f"{(ep['data']/max(n_batches,1))*LOG_LOSS_SCALE:>8.4f}  " + "     "+
                  f"{(ep['phys']/max(n_batches,1))*LOG_LOSS_SCALE:>8.4f}  " + "      "+
                  f"{(ep['total']/max(n_batches,1))*LOG_LOSS_SCALE:>8.4f}  "+ "     "+
                  f"{val_mse*LOG_LOSS_SCALE:>8.4f}")

        if patience_ctr >= EARLY_STOP_PAT:
            print(f"\n  [Early Stop] No improvement for {EARLY_STOP_PAT} epochs. "
                  f"Lowest Val MSE x{LOG_LOSS_SCALE:.0f}: "
                  f"{lowest_val_mse*LOG_LOSS_SCALE:.4f} at epoch {lowest_epoch}")
            break

    print(f"\n  Lowest Val MSE x{LOG_LOSS_SCALE:.0f}: "
          f"{lowest_val_mse*LOG_LOSS_SCALE:.4f} °C² at epoch {lowest_epoch}")
    print(f"{'='*68}")

    return dict(history)


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(model, test_loader, feature_cols, raw_cols, lookup_tables, device):
    # ── All indices into X_r use raw_cols, not feature_cols ──────────────
    current_idx = raw_cols.index("current") if "current" in raw_cols else 0
    tamb_idx    = raw_cols.index("t_amb")   if "t_amb"   in raw_cols else 1
    soc_idx     = raw_cols.index("soc")     if "soc"     in raw_cols else None
    tin_idx     = raw_cols.index("t_in")    if "t_in"    in raw_cols else None

    if tin_idx is None:
        raise ValueError("[evaluate_model] 't_in' not found in raw_cols — "
                         "required for T_pred reconstruction.")

    model.eval()
    preds, trues, resids, times_all = [], [], [], []
    t_currents, dTdts = [], []          # ← new: collect for baseline & lazy check

    with torch.no_grad():
        for X_s, X_r, y, t, mask in test_loader:
            X_s  = X_s.to(device);  X_r = X_r.to(device)
            y    = y.to(device);    t   = t.to(device)
            mask = mask.to(device)

            I         = X_r[:, current_idx]
            T_amb     = X_r[:, tamb_idx]
            SoC       = X_r[:, soc_idx] if soc_idx is not None else torch.zeros_like(I)
            T_current = X_r[:, tin_idx]

            dt = extract_dt(t).to(device)

            dTdt_pred       = model(X_s)
            T_pred_absolute = T_current + dTdt_pred * dt

            residual = compute_physics_residual(
                dTdt_pred, T_current, SoC, lookup_tables, I, T_amb, mask)

            preds.append(T_pred_absolute.cpu().numpy())
            trues.append(y.cpu().numpy())
            resids.append(residual.cpu().numpy())
            times_all.append(t.cpu().numpy())
            t_currents.append(T_current.cpu().numpy())   # ← new
            dTdts.append(dTdt_pred.cpu().numpy())        # ← new

    T_pred_np    = np.concatenate(preds)
    T_true_np    = np.concatenate(trues)
    res_np       = np.concatenate(resids)
    t_np         = np.concatenate(times_all)
    T_current_np = np.concatenate(t_currents)            # ← new
    dTdt_np      = np.concatenate(dTdts)                 # ← new

    # ── Model metrics ─────────────────────────────────────────────────────
    errors     = T_pred_np - T_true_np
    abs_errors = np.abs(errors)
    mse        = np.mean(errors ** 2)
    rmse       = math.sqrt(mse)
    mae        = abs_errors.mean()
    max_err    = abs_errors.max()
    r2         = 1 - np.sum(errors**2) / np.sum((T_true_np - T_true_np.mean())**2)

    # ── Naive baseline: just predict T_current as the next temperature ────
    # ── dTdt stats ────────────────────────────────────────────────────────
    mean_abs_dTdt = np.abs(dTdt_np).mean()
    std_dTdt      = dTdt_np.std()

    valid_res = res_np[res_np != 0.0]

    print(f"\n{'='*60}")
    print(f"  FINAL TEST EVALUATION — Forward PINN (dT/dt)")
    print(f"{'='*60}")
    print(f"  Samples evaluated  : {len(T_true_np):,}")
    print(f"\n  --- Model (T_pred_absolute = T_current + dTdt*dt) ---")
    print(f"  MSE                : {mse:.6f}  °C²")
    print(f"  RMSE               : {rmse:.4f}  °C")
    print(f"  MAE                : {mae:.4f}  °C")
    print(f"  Max Absolute Error : {max_err:.4f}  °C")
    print(f"  R²                 : {r2:.8f}")
    print(f"\n  --- Predicted dTdt stats (°C/s) ---")
    print(f"  Mean |dTdt_pred|   : {mean_abs_dTdt:.6f}  °C/s")
    print(f"  Std  dTdt_pred     : {std_dTdt:.6f}  °C/s")
    if valid_res.size > 0:
        print(f"\n  Physics residual μ : {valid_res.mean():.4f}  °C/s")
        print(f"  Physics residual σ : {valid_res.std():.4f}  °C/s")
    print(f"{'='*60}")

    return T_pred_np, T_true_np, res_np, t_np

# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig, name):
    p = os.path.join(OUTPUT_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Plot] → {p}")


def plot_all(T_pred, T_true, res_np, t_np, history):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n[Plots] Saving to '{OUTPUT_DIR}/'")

    # Sort by time for clean plots
    order = np.argsort(t_np)
    t_s = t_np[order]; T_p = T_pred[order]; T_t = T_true[order]
    r_s = res_np[order]
    err = T_p - T_t
    valid = r_s != 0.0

    # ── 2. Scatter: predicted vs actual ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(T_t, T_p, s=2, alpha=0.3, color="#2563EB")
    lo = min(T_t.min(), T_p.min()); hi = max(T_t.max(), T_p.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Temperature (°C)"); ax.set_ylabel("Predicted Temperature (°C)")
    r2 = 1 - np.sum(err**2) / np.sum((T_t - T_t.mean())**2)
    ax.set_title(f"Predicted vs Actual  (R²={r2:.8f})")
    ax.legend(); ax.grid(alpha=0.3)
    _save(fig, "02_scatter_pred_vs_actual.png")

    # ── 3. Error distribution ────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(err, bins=60, color="#6366F1", edgecolor="white", linewidth=0.3)
    axes[0].axvline(0, color="red", ls="--"); axes[0].set_xlabel("Error (°C)")
    axes[0].set_title(f"Error Distribution  (MAE={np.abs(err).mean():.3f}°C)")
    axes[0].grid(alpha=0.3)
    if valid.any():
        axes[1].hist(r_s[valid], bins=60, color="#059669", edgecolor="white", linewidth=0.3)
    axes[1].axvline(0, color="red", ls="--"); axes[1].set_xlabel("Physics Residual (°C/s)")
    axes[1].set_title("Physics Residual Distribution"); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, "03_error_distributions.png")

    # ── 4. Training loss curves ───────────────────────────────────────────
    epochs_x = list(range(1, len(history["total"]) + 1))

    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    axes[0].plot(epochs_x, history["total"],   label="Total",    color="black")
    axes[0].plot(epochs_x, history["data"],    label="Data MSE", color="#2563EB", ls="--")
    axes[0].plot(epochs_x, history["phys"],    label="Physics",  color="#DC2626", ls="--")
    axes[0].plot(epochs_x, history["val_mse"], label="Val MSE",  color="#059669", ls=":")
    axes[0].set_yscale("log"); axes[0].legend(ncol=3); axes[0].grid(alpha=0.3)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss (log scale)")
    axes[0].set_title("Training & Validation Loss Curves")

    ax_lr = axes[1]
    ax_lp = ax_lr.twinx()
    ax_lr.plot(epochs_x, history["lr"],           color="#6366F1", lw=1.2, label="LR")
    ax_lp.plot(epochs_x, history["lambda_phys"],  color="#D97706", lw=1.2, ls="--", label="λ_physics")
    ax_lr.set_xlabel("Epoch"); ax_lr.set_ylabel("Learning Rate", color="#6366F1")
    ax_lp.set_ylabel("λ_physics", color="#D97706")
    ax_lr.set_yscale("log"); ax_lp.set_yscale("log")
    lines1, lab1 = ax_lr.get_legend_handles_labels()
    lines2, lab2 = ax_lp.get_legend_handles_labels()
    ax_lr.legend(lines1 + lines2, lab1 + lab2); ax_lr.grid(alpha=0.3)
    ax_lr.set_title("Learning Rate & Adaptive Physics Weight Schedule")

    plt.tight_layout()
    _save(fig, "05_training_curves.png")

    print(f"  [Done] All plots saved to '{OUTPUT_DIR}/'")


# ─────────────────────────────────────────────────────────────────────────────
# SAVE FULL CHECKPOINT WITH METADATA
# ─────────────────────────────────────────────────────────────────────────────

def save_final_checkpoint(model, x_scaler, feature_cols, metrics, device):
    ckpt = {
        "model_state":   model.state_dict(),
        "x_scaler_center": x_scaler.center_,
        "x_scaler_scale":  x_scaler.scale_,
        "feature_cols":  feature_cols,
        "metrics":       metrics,
        "arch": {
            "hidden_dim": HIDDEN_DIM,
            "n_layers":   NUM_LAYERS,
            "dropout":    DROPOUT,
            "in_dim":     len(feature_cols),
            "output":     "dTdt_pred",           # documents the new output type
        },
        "physics": {
            "mass_kg": MASS_KG, "cp": CP_J_PER_KG_K,
            "h_eff": H_EFF, "R_prior": R_PRIOR_OHM,
        }
    }
    torch.save(ckpt, FINAL_CKPT_PATH)
    print(f"\n[Save] Final checkpoint → {FINAL_CKPT_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_inference(model, in_dim, device, runs=1000):
    model.eval()
    dummy = torch.zeros(1, in_dim, device=device)
    for _ in range(50):
        with torch.no_grad(): model(dummy)
    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.no_grad(): model(dummy)
    fps = runs / (time.perf_counter() - t0)
    total_macs = sum(
        m.in_features * m.out_features
        for m in model.modules() if isinstance(m, nn.Linear)
    )
    print(f"\n[Benchmark]  {fps:,.0f} inferences/s  |  ~{total_macs:,} MACs/inference")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*68}")
    print(f"  PINN Battery Temperature Prediction (dT/dt) — Production Runner")
    print(f"  Device: {device}")
    print(f"{'='*68}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Step 1: Load data ─────────────────────────────────────────────────
    try:
        csv_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        csv_dir = os.getcwd()  # fallback for interactive / notebook environments
    datasets, col_map = load_csvs(csv_dir)
    full_df, feature_cols, raw_cols = build_feature_matrix(datasets)


    # ── Step 2: Split ─────────────────────────────────────────────────────
    (X_tr,  Xr_tr,  y_tr,  t_tr,  e_tr,
     X_val, Xr_val, y_val, t_val, e_val,
     X_te,  Xr_te,  y_te,  t_te,  e_te) = chronological_split(
         full_df, feature_cols, raw_cols)

    # Boundary masks (prevent physics residual at cross-experiment boundaries)
    mask_tr  = make_boundary_mask(e_tr)
    mask_val = make_boundary_mask(e_val)
    mask_te  = make_boundary_mask(e_te)

    # ── Step 3: Scale (fit only on train, scale only NN input X not X_r) ─
    # X_r (raw_cols) is intentionally NOT scaled — physics computation needs
    # real physical units (Amps, °C) not normalised values.
    x_scaler, X_tr_s = fit_scalers(X_tr, y_tr)
    X_val_s = apply_scalers(x_scaler, X_val)
    X_te_s  = apply_scalers(x_scaler, X_te)

    # ── Step 4: Dataloaders ───────────────────────────────────────────────
    train_loader = make_loader(X_tr_s,  Xr_tr,  y_tr,  t_tr,  mask_tr,
                               BATCH_SIZE, shuffle=False, augment=True)
    val_loader   = make_loader(X_val_s, Xr_val, y_val, t_val, mask_val,
                               BATCH_SIZE, shuffle=False)
    test_loader  = make_loader(X_te_s,  Xr_te,  y_te,  t_te,  mask_te,
                               BATCH_SIZE, shuffle=False)

    # ── Step 5: Build model & lookup tables ──────────────────────────────
    in_dim = len(feature_cols)      # NN input dim excludes t_in
    model  = PINNMLP(in_dim, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)
    print(f"\n[Model] Parameters : {sum(p.numel() for p in model.parameters()):,}")
    print(f"[Model] NN inputs  : {feature_cols}")
    print(f"[Model] Output     : dTdt_pred (°C/s) — T_pred = T_current + dTdt*dt")
    print(f"[Model] T_current  : from X_r raw_cols[{raw_cols.index('t_in')}] "
          f"(not a NN input)")

    # Instantiate lookup tables once; they live on the same device as the model
    lookup_tables = BatteryLookupTables(device=str(device))
    print(f"[LUT]   R table    : {lookup_tables.r_temp.shape[0]} temps × "
          f"{lookup_tables.r_soc.shape[0]} SoC points")
    print(f"[LUT]   dU/dT table: {lookup_tables.dudt_soc.shape[0]} SoC points")

    # ── Step 6: Train ─────────────────────────────────────────────────────
    history = train_model(
        model, train_loader, val_loader, feature_cols, raw_cols,
        lookup_tables, device)

    # ── Step 7: Evaluate ─────────────────────────────────────────────────
    T_pred, T_true, res_np, t_np = evaluate_model(
        model, test_loader, feature_cols, raw_cols, lookup_tables, device)

    # ── Step 8: Plots ────────────────────────────────────────────────────
    plot_all(T_pred, T_true, res_np, t_np, history)

    # ── Step 9: Save checkpoint ───────────────────────────────────────────
    metrics = dict(
        mse=float(np.mean((T_pred - T_true)**2)),
        rmse=float(math.sqrt(np.mean((T_pred - T_true)**2))),
        mae=float(np.abs(T_pred - T_true).mean()),
        max_err=float(np.abs(T_pred - T_true).max()),
        r2=float(1 - np.sum((T_pred - T_true)**2) /
                 np.sum((T_true - T_true.mean())**2)),
    )
    save_final_checkpoint(model, x_scaler, feature_cols, metrics, device)

    # ── Step 10: Benchmark ────────────────────────────────────────────────
    benchmark_inference(model, in_dim, device)

    elapsed = time.time() - t_start
    print(f"\n[Done] Total runtime: {elapsed/60:.1f} min")
    print(f"       Outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")
    print(f"\n  RMSE = {metrics['rmse']:.4f} °C  |  MAE = {metrics['mae']:.4f} °C  "
          f"|  Max Error = {metrics['max_err']:.4f} °C  |  R² = {metrics['r2']:.8f}")


if __name__ == "__main__":
    main()
