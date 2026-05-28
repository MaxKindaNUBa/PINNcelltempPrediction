"""
=============================================================================
Data-Driven Artificial Neural Network (ANN) — Battery Cell Temperature
Production-Ready Single-File Implementation

Model: Pure MLP with residual connections.
Loss: Mean Squared Error (MSE) on temperature predictions.

Usage:
  python ann_code.py

The script auto-detects CSV files and column names, splits data chronologically, 
trains, evaluates, saves plots to outputs/, and saves the best model checkpoint.
=============================================================================
"""

import os, sys, math, time, glob, warnings, random
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler
from collections import defaultdict

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
HIDDEN_DIM       = 128
NUM_LAYERS       = 4
DROPOUT          = 0.15
BATCH_SIZE       = 256
MAX_EPOCHS       = 2000
LR_INIT          = 9e-4
LR_MIN           = 1e-5
WEIGHT_DECAY     = 1e-4
GRAD_CLIP        = 1.0
EARLY_STOP_PAT   = 150        # patience in epochs
WARMUP_EPOCHS    = 50         # linear LR warmup
TRAIN_FRAC       = 0.70
VAL_FRAC         = 0.15
# TEST_FRAC = 1 - TRAIN_FRAC - VAL_FRAC = 0.15

OUTPUT_DIR = "outputs_ann"
CKPT_PATH  = os.path.join(OUTPUT_DIR, "best_ann.pt")

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN AUTO-DETECTION
# ─────────────────────────────────────────────────────────────────────────────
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
    exclude = exclude or []
    cols_lower = [c.lower() for c in cols]
    for kw in keywords:
        for i, cl in enumerate(cols_lower):
            if kw in cl and cols[i] not in exclude:
                return cols[i]
    return None

def detect_columns(df: pd.DataFrame):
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

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_csvs(csv_dir: str = "."):
    csv_files = (sorted(glob.glob(os.path.join(csv_dir, "*.csv"))) +
                 sorted(glob.glob(os.path.join(csv_dir, "*.xlsx"))) +
                 sorted(glob.glob(os.path.join(csv_dir, "*.xls"))))
    
    if not csv_files:
        print(f"[ERROR] No CSV/XLSX files found in '{os.path.abspath(csv_dir)}'.")
        sys.exit(1)

    print(f"\n[Data] Found {len(csv_files)} file(s) in: {os.path.abspath(csv_dir)}")

    datasets = []
    col_map_global = None

    for fpath in csv_files:
        stem = os.path.splitext(os.path.basename(fpath))[0]
        try:
            ext = os.path.splitext(fpath)[1].lower()
            df = pd.read_excel(fpath) if ext in (".xlsx", ".xls") else pd.read_csv(fpath)
        except Exception as e:
            print(f"  ✗ Could not read '{fpath}': {e}")
            continue

        cm = detect_columns(df)

        if cm["target"] is None or cm["current"] is None:
            print(f"  ✗ Skipping '{stem}': Missing Target Temperature or Current columns")
            continue
            
        if cm["time_col"] is None:
            df["_time_synth"] = np.arange(len(df), dtype=np.float32)
            cm["time_col"] = "_time_synth"

        if cm["t_amb"] is None:
            df["_t_amb_synth"] = df[cm["target"]].iloc[0]
            cm["t_amb"] = "_t_amb_synth"

        if col_map_global is None:
            col_map_global = cm
        
        keep = {"target": cm["target"], "current": cm["current"], 
                "time": cm["time_col"], "t_amb": cm["t_amb"]}
        optional = {"voltage": cm["voltage"], "soc": cm["soc"], "t_in": cm["t_in"]}
        
        for role, col in optional.items():
            if col is not None: keep[role] = col

        rename = {v: k for k, v in keep.items()}
        df2 = df[list(keep.values())].rename(columns=rename).copy()

        if "soc" in df2.columns:
            df2["soc"] = df2["soc"].where(df2["soc"] >= 0, 1 + df2["soc"])
            df2["soc"] = df2["soc"].clip(0, 1)

        df2.dropna(inplace=True)
        if len(df2) < 10: continue

        df2.sort_values("time", inplace=True)
        df2.reset_index(drop=True, inplace=True)
        df2["_exp"] = stem
        datasets.append((stem, df2))

    if not datasets:
        print("[ERROR] No usable Data files. Exiting.")
        sys.exit(1)

    return datasets

def build_feature_matrix(datasets):
    all_dfs = [df for _, df in datasets]
    full_df = pd.concat(all_dfs, ignore_index=True)
    feature_cols = ["current", "t_amb"]

    for col in ["voltage", "soc", "t_in"]:
        if col in full_df.columns and full_df[col].notna().all():
            feature_cols.append(col)

    print(f"\n[Data] Feature columns: {feature_cols}")
    print(f"[Data] Target column  : 'target'")
    print(f"[Data] Total samples  : {len(full_df):,}")
    return full_df, feature_cols

# ─────────────────────────────────────────────────────────────────────────────
# CHRONOLOGICAL SPLIT & SCALING
# ─────────────────────────────────────────────────────────────────────────────
def chronological_split(full_df, feature_cols, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    splits = defaultdict(list)
    for exp, grp in full_df.groupby("_exp", sort=False):
        grp = grp.sort_values("time").reset_index(drop=True)
        n = len(grp)
        i_val  = int(n * train_frac)
        i_test = int(n * (train_frac + val_frac))

        X = grp[feature_cols].values.astype(np.float32)
        y = grp["target"].values.astype(np.float32)
        t = grp["time"].values.astype(np.float32)

        splits["X_tr"].append(X[:i_val]);         splits["y_tr"].append(y[:i_val])
        splits["t_tr"].append(t[:i_val])
        splits["X_val"].append(X[i_val:i_test]);  splits["y_val"].append(y[i_val:i_test])
        splits["t_val"].append(t[i_val:i_test])
        splits["X_te"].append(X[i_test:]);        splits["y_te"].append(y[i_test:])
        splits["t_te"].append(t[i_test:])

    cat = lambda key: np.concatenate(splits[key], axis=0)
    return (cat("X_tr"), cat("y_tr"), cat("t_tr"),
            cat("X_val"), cat("y_val"), cat("t_val"),
            cat("X_te"), cat("y_te"), cat("t_te"))

def fit_scalers(X_tr):
    x_scaler = RobustScaler()
    return x_scaler, x_scaler.fit_transform(X_tr)

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
class BatteryDataset(Dataset):
    def __init__(self, X_scaled, y, t, augment=False, noise_std=0.005):
        self.X = torch.tensor(X_scaled, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.t = torch.tensor(t, dtype=torch.float32)
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self): return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return x, self.y[idx], self.t[idx]

def make_loader(X_s, y, t, batch_size, shuffle=False, augment=False):
    ds = BatteryDataset(X_s, y, t, augment=augment)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=shuffle, pin_memory=True, num_workers=0)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE (PURE ANN)
# ─────────────────────────────────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.Dropout(dropout),
        )
    def forward(self, x): return x + self.block(x)

class BatteryANN(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, n_layers=4, dropout=0.15):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU())
        self.trunk = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(hidden_dim)
        
        # Single head for Temperature prediction
        self.head_T = nn.Sequential(
            nn.Linear(hidden_dim, 32), nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        feat = self.input_proj(x)
        feat = self.trunk(feat)
        feat = self.norm_out(feat)
        return self.head_T(feat).squeeze(-1)

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, device):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    optimizer = optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    criterion = nn.MSELoss()

    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS: return epoch / max(WARMUP_EPOCHS, 1)
        progress = (epoch - WARMUP_EPOCHS) / max(MAX_EPOCHS - WARMUP_EPOCHS, 1)
        return LR_MIN/LR_INIT + 0.5 * (1 - LR_MIN/LR_INIT) * (1 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = defaultdict(list)
    best_val_mse, best_epoch, patience_ctr = float("inf"), 0, 0

    print(f"\n{'='*55}")
    print(f"  Training ANN — {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"{'='*55}")
    print(f"  {'Epoch':>6}  {'LR':>8}  {'Train MSE':>10}  {'Val MSE':>10}")
    print(f"  {'-'*53}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss_sum, n_batches = 0.0, 0

        for X_s, y, _ in train_loader:
            X_s, y = X_s.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            
            T_pred = model(X_s)
            loss = criterion(T_pred, y)
            
            if torch.isnan(loss): continue
            
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            
            train_loss_sum += loss.item()
            n_batches += 1

        scheduler.step()
        train_mse = train_loss_sum / max(n_batches, 1)

        # Validation
        model.eval()
        val_mse_sum, val_n = 0.0, 0
        with torch.no_grad():
            for X_s, y, _ in val_loader:
                X_s, y = X_s.to(device), y.to(device)
                val_mse_sum += criterion(model(X_s), y).item()
                val_n += 1
        val_mse = val_mse_sum / max(val_n, 1)

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["lr"].append(scheduler.get_last_lr()[0])

        if val_mse < best_val_mse - 1e-4:
            best_val_mse, best_epoch, patience_ctr = val_mse, epoch, 0
            torch.save({"model_state": model.state_dict()}, CKPT_PATH)
        else:
            patience_ctr += 1

        if epoch % 50 == 0 or epoch == 1:
            print(f"  {epoch:>6}  {scheduler.get_last_lr()[0]:>8.2e}  "
                  f"{train_mse:>10.4f}  {val_mse:>10.4f}"
                  + (" ← best" if patience_ctr == 0 else ""))

        if patience_ctr >= EARLY_STOP_PAT:
            print(f"\n  [Early Stop] No improvement for {EARLY_STOP_PAT} epochs.")
            break

    print(f"\n  Best Val MSE: {best_val_mse:.4f} °C² at epoch {best_epoch}")
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device)["model_state"])
    return dict(history), best_epoch

# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION & PLOTTING
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(model, test_loader, device):
    model.eval()
    preds, trues, times = [], [], []

    with torch.no_grad():
        for X_s, y, t in test_loader:
            preds.append(model(X_s.to(device)).cpu().numpy())
            trues.append(y.numpy())
            times.append(t.numpy())

    T_p, T_t, t_np = np.concatenate(preds), np.concatenate(trues), np.concatenate(times)
    errors = T_p - T_t
    
    metrics = {
        "mse": np.mean(errors**2),
        "rmse": math.sqrt(np.mean(errors**2)),
        "mae": np.abs(errors).mean(),
        "max_err": np.abs(errors).max(),
        "r2": 1 - np.sum(errors**2) / np.sum((T_t - T_t.mean())**2)
    }

    print(f"\n{'='*55}")
    print(f"  FINAL TEST EVALUATION — ANN Battery Temperature")
    print(f"{'='*55}")
    print(f"  Samples evaluated  : {len(T_t):,}")
    print(f"  MSE                : {metrics['mse']:.4f}  °C²")
    print(f"  RMSE               : {metrics['rmse']:.4f}  °C")
    print(f"  MAE                : {metrics['mae']:.4f}  °C")
    print(f"  Max Absolute Error : {metrics['max_err']:.4f}  °C")
    print(f"  R²                 : {metrics['r2']:.4f}")
    print(f"{'='*55}")

    return T_p, T_t, t_np, metrics

def _save(fig, name):
    p = os.path.join(OUTPUT_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_all(T_p, T_t, t_np, history, best_epoch):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    order = np.argsort(t_np)
    t_s, T_p, T_t = t_np[order], T_p[order], T_t[order]
    err = T_p - T_t

    # 1. Timeline
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t_s, T_t, lw=1.2, color="#2563EB", label="Measured")
    axes[0].plot(t_s, T_p, lw=1.2, color="#DC2626", ls="--", label="ANN Prediction")
    axes[0].set_ylabel("Temperature (°C)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    
    axes[1].plot(t_s, np.abs(err), lw=1.0, color="#D97706")
    axes[1].axhline(math.sqrt(np.mean(err**2)), color="navy", ls=":", label="RMSE")
    axes[1].set_ylabel("|Error| (°C)"); axes[1].set_xlabel("Time (s)")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout(); _save(fig, "01_predictions.png")

    # 2. Scatter
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(T_t, T_p, s=2, alpha=0.3, color="#2563EB")
    lo, hi = min(T_t.min(), T_p.min()), max(T_t.max(), T_p.max())
    ax.plot([lo, hi], [lo, hi], "r--", label="Perfect")
    ax.set_xlabel("Actual (°C)"); ax.set_ylabel("Predicted (°C)"); ax.legend()
    _save(fig, "02_scatter.png")

    # 3. Loss Curves
    fig, ax = plt.subplots(figsize=(10, 4))
    epochs = range(1, len(history["train_mse"]) + 1)
    ax.plot(epochs, history["train_mse"], label="Train MSE", color="#2563EB")
    ax.plot(epochs, history["val_mse"], label="Val MSE", color="#059669")
    ax.axvline(best_epoch, color="gold", ls="--", label="Best Epoch")
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE"); ax.legend()
    _save(fig, "03_training.png")

# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  ANN Battery Temperature Predictor | Device: {device}")
    
    datasets = load_csvs()
    full_df, feature_cols = build_feature_matrix(datasets)

    X_tr, y_tr, t_tr, X_val, y_val, t_val, X_te, y_te, t_te = chronological_split(full_df, feature_cols)
    x_scaler, X_tr_s = fit_scalers(X_tr)
    X_val_s, X_te_s = x_scaler.transform(X_val), x_scaler.transform(X_te)

    # Use shuffle=True for Train loader since temporal order doesn't matter for pure ANN
    train_loader = make_loader(X_tr_s, y_tr, t_tr, BATCH_SIZE, shuffle=True, augment=True)
    val_loader   = make_loader(X_val_s, y_val, t_val, BATCH_SIZE)
    test_loader  = make_loader(X_te_s, y_te, t_te, BATCH_SIZE)

    model = BatteryANN(len(feature_cols), HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)
    
    history, best_epoch = train_model(model, train_loader, val_loader, device)
    T_p, T_t, t_np, metrics = evaluate_model(model, test_loader, device)
    plot_all(T_p, T_t, t_np, history, best_epoch)

if __name__ == "__main__":
    main()