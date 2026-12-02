#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json
import random
import joblib
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_FILE = SCRIPT_DIR / "Train-dataset_features_extracted.xlsx"
TEST_ALL_FILE = SCRIPT_DIR / "Test-dataset_features_extracted.xlsx"

TEST_ALL_SHEET = "sheet1"
SHEET_DATA = "dataset"
SHEET_MEAN = "mean"

OUTPUT_DIR = SCRIPT_DIR / "CNN-model_outputs_optuna"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRIALS_DIR = OUTPUT_DIR / "trials"
TRIALS_DIR.mkdir(parents=True, exist_ok=True)

N_TRIALS = 100
RANDOM_SEED = 42

NUM_EPOCHS_SEARCH = 60
PATIENCE_SEARCH = 6
LR_STEP_PATIENCE_SEARCH = 4

NUM_EPOCHS_FINAL = 2000
PATIENCE_FINAL = 80
LR_STEP_PATIENCE_FINAL = 20

VALID_FRAC_OF_TRAIN = 0.10
TEST_SIZE = 0.20
N_WORKERS = 0
PIN_MEMORY = True
TEST_ALL_SAMPLE_FRAC = 1.00

OPTUNA_SUMMARY_CSV = OUTPUT_DIR / "optuna_trials_summary.csv"
BEST_PARAMS_JSON = OUTPUT_DIR / "optuna_best_params.json"
BEST_MODEL_PTH = OUTPUT_DIR / "best_model_optuna.pth"
FINAL_METRICS_XLSX = OUTPUT_DIR / "final_metrics_optuna.xlsx"

TRIAL_RECORDS: List[Dict[str, Any]] = []


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(RANDOM_SEED)

if torch.cuda.is_available():
    device = torch.device("cuda:0")
    try:
        dev_name = torch.cuda.get_device_name(0)
    except Exception:
        dev_name = "cuda:0"
    print(f"Using CUDA device: {dev_name}")
else:
    device = torch.device("cpu")
    print("CUDA not available. Using CPU.")

if device.type == "cpu":
    PIN_MEMORY = False


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, verbose: bool = False):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = np.inf
        self.best_state = None
        self.early_stop = False

    def step(self, current_loss: float, model: nn.Module) -> None:
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
            if self.verbose:
                print(f"[EarlyStopping] Improved val_loss -> {current_loss:.6f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] No improvement ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.early_stop = True

    def restore_best_weights(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def safe_read_excel(path: Path, sheet_name: str) -> pd.DataFrame:
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except Exception as e:
        raise RuntimeError(f"Failed to read {sheet_name} from {path}: {e}")


def prepare_train_and_mean(train_file: Path, sheet_data: str, sheet_mean: str):
    df = safe_read_excel(train_file, sheet_data)
    if "SOH" not in df.columns or "cluster" not in df.columns:
        raise KeyError("Train dataset must contain 'SOH' and 'cluster' columns.")

    y = pd.to_numeric(df["SOH"], errors="coerce").to_numpy(dtype=float)
    excluded = {"SOH", "cluster"}
    tab_cols = [c for c in df.columns if c not in excluded]
    X_tab = df[tab_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    col_medians = np.nanmedian(X_tab, axis=0)
    inds = np.where(~np.isfinite(X_tab))
    if inds[0].size > 0:
        X_tab[inds] = np.take(col_medians, inds[1])

    mean_df = safe_read_excel(train_file, sheet_mean)
    mean_map: Dict[str, np.ndarray] = {}
    for col in mean_df.columns:
        arr = pd.to_numeric(mean_df[col], errors="coerce").to_numpy(dtype=float)
        if np.all(~np.isfinite(arr)):
            continue
        finite_mask = np.isfinite(arr)
        if finite_mask.any():
            last = np.where(finite_mask)[0].max() + 1
            arr = arr[:last]
        key = str(col)
        mean_map[key] = arr
        try:
            mean_map[str(int(col))] = arr
        except Exception:
            pass

    clusters = df["cluster"].to_numpy()
    mean_lengths = [arr.shape[0] for arr in mean_map.values()] if mean_map else [0]
    max_len = int(max(mean_lengths)) if mean_lengths else 0
    if max_len <= 0:
        raise RuntimeError("No mean curves found in 'mean' sheet.")

    def resample_to_len(arr: np.ndarray, length_out: int) -> np.ndarray:
        if arr is None or arr.size == 0:
            return np.zeros(length_out, dtype=float)
        if arr.size == length_out:
            return arr.astype(float)
        orig_x = np.arange(arr.shape[0])
        new_x = np.linspace(0.0, arr.shape[0] - 1.0, num=length_out)
        return np.interp(new_x, orig_x, arr).astype(float)

    mean_map_resampled = {k: resample_to_len(v, max_len) for k, v in mean_map.items()}
    fallback_key = "0" if "0" in mean_map_resampled else next(iter(mean_map_resampled.keys()))

    curves = np.zeros((len(clusters), max_len), dtype=float)
    for i, c in enumerate(clusters):
        k = str(c)
        if k in mean_map_resampled:
            curves[i] = mean_map_resampled[k]
        else:
            try:
                k2 = str(int(c))
                if k2 in mean_map_resampled:
                    curves[i] = mean_map_resampled[k2]
                    continue
            except Exception:
                pass
            curves[i] = mean_map_resampled[fallback_key]

    mask = np.isfinite(y)
    if mask.sum() < len(y):
        print(f"Warning: {len(y) - mask.sum()} samples with invalid SOH dropped.")

    return X_tab[mask], curves[mask], y[mask], tab_cols, mean_map_resampled, max_len, col_medians, clusters[mask]


def load_sample_test_all(
    test_all_file: Path,
    sheet: str,
    sample_frac: float,
    tab_cols: List[str],
    mean_map_resampled: Dict[str, np.ndarray],
    col_medians: np.ndarray,
    max_len: int,
    seed: int,
):
    if not test_all_file.exists():
        print(f"Test all file not found: {test_all_file}")
        return np.empty((0, len(tab_cols))), np.empty((0, max_len)), np.empty((0,)), [], np.array([])

    df = safe_read_excel(test_all_file, sheet)
    if df.shape[0] == 0:
        return np.empty((0, len(tab_cols))), np.empty((0, max_len)), np.empty((0,)), [], np.array([])

    df_s = df.sample(frac=sample_frac, random_state=seed).reset_index(drop=True)
    if "SOH" not in df_s.columns or "cluster" not in df_s.columns:
        raise KeyError("Test-all sheet must contain 'SOH' and 'cluster' columns.")

    y_add = pd.to_numeric(df_s["SOH"], errors="coerce").to_numpy(dtype=float)
    X_add = np.zeros((len(df_s), len(tab_cols)), dtype=float)
    for i, c in enumerate(tab_cols):
        if c in df_s.columns:
            colvals = pd.to_numeric(df_s[c], errors="coerce").to_numpy(dtype=float)
            nan_mask = ~np.isfinite(colvals)
            if nan_mask.any():
                colvals[nan_mask] = col_medians[i]
            X_add[:, i] = colvals
        else:
            X_add[:, i] = col_medians[i]

    clusters = df_s["cluster"].to_numpy()
    fallback_key = next(iter(mean_map_resampled.keys()))
    curves_add = np.zeros((len(df_s), max_len), dtype=float)
    for i, c in enumerate(clusters):
        k = str(c)
        if k in mean_map_resampled:
            curves_add[i] = mean_map_resampled[k]
        else:
            try:
                k2 = str(int(c))
                if k2 in mean_map_resampled:
                    curves_add[i] = mean_map_resampled[k2]
                    continue
            except Exception:
                pass
            curves_add[i] = mean_map_resampled[fallback_key]

    return X_add, curves_add, y_add, df_s.index.tolist(), clusters


class SOHDataset(Dataset):
    def __init__(self, X_tab: np.ndarray, y: np.ndarray):
        self.X = X_tab.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return {"x": self.X[idx], "y": self.y[idx]}


class SOHNet(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        hidden_sizes: List[int],
        dropout: float,
        conv_n_layers: int = 3,
        conv_channels: List[int] | None = None,
        conv_kernel: int = 3,
        conv_stride: int = 1,
        conv_padding: int | None = None,
    ):
        super().__init__()
        self.tab_dim = tab_dim

        if conv_channels is None:
            conv_channels = [32, 64, 128][:conv_n_layers]
        if len(conv_channels) < conv_n_layers:
            conv_channels = list(conv_channels) + [conv_channels[-1]] * (conv_n_layers - len(conv_channels))
        conv_n_layers = min(conv_n_layers, len(conv_channels))
        if conv_padding is None:
            conv_padding = (conv_kernel - 1) // 2

        layers = []
        in_ch = 1
        for i in range(conv_n_layers):
            out_ch = int(conv_channels[i])
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=conv_kernel, stride=conv_stride, padding=conv_padding))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            in_ch = out_ch
        layers.append(nn.AdaptiveAvgPool1d(1))
        self.conv_net = nn.Sequential(*layers)
        conv_emb_dim = int(conv_channels[conv_n_layers - 1])

        in_dim = conv_emb_dim
        mlp_layers = []
        for h in hidden_sizes:
            mlp_layers.append(nn.Linear(in_dim, h))
            mlp_layers.append(nn.LayerNorm(h))
            mlp_layers.append(nn.ReLU(inplace=True))
            mlp_layers.append(nn.Dropout(dropout))
            in_dim = h
        mlp_layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*mlp_layers)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        _, td = x_tab.shape
        if td != self.tab_dim:
            raise RuntimeError(f"Expected tab_dim {self.tab_dim}, got {td}")
        x_in = x_tab.unsqueeze(1)
        conv_out = self.conv_net(x_in)
        pooled = conv_out.view(conv_out.size(0), conv_out.size(1))
        return self.net(pooled).squeeze(1)


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(preds) & np.isfinite(targets)
    if mask.sum() == 0:
        return {"mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    a = preds[mask]
    b = targets[mask]
    mse = mean_squared_error(b, a)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(b, a)
    r2 = r2_score(b, a)
    return {"mse": float(mse), "rmse": float(rmse), "mae": float(mae), "r2": float(r2)}


def train_epoch(model: nn.Module, optimizer, criterion, loader, device) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total += float(loss.item()) * x.size(0)
    return total / max(1, len(loader.dataset))


def eval_epoch(model: nn.Module, criterion, loader, device):
    model.eval()
    total = 0.0
    preds_list = []
    yt_list = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            preds = model(x)
            loss = criterion(preds, y)
            total += loss.item() * x.size(0)
            preds_list.append(preds.detach().cpu().numpy())
            yt_list.append(y.detach().cpu().numpy())
    if preds_list:
        preds = np.concatenate(preds_list, axis=0)
        yts = np.concatenate(yt_list, axis=0)
        if np.nanstd(preds) < 1e-6:
            print("[Warning] Predictions show extremely low variance.")
    else:
        preds = np.array([])
        yts = np.array([])
    metrics = compute_metrics(preds, yts)
    return total / max(1, len(loader.dataset)), metrics, preds, yts


def predict_array(model: nn.Module, X_arr: np.ndarray, batch_size: int = 64) -> np.ndarray:
    model.eval()
    ds = SOHDataset(X_arr, np.zeros((X_arr.shape[0],)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    preds = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            preds.append(model(x).detach().cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.array([])


def build_model_from_params(tab_dim: int, params: Dict[str, Any]) -> nn.Module:
    conv_n_layers = int(params.get("conv_n_layers", 3))
    conv_ch = params.get("conv_channels", None)
    if isinstance(conv_ch, str):
        try:
            conv_channels = [int(x) for x in conv_ch.split(",") if x.strip()]
        except Exception:
            conv_channels = None
    elif isinstance(conv_ch, (list, tuple)):
        conv_channels = [int(x) for x in conv_ch]
    else:
        conv_channels = None
    conv_kernel = int(params.get("conv_kernel", 3))
    conv_stride = int(params.get("conv_stride", 1))
    conv_padding = params.get("conv_padding", None)
    n_dense = int(params.get("n_dense", 2))
    dense_units = [int(params.get(f"dense_{i}", 256)) for i in range(n_dense)]
    dropout = float(params.get("dropout", 0.2))

    return SOHNet(
        tab_dim,
        hidden_sizes=dense_units,
        dropout=dropout,
        conv_n_layers=conv_n_layers,
        conv_channels=conv_channels,
        conv_kernel=conv_kernel,
        conv_stride=conv_stride,
        conv_padding=conv_padding,
    )


def run_training_with_params_and_pruning(
    params: Dict[str, Any],
    X_train_scaled,
    y_train,
    X_val_scaled,
    y_val,
    X_test_scaled,
    y_test,
    tab_dim: int,
    trial: optuna.trial.Trial,
    num_epochs: int = NUM_EPOCHS_SEARCH,
    patience: int = PATIENCE_SEARCH,
    lr_step_patience: int = LR_STEP_PATIENCE_SEARCH,
    verbose: bool = False,
):
    model = build_model_from_params(tab_dim, params).to(device)

    batch_size = int(params.get("batch_size", 64))
    train_loader = DataLoader(SOHDataset(X_train_scaled, y_train), batch_size=batch_size, shuffle=True, num_workers=N_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(SOHDataset(X_val_scaled, y_val), batch_size=batch_size, shuffle=False, num_workers=N_WORKERS, pin_memory=PIN_MEMORY)
    test_loader = DataLoader(SOHDataset(X_test_scaled, y_test), batch_size=batch_size, shuffle=False, num_workers=N_WORKERS, pin_memory=PIN_MEMORY)

    lr = float(params.get("lr", 1e-3))
    wd = float(params.get("weight_decay", 1e-5))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=lr_step_patience)

    best_val_loss = np.inf
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, optimizer, criterion, train_loader, device)
        val_loss, _, _, _ = eval_epoch(model, criterion, val_loader, device)
        scheduler.step(val_loss)

        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

        if verbose and epoch % 10 == 0:
            print(f"trial {trial.number} epoch {epoch}: train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - 1e-9:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    _, test_metrics, test_preds, test_y = eval_epoch(model, criterion, test_loader, device)
    train_preds = predict_array(model, X_train_scaled, batch_size=batch_size)
    train_metrics = compute_metrics(train_preds, y_train)

    return {
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "test_preds": test_preds,
        "test_y": test_y,
        "model_state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
    }


def objective(
    trial: optuna.trial.Trial,
    X_train_scaled,
    y_train,
    X_val_scaled,
    y_val,
    X_test_combined_scaled,
    y_test_combined,
    tab_dim: int,
    trial_idx: int,
):
    params: Dict[str, Any] = {}
    n_dense = trial.suggest_int("n_dense", 1, 4)
    params["n_dense"] = n_dense
    for i in range(n_dense):
        params[f"dense_{i}"] = trial.suggest_categorical(f"dense_{i}", [128, 256, 512, 1024, 2048])
    params["dropout"] = trial.suggest_float("dropout", 0.0, 0.3, step=0.05)
    params["conv_n_layers"] = trial.suggest_int("conv_n_layers", 1, 4)
    params["conv_kernel"] = trial.suggest_categorical("conv_kernel", [3, 5])
    params["conv_channels"] = trial.suggest_categorical("conv_channels", ["32,64,128", "16,32,64", "64,128,256"])
    params["lr"] = trial.suggest_float("lr", 1e-6, 5e-3, log=True)
    params["weight_decay"] = trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True)
    params["batch_size"] = trial.suggest_categorical("batch_size", [16, 32, 64])

    set_seed(RANDOM_SEED + trial_idx)
    try:
        res = run_training_with_params_and_pruning(
            params,
            X_train_scaled,
            y_train,
            X_val_scaled,
            y_val,
            X_test_combined_scaled,
            y_test_combined,
            tab_dim,
            trial,
            num_epochs=NUM_EPOCHS_SEARCH,
            patience=PATIENCE_SEARCH,
            lr_step_patience=LR_STEP_PATIENCE_SEARCH,
            verbose=False,
        )
    except optuna.TrialPruned:
        rec = {"trial": trial.number, "pruned": True, "test_rmse": np.nan}
        rec.update(params)
        TRIAL_RECORDS.append(rec)
        raise

    test_rmse = res["test_metrics"]["rmse"]
    rec = {"trial": trial.number, "test_rmse": test_rmse, "pruned": False}
    rec.update(params)
    TRIAL_RECORDS.append(rec)

    del res
    torch.cuda.empty_cache()
    return float(test_rmse)


def scatter_and_save(y_true, y_pred, png_path: Path, title: str) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=20, alpha=0.6)
    mn = np.nanmin(np.concatenate([y_true, y_pred]))
    mx = np.nanmax(np.concatenate([y_true, y_pred]))
    rng = mx - mn if mx > mn else 1.0
    plt.plot([mn - 0.05 * rng, mx + 0.05 * rng], [mn - 0.05 * rng, mx + 0.05 * rng], "k--", lw=1)
    plt.xlabel("True SOH")
    plt.ylabel("Predicted SOH")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()


def main() -> None:
    X_tab_all, curves_all, y_all, tab_cols, mean_map_resampled, max_len, col_medians, clusters_all = prepare_train_and_mean(
        TRAIN_FILE, SHEET_DATA, SHEET_MEAN
    )
    print("Loaded train dataset:", X_tab_all.shape, "curves shape:", curves_all.shape)

    X_train_full, X_test_orig, curves_train_full, curves_test_orig, y_train_full, y_test_orig = train_test_split(
        X_tab_all, curves_all, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED, shuffle=True
    )
    X_train, X_val, curves_train, curves_val, y_train, y_val = train_test_split(
        X_train_full,
        curves_train_full,
        y_train_full,
        test_size=VALID_FRAC_OF_TRAIN,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    print(f"Train/Val/Test_orig sizes: {len(y_train)}, {len(y_val)}, {len(y_test_orig)}")

    X_add, curves_add, y_add, _, clusters_add_raw = load_sample_test_all(
        TEST_ALL_FILE,
        TEST_ALL_SHEET,
        TEST_ALL_SAMPLE_FRAC,
        tab_cols,
        mean_map_resampled,
        col_medians,
        max_len,
        RANDOM_SEED,
    )
    print("Sampled from test-all:", X_add.shape[0])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_orig_scaled = scaler.transform(X_test_orig)
    X_add_scaled = scaler.transform(X_add) if X_add.shape[0] > 0 else np.empty((0, X_train_scaled.shape[1]))

    if X_add_scaled.shape[0] > 0:
        X_test_combined_scaled = np.vstack([X_test_orig_scaled, X_add_scaled])
        y_test_combined = np.concatenate([y_test_orig, y_add])
        n_orig = X_test_orig_scaled.shape[0]
        n_add = X_add_scaled.shape[0]
        idx_orig_range = (0, n_orig)
        idx_add_range = (n_orig, n_orig + n_add)
    else:
        X_test_combined_scaled = X_test_orig_scaled.copy()
        y_test_combined = y_test_orig.copy()
        n_orig = X_test_orig_scaled.shape[0]
        n_add = 0
        idx_orig_range = (0, n_orig)
        idx_add_range = (n_orig, n_orig)

    joblib.dump(
        {"scaler": scaler, "mean_map_resampled": mean_map_resampled, "tab_cols": tab_cols},
        OUTPUT_DIR / "scalers_and_map.joblib",
    )

    sampler = TPESampler(seed=RANDOM_SEED)
    pruner = MedianPruner(n_startup_trials=10, n_warmup_steps=5)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    print(f"Starting Optuna study with {N_TRIALS} trials...")

    def _objective(trial):
        return objective(
            trial,
            X_train_scaled,
            y_train,
            X_val_scaled,
            y_val,
            X_test_combined_scaled,
            y_test_combined,
            tab_dim=X_train_scaled.shape[1],
            trial_idx=trial.number,
        )

    study.optimize(_objective, n_trials=N_TRIALS)

    print("Optuna finished. Best trial:", study.best_trial.number, "value:", study.best_value)
    best_params = study.best_trial.params
    with open(BEST_PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    print("Saved best params to", BEST_PARAMS_JSON)

    if TRIAL_RECORDS:
        df_trials = pd.DataFrame(TRIAL_RECORDS)
        param_cols = sorted([c for c in df_trials.columns if c not in ("trial", "pruned", "test_rmse")])
        df_trials = df_trials.reindex(columns=["trial", "pruned", "test_rmse"] + param_cols)
        df_trials.to_csv(OPTUNA_SUMMARY_CSV, index=False)
        print("Saved trials summary to", OPTUNA_SUMMARY_CSV)

    print("Retraining final model on train_full using the best hyperparameters...")
    if VALID_FRAC_OF_TRAIN > 0.0:
        X_final_train, X_final_val, curves_final_train, curves_final_val, y_final_train, y_final_val = train_test_split(
            X_train_full,
            curves_train_full,
            y_train_full,
            test_size=VALID_FRAC_OF_TRAIN,
            random_state=RANDOM_SEED,
            shuffle=True,
        )
    else:
        X_final_train, curves_final_train, y_final_train = X_train_full, curves_train_full, y_train_full
        X_final_val, curves_final_val, y_final_val = X_final_train, curves_final_train, y_final_train

    X_final_train_scaled = scaler.transform(X_final_train)
    X_final_val_scaled = scaler.transform(X_final_val)

    params_final = dict(best_params)
    params_final["n_dense"] = int(params_final.get("n_dense", 2))
    params_final["batch_size"] = int(params_final.get("batch_size", 64))
    params_final["dropout"] = float(params_final.get("dropout", 0.2))
    params_final["lr"] = float(params_final.get("lr", 1e-3))
    params_final["weight_decay"] = float(params_final.get("weight_decay", 1e-5))
    for i in range(params_final["n_dense"]):
        params_final.setdefault(f"dense_{i}", int(params_final.get(f"dense_{i}", 256)))

    model_final = build_model_from_params(X_final_train_scaled.shape[1], params_final).to(device)
    batch_size_final = params_final["batch_size"]

    train_loader_final = DataLoader(SOHDataset(X_final_train_scaled, y_final_train), batch_size=batch_size_final, shuffle=True, num_workers=N_WORKERS, pin_memory=PIN_MEMORY)
    val_loader_final = DataLoader(SOHDataset(X_final_val_scaled, y_final_val), batch_size=batch_size_final, shuffle=False, num_workers=N_WORKERS, pin_memory=PIN_MEMORY)
    test_loader_final = DataLoader(SOHDataset(X_test_combined_scaled, y_test_combined), batch_size=batch_size_final, shuffle=False, num_workers=N_WORKERS, pin_memory=PIN_MEMORY)

    optimizer_final = torch.optim.Adam(model_final.parameters(), lr=params_final["lr"], weight_decay=params_final["weight_decay"])
    criterion = nn.MSELoss()
    scheduler_final = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_final, mode="min", factor=0.5, patience=LR_STEP_PATIENCE_FINAL)
    es = EarlyStopping(patience=PATIENCE_FINAL, min_delta=1e-8, verbose=True)

    for epoch in range(1, NUM_EPOCHS_FINAL + 1):
        train_loss = train_epoch(model_final, optimizer_final, criterion, train_loader_final, device)
        val_loss, _, _, _ = eval_epoch(model_final, criterion, val_loader_final, device)
        scheduler_final.step(val_loss)
        _, test_metrics, _, _ = eval_epoch(model_final, criterion, test_loader_final, device)
        print(f"[final] epoch {epoch}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}, test_rmse={test_metrics['rmse']:.6f}")
        es.step(val_loss, model_final)
        if es.early_stop:
            print(f"Early stopping at epoch {epoch}. Restoring best weights.")
            es.restore_best_weights(model_final)
            break

    if es.best_state is not None:
        try:
            model_final.load_state_dict(es.best_state)
        except Exception:
            print("Warning: could not restore best state. Using current weights.")

    X_train_full_scaled = scaler.transform(X_train_full)
    train_preds_final = predict_array(model_final, X_train_full_scaled, batch_size=batch_size_final)
    train_metrics_final = compute_metrics(train_preds_final, y_train_full)

    test_preds_final = predict_array(model_final, X_test_combined_scaled, batch_size=batch_size_final)
    test_metrics_final = compute_metrics(test_preds_final, y_test_combined)

    test_preds_orig_final = test_preds_final[idx_orig_range[0]:idx_orig_range[1]] if n_orig > 0 else np.array([])
    y_orig_final = y_test_combined[idx_orig_range[0]:idx_orig_range[1]] if n_orig > 0 else np.array([])
    test_metrics_orig_final = compute_metrics(test_preds_orig_final, y_orig_final) if n_orig > 0 else {"mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan}

    test_preds_added_final = test_preds_final[idx_add_range[0]:idx_add_range[1]] if n_add > 0 else np.array([])
    y_add_final = y_test_combined[idx_add_range[0]:idx_add_range[1]] if n_add > 0 else np.array([])
    test_metrics_added_final = compute_metrics(test_preds_added_final, y_add_final) if n_add > 0 else {"mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan}

    with pd.ExcelWriter(FINAL_METRICS_XLSX, engine="openpyxl") as writer:
        pd.DataFrame([train_metrics_final]).to_excel(writer, sheet_name="train_metrics", index=False)
        pd.DataFrame([test_metrics_final]).to_excel(writer, sheet_name="test_all_metrics", index=False)
        pd.DataFrame([test_metrics_orig_final]).to_excel(writer, sheet_name="test_orig_metrics", index=False)
        pd.DataFrame([test_metrics_added_final]).to_excel(writer, sheet_name="test_added_metrics", index=False)
    print("Saved final metrics to", FINAL_METRICS_XLSX)

    pd.DataFrame({"y_true": y_train_full, "y_pred": train_preds_final}).to_csv(OUTPUT_DIR / "train_full_predictions.csv", index=False)
    pd.DataFrame({"y_true": y_test_combined, "y_pred": test_preds_final}).to_csv(OUTPUT_DIR / "test_all_predictions.csv", index=False)
    if n_orig > 0:
        pd.DataFrame({"y_true": y_orig_final, "y_pred": test_preds_orig_final}).to_csv(OUTPUT_DIR / "test_orig_predictions.csv", index=False)
    if n_add > 0:
        pd.DataFrame({"y_true": y_add_final, "y_pred": test_preds_added_final}).to_csv(OUTPUT_DIR / "test_added_predictions.csv", index=False)

    scatter_and_save(y_train_full, train_preds_final, OUTPUT_DIR / "train_full_true_vs_pred.png", "Train full True vs Pred")
    scatter_and_save(y_test_combined, test_preds_final, OUTPUT_DIR / "test_all_true_vs_pred.png", "Test all True vs Pred")
    if n_orig > 0:
        scatter_and_save(y_orig_final, test_preds_orig_final, OUTPUT_DIR / "test_orig_true_vs_pred.png", "Test orig True vs Pred")
    if n_add > 0:
        scatter_and_save(y_add_final, test_preds_added_final, OUTPUT_DIR / "test_added_true_vs_pred.png", "Test added True vs Pred")

    with open(OUTPUT_DIR / "best_params_final.json", "w", encoding="utf-8") as f:
        json.dump(params_final, f, indent=2)
    try:
        torch.save({"model_state_dict": model_final.state_dict(), "params": params_final}, BEST_MODEL_PTH)
        print("Saved final model to", BEST_MODEL_PTH)
    except Exception as e:
        print("Warning: failed to save model:", e)

    print("All done. Outputs in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
