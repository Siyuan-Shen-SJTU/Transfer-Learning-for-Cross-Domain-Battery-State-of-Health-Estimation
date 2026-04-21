#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import os
import json
import random
import joblib
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ---------------- User settings ----------------
SCRIPT_DIR = Path(__file__).resolve().parent

TRAIN_EXCEL = SCRIPT_DIR / "Train-dataset_features_extracted.xlsx"
TEST_EXCEL = SCRIPT_DIR / "Test-dataset_features_extracted.xlsx"
SCALERS_JOBLIB = SCRIPT_DIR / "scalers_and_map.joblib"

MODEL_A_PTH = SCRIPT_DIR / "Model-A.pth"
MODEL_A_JSON = SCRIPT_DIR / "Model-A.json"
MODEL_A_JOBLIB = SCRIPT_DIR / "Model-A.joblib"

MODEL_B_PTH = SCRIPT_DIR / "Model-B.pth"
MODEL_B_JSON = SCRIPT_DIR / "Model-B.json"
MODEL_B_JOBLIB = SCRIPT_DIR / "Model-B.joblib"

MODEL_C_PTH = SCRIPT_DIR / "Model-C.pth"
MODEL_C_JSON = SCRIPT_DIR / "Model-C.json"
MODEL_C_JOBLIB = SCRIPT_DIR / "Model-C.joblib"

OUTPUT_DIR = SCRIPT_DIR / "test_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCE_SHEET = "sheet2"
RANGES_1BASED = [(1, 531), (531, 1742), (1742, 3984)]
SAMPLE_PER_RANGE = 500
SAMPLED_OUTPUT_XLSX = OUTPUT_DIR / f"sampled_{SAMPLE_PER_RANGE * len(RANGES_1BASED)}_rows.xlsx"

BATCH_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RNG_SEED = 42

LOWER_THRESHOLD = 0.11
UPPER_THRESHOLD = 0.33
DEFAULT_CHOICE = "Model-C"

MODEL_A_FINETUNE_PER_SHEET = 5
MODEL_A_FINETUNE_MAX_EPOCHS = 60
MODEL_A_FINETUNE_LR = 5e-07
MODEL_A_FINETUNE_PATIENCE = 30
MODEL_A_SCHEDULER_PATIENCE = 15
MODEL_A_MIN_EPOCHS_BEFORE_STOP = 15

MODEL_B_FINETUNE_PER_SHEET = 5
MODEL_B_FINETUNE_MAX_EPOCHS = 60
MODEL_B_FINETUNE_LR = 5e-07
MODEL_B_FINETUNE_PATIENCE = 30
MODEL_B_SCHEDULER_PATIENCE = 15
MODEL_B_MIN_EPOCHS_BEFORE_STOP = 15

MODEL_C_FINETUNE_PER_SHEET = 5
MODEL_C_FINETUNE_MAX_EPOCHS = 60
MODEL_C_FINETUNE_LR = 2e-03
MODEL_C_FINETUNE_PATIENCE = 30
MODEL_C_SCHEDULER_PATIENCE = 15
MODEL_C_MIN_EPOCHS_BEFORE_STOP = 15

FINETUNE_STRATEGIES = ["all", "last", "first"]

print("Device:", DEVICE)


class DomainClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int]):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(0.2))
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class SOHNet_Token(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        cluster_emb_dim: int,
        num_clusters: int,
        hidden_sizes: List[int],
        dropout: float,
        trans_n_layers: int = 3,
        trans_n_heads: int = 4,
        trans_d_model: int = 128,
        trans_dim_feedforward: int = 512,
        trans_dropout: float = 0.1,
    ):
        super().__init__()
        self.tab_dim = tab_dim
        self.token_proj = nn.Linear(1, trans_d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, tab_dim, trans_d_model))
        num_clusters_safe = max(1, int(num_clusters)) if num_clusters is not None else 1
        self.cluster_emb = nn.Embedding(num_clusters_safe, cluster_emb_dim)
        if trans_d_model % trans_n_heads != 0:
            for candidate in [16, 8, 4, 2, 1]:
                if trans_d_model % candidate == 0:
                    trans_n_heads = candidate
                    break
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=trans_d_model,
            nhead=trans_n_heads,
            dim_feedforward=trans_dim_feedforward,
            dropout=trans_dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_n_layers)
        in_dim = trans_d_model
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        nn.init.xavier_uniform_(self.token_proj.weight)
        if self.token_proj.bias is not None:
            nn.init.zeros_(self.token_proj.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_tab, cluster_ids):
        b, td = x_tab.shape
        assert td == self.tab_dim, f"Expected tab_dim {self.tab_dim}, got {td}"
        x_tokens = x_tab.unsqueeze(-1)
        x_proj = self.token_proj(x_tokens)
        x_proj = x_proj + self.pos_emb[:, :td, :]
        trans_out = self.transformer(x_proj)
        tab_emb = trans_out.mean(dim=1)
        out = self.net(tab_emb)
        return out.squeeze(1)


class SOHNet_CNN(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        cluster_emb_dim: int,
        num_clusters: int,
        hidden_sizes: List[int],
        dropout: float,
        trans_n_layers: int = 3,
        trans_n_heads: int = 4,
        trans_d_model: int = 128,
        trans_dim_feedforward: int = 512,
        trans_dropout: float = 0.1,
    ):
        super().__init__()
        self.tab_dim = tab_dim
        self.trans_d_model = trans_d_model
        self.cnn = nn.Conv1d(in_channels=1, out_channels=trans_d_model, kernel_size=3, padding=1)
        self.pos_emb = nn.Parameter(torch.zeros(1, tab_dim, trans_d_model))
        self.cluster_emb = nn.Embedding(num_clusters, cluster_emb_dim)
        if trans_d_model % trans_n_heads != 0 or (trans_n_heads % 2 != 0):
            chosen = None
            for candidate in [16, 8, 4, 2]:
                if candidate <= trans_d_model and (trans_d_model % candidate == 0):
                    chosen = candidate
                    break
            trans_n_heads = chosen if chosen is not None else 2
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=trans_d_model,
            nhead=trans_n_heads,
            dim_feedforward=trans_dim_feedforward,
            dropout=trans_dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=trans_n_layers)
        in_dim = trans_d_model + cluster_emb_dim
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        nn.init.kaiming_uniform_(self.cnn.weight, nonlinearity="relu")
        if self.cnn.bias is not None:
            nn.init.zeros_(self.cnn.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_tab_emb(self, x_tab):
        b, td = x_tab.shape
        assert td == self.tab_dim, f"Expected tab_dim {self.tab_dim}, got {td}"
        x_in = x_tab.unsqueeze(1)
        x_conv = self.cnn(x_in)
        x_proj = x_conv.permute(0, 2, 1).contiguous()
        x_proj = x_proj + self.pos_emb[:, :td, :].to(x_proj.device)
        trans_out = self.transformer(x_proj)
        return trans_out.mean(dim=1)

    def forward(self, x_tab, cluster_ids):
        tab_emb = self.get_tab_emb(x_tab)
        cl_emb = self.cluster_emb(cluster_ids)
        x = torch.cat([tab_emb, cl_emb], dim=1)
        out = self.net(x)
        return out.squeeze(1)


class SOHNet(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()


def try_load_checkpoint(path: Path, device: torch.device):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device)
    except Exception as e:
        msg = str(e)
        if ("Unsupported global" in msg) or ("WeightsUnpickler" in msg) or ("weights_only" in msg) or ("Can't get attribute" in msg):
            return torch.load(path, map_location=device, weights_only=False)
        raise


def find_target_column(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if str(c).lower() in ("soh", "target", "label", "y", "true")]
    if candidates:
        return candidates[0]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise RuntimeError("No numeric columns found.")
    return numeric_cols[-1]


def prepare_features_raw(df: pd.DataFrame, target_col: str):
    df_num = df.select_dtypes(include=[np.number]).copy()
    if target_col not in df_num.columns:
        if target_col in df.columns:
            df_num[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        else:
            raise RuntimeError(f"Target column {target_col} not found.")
    features = df_num.drop(columns=[target_col], errors="ignore")
    target = df_num[target_col].values
    return features, target.astype(np.float32), df.index


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = mean_absolute_error(y_true, y_pred) if y_true.size > 0 else float("nan")
    mse = mean_squared_error(y_true, y_pred) if y_true.size > 0 else float("nan")
    rmse = float(np.sqrt(mse)) if np.isfinite(mse) else float("nan")
    r2 = r2_score(y_true, y_pred) if y_true.size > 0 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(np.abs(y_true) < 1e-8, 1e-8, y_true))) * 100.0 if y_true.size > 0 else float("nan")
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "MAPE(%)": float(mape)}


def plot_regression(y_true: np.ndarray, y_pred: np.ndarray, metrics: dict, outpath: Path, title: str):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    if y_true.size == 0 or y_pred.size == 0:
        plt.close()
        return
    axis_min, axis_max = 0.74, 1.01
    plt.plot([axis_min, axis_max], [axis_min, axis_max], "--")
    plt.xlim(axis_min, axis_max)
    plt.ylim(axis_min, axis_max)
    plt.xlabel("True SOH")
    plt.ylabel("Predicted SOH")
    plt.title(title)
    txt = "\n".join([f"{k}: {v:.4f}" if "MAPE" not in k else f"{k}: {v:.2f}%" for k, v in metrics.items()])
    plt.gca().text(0.05, 0.95, txt, transform=plt.gca().transAxes, verticalalignment="top")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def run_inference_on_array(model: nn.Module, X: np.ndarray, batch_size: int, device: torch.device, clusters: Optional[np.ndarray] = None) -> np.ndarray:
    model.to(device)
    model.eval()
    preds = []
    n = X.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = X[i:i + batch_size]
            xb_t = torch.from_numpy(xb).to(device)
            if clusters is None:
                cluster_batch = torch.zeros((xb_t.shape[0],), dtype=torch.long, device=device)
            else:
                cluster_batch = torch.from_numpy(clusters[i:i + batch_size]).to(device)
            out = model(xb_t, cluster_batch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            preds.append(out.detach().cpu().numpy().reshape(-1))
    return np.concatenate(preds) if preds else np.array([])


def detect_variant_from_state(state: Dict[str, torch.Tensor]) -> str:
    keys = list(state.keys())
    if any("token_proj" in k for k in keys):
        return "token"
    if any(k.startswith("cnn") or "cnn." in k for k in keys):
        return "cnn"
    if any("pos_emb" in k for k in keys):
        return "token"
    return "token"


def smart_state_copy(target_state: Dict[str, torch.Tensor], source_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    new_state = {}
    for k, tv in target_state.items():
        if k in source_state:
            sv = source_state[k]
            try:
                if hasattr(sv, "shape") and sv.shape == tv.shape:
                    new_state[k] = sv.clone()
                else:
                    if hasattr(sv, "shape") and hasattr(tv, "shape"):
                        min_dims = tuple(min(sv.shape[d], tv.shape[d]) for d in range(len(tv.shape)))
                        tcopy = tv.clone()
                        idx = tuple(slice(0, md) for md in min_dims)
                        tcopy[idx] = sv[idx]
                        new_state[k] = tcopy
                    else:
                        new_state[k] = tv
            except Exception:
                new_state[k] = tv
        else:
            new_state[k] = tv
    return new_state


def build_model_from_params_variant(tab_dim: int, params: Dict[str, Any], helper: Optional[dict], variant: str):
    emb_dim = int(params.get("emb_dim", 32))
    trans_n_layers = int(params.get("trans_n_layers", 3))
    trans_n_heads = int(params.get("trans_n_heads", 4))
    trans_d_model = int(params.get("trans_d_model", max(64, emb_dim)))
    trans_dim_feedforward = int(params.get("trans_dim_feedforward", max(256, trans_d_model * 2)))
    trans_dropout = float(params.get("trans_dropout", 0.1))
    cluster_emb_dim = int(params.get("cluster_emb_dim", 16))
    if trans_d_model % trans_n_heads != 0:
        for candidate in [16, 8, 4, 2, 1]:
            if trans_d_model % candidate == 0:
                trans_n_heads = candidate
                break
    n_dense = int(params.get("n_dense", 2))
    dense_units = [int(params.get(f"dense_{i}", 256)) for i in range(n_dense)]
    dropout = float(params.get("dropout", 0.2))
    num_clusters_safe = 1
    if helper is not None and helper.get("cluster_map") is not None:
        try:
            num_clusters_safe = max(1, int(len(helper.get("cluster_map"))))
        except Exception:
            num_clusters_safe = 1
    if variant == "token":
        return SOHNet_Token(tab_dim, cluster_emb_dim, num_clusters_safe, dense_units, dropout, trans_n_layers, trans_n_heads, trans_d_model, trans_dim_feedforward, trans_dropout)
    return SOHNet_CNN(tab_dim, cluster_emb_dim, num_clusters_safe, dense_units, dropout, trans_n_layers, trans_n_heads, trans_d_model, trans_dim_feedforward, trans_dropout)


def reconstruct_soh_from_state(state: Dict[str, torch.Tensor], params: Dict[str, Any], helper: Optional[dict]):
    if helper is None or helper.get("tab_cols") is None:
        raise RuntimeError("Cannot reconstruct model without tab_cols.")
    tab_dim = len(helper.get("tab_cols"))
    params = params or {}
    variant = detect_variant_from_state(state)
    model = build_model_from_params_variant(tab_dim, params, helper, variant)
    merged_state = smart_state_copy(model.state_dict(), state)
    model.load_state_dict(merged_state, strict=False)
    model.to(DEVICE)
    model.eval()
    return model


def try_load_joblib_model_or_helper(joblib_path: Path):
    if not joblib_path.exists():
        return None, None
    try:
        obj = joblib.load(joblib_path)
        helper = None
        model = None
        if isinstance(obj, dict):
            if any(k in obj for k in ("scaler", "tab_cols", "cluster_map", "col_medians", "scaler_and_map", "scalers_and_map")):
                helper = {}
                if "scaler" in obj:
                    helper["scaler"] = obj.get("scaler")
                if "scalers_and_map" in obj and isinstance(obj.get("scalers_and_map"), dict):
                    helper.update(obj.get("scalers_and_map"))
                if "scaler_and_map" in obj and isinstance(obj.get("scaler_and_map"), dict):
                    helper.update(obj.get("scaler_and_map"))
                for k in ("tab_cols", "cluster_map", "col_medians"):
                    if k in obj:
                        helper[k] = obj.get(k)
                if not helper:
                    helper = None
            if "model" in obj and isinstance(obj["model"], nn.Module):
                model = obj["model"]
        elif isinstance(obj, nn.Module):
            model = obj
        return model, helper
    except Exception:
        return None, None


def load_model_flexible(pth_path: Path, json_path: Optional[Path], helper: Optional[dict]) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    model = None
    domain_clf = None
    loaded_obj = None
    if pth_path.exists():
        try:
            loaded_obj = try_load_checkpoint(pth_path, DEVICE)
        except Exception as e:
            print(f"Failed to load {pth_path}: {e}")

    state_candidate = None
    params = None
    domain_state = None

    if isinstance(loaded_obj, dict):
        if "model" in loaded_obj and isinstance(loaded_obj["model"], nn.Module):
            try:
                state_candidate = loaded_obj["model"].state_dict()
                params = loaded_obj.get("params", None)
                domain_obj = loaded_obj.get("domain_classifier", loaded_obj.get("domain_clf", None))
                if isinstance(domain_obj, nn.Module):
                    domain_clf = domain_obj
            except Exception:
                pass
        if "model_state_dict" in loaded_obj:
            state_candidate = loaded_obj["model_state_dict"]
            domain_state = loaded_obj.get("domain_state_dict", None)
            params = loaded_obj.get("params", params)
        elif "state_dict" in loaded_obj:
            state_candidate = loaded_obj["state_dict"]
            params = loaded_obj.get("params", params)
        elif all(isinstance(v, torch.Tensor) for v in loaded_obj.values()):
            state_candidate = loaded_obj
    elif isinstance(loaded_obj, nn.Module):
        try:
            state_candidate = loaded_obj.state_dict()
        except Exception:
            pass

    if state_candidate is not None:
        if params is None and json_path is not None and json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    params = json.load(f)
            except Exception:
                params = {}
        try:
            model = reconstruct_soh_from_state(state_candidate, params or {}, helper)
            if domain_state is not None:
                try:
                    dhidden = (params or {}).get("domain_hidden", [64, 32])
                    if isinstance(dhidden, str):
                        dhidden = [int(x) for x in dhidden.split(",") if x.strip()]
                    domain_clf = DomainClassifier(in_dim=int((params or {}).get("trans_d_model", 128)), hidden=dhidden)
                    domain_clf.load_state_dict(domain_state)
                    domain_clf.to(DEVICE)
                    domain_clf.eval()
                except Exception:
                    pass
        except Exception as e:
            print(f"Failed to reconstruct model from {pth_path}: {e}")
            model = None

    if model is None and pth_path.suffix == ".pth":
        joblib_path = pth_path.with_suffix(".joblib")
        if joblib_path.exists():
            jm, jh = try_load_joblib_model_or_helper(joblib_path)
            if helper is None and jh is not None:
                helper = jh
            if jm is not None:
                if isinstance(jm, nn.Module):
                    try:
                        params = {}
                        if json_path is not None and json_path.exists():
                            with open(json_path, "r", encoding="utf-8") as f:
                                params = json.load(f)
                        model = reconstruct_soh_from_state(jm.state_dict(), params, helper)
                    except Exception:
                        model = jm
                        model.to(DEVICE)
                        model.eval()
    return model, domain_clf


def sample_from_range(df: pd.DataFrame, start_1based: int, end_1based: int, n: int, seed: int) -> pd.DataFrame:
    start_idx = max(1, int(start_1based))
    end_idx = int(end_1based)
    n_rows = len(df)
    if start_idx > n_rows:
        return df.iloc[0:0]
    end_idx_clipped = min(end_idx, n_rows)
    part = df.iloc[start_idx - 1:end_idx_clipped]
    if part.empty:
        return part
    sample_n = min(n, len(part))
    return part.sample(n=sample_n, replace=False, random_state=seed)


def build_sampled_sets_and_export(df_all: pd.DataFrame) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    df_all = df_all.reset_index(drop=True).copy()
    df_all["_orig_row"] = np.arange(1, len(df_all) + 1)

    sampled_parts = {}
    sampled_list = []
    for i, (s, e) in enumerate(RANGES_1BASED, start=1):
        sampled = sample_from_range(df_all, s, e, SAMPLE_PER_RANGE, RNG_SEED + i)
        sampled_parts[f"range_{i}"] = sampled.copy()
        sampled_list.append(sampled)
        available = len(df_all.iloc[max(0, s - 1):min(e, len(df_all))])
        print(f"Range {i}: ({s}, {e}) -> available {available}, sampled {len(sampled)}")

    combined = pd.concat(sampled_list, ignore_index=False) if sampled_list else df_all.iloc[0:0].copy()
    combined = combined.drop_duplicates(subset=["_orig_row"])
    target_total = SAMPLE_PER_RANGE * len(RANGES_1BASED)
    if len(combined) < target_total:
        need = target_total - len(combined)
        remaining = df_all[~df_all["_orig_row"].isin(set(combined["_orig_row"].tolist()))]
        if not remaining.empty:
            fill = remaining.sample(n=min(need, len(remaining)), replace=False, random_state=RNG_SEED + 999)
            combined = pd.concat([combined, fill], ignore_index=True)

    combined = combined.sort_values(by="_orig_row").reset_index(drop=True)
    combined.to_excel(SAMPLED_OUTPUT_XLSX, index=False)
    print(f"Saved sampled workbook to {SAMPLED_OUTPUT_XLSX}")
    return sampled_parts, combined


def choose_model_name_from_value(value: float, lower_threshold: float, upper_threshold: float) -> str:
    if np.isfinite(value):
        if value < lower_threshold:
            return "Model-A"
        if value < upper_threshold:
            return "Model-B"
        return "Model-C"
    return DEFAULT_CHOICE


def find_relative_distance_column(df: pd.DataFrame) -> Optional[str]:
    exact_candidates = {"relative distance", "relative_distance", "relative-distance", "relativedistance"}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in exact_candidates:
            return c
    for c in df.columns:
        cl = str(c).strip().lower()
        if "relative" in cl and "distance" in cl:
            return c
    return None


def build_choice_map_from_alltrue(excel_path: Path, lower_threshold: float, upper_threshold: float) -> Dict[int, str]:
    if not excel_path.exists():
        raise FileNotFoundError(f"Test excel not found: {excel_path}")
    xls = pd.ExcelFile(excel_path)
    if SOURCE_SHEET not in xls.sheet_names:
        print(f"Warning: '{SOURCE_SHEET}' sheet not found.")
        return {}
    df_all = pd.read_excel(xls, SOURCE_SHEET)
    relative_distance_col = find_relative_distance_column(df_all)
    if relative_distance_col is None:
        print("Warning: Relative distance column not found.")
        return {}

    mapping = {}
    vals = pd.to_numeric(df_all[relative_distance_col], errors="coerce").to_numpy()
    for idx, v in zip(df_all.index.to_numpy(), vals):
        mapping[int(idx)] = choose_model_name_from_value(v, lower_threshold, upper_threshold)
    print(f'Built choice map from "{relative_distance_col}" with thresholds {lower_threshold} and {upper_threshold}.')
    return mapping


def resolve_model_for_name(name: str, model_a, model_b, model_c):
    if name == "Model-A":
        return model_a if model_a is not None else (model_b if model_b is not None else model_c)
    if name == "Model-B":
        return model_b if model_b is not None else (model_c if model_c is not None else model_a)
    return model_c if model_c is not None else (model_b if model_b is not None else model_a)


def set_finetune_mode(model: nn.Module, mode: str):
    for p in model.parameters():
        p.requires_grad = False

    if mode == "all":
        for p in model.parameters():
            p.requires_grad = True
        return

    if mode == "last":
        last_linear = None
        if hasattr(model, "net") and isinstance(model.net, nn.Module):
            for m in reversed(list(model.net.modules())):
                if isinstance(m, nn.Linear):
                    last_linear = m
                    break
        if last_linear is not None:
            for p in last_linear.parameters():
                p.requires_grad = True
            return
        for p in model.parameters():
            p.requires_grad = True
        return

    if mode == "first":
        if hasattr(model, "token_proj"):
            for p in model.token_proj.parameters():
                p.requires_grad = True
            return
        if hasattr(model, "cnn"):
            for p in model.cnn.parameters():
                p.requires_grad = True
            return
        first_linear = None
        if hasattr(model, "net") and isinstance(model.net, nn.Module):
            for m in model.net.modules():
                if isinstance(m, nn.Linear):
                    first_linear = m
                    break
        if first_linear is not None:
            for p in first_linear.parameters():
                p.requires_grad = True
            return
        for p in model.parameters():
            p.requires_grad = True


def finetune_model(model: nn.Module, X: np.ndarray, y: np.ndarray, clusters: Optional[np.ndarray], epochs: int, lr: float, device: torch.device, val_split: float = 0.2, patience: int = 30, scheduler_patience: int = 10, min_delta: float = 1e-6, min_epochs_before_stop: int = 10, log_prefix: Optional[str] = None):
    if model is None:
        return None
    model = model.to(device)
    model.train()
    params_to_optimize = [p for p in model.parameters() if p.requires_grad]
    if not params_to_optimize:
        print("No trainable parameters found. Skipping fine-tune.")
        return model

    optimizer = torch.optim.Adam(params_to_optimize, lr=lr)
    loss_fn = nn.MSELoss()
    n = X.shape[0]
    if n == 0:
        return model

    val_n = max(1, int(max(0, val_split) * n)) if n > 1 else 0
    if val_n >= n:
        val_n = max(0, n // 5)
    if val_n > 0:
        idxs = np.random.permutation(n)
        val_idx = idxs[:val_n]
        train_idx = idxs[val_n:]
    else:
        train_idx = np.arange(n)
        val_idx = np.array([], dtype=int)

    X_t_all = torch.from_numpy(X.astype(np.float32)).to(device)
    y_t_all = torch.from_numpy(y.astype(np.float32)).to(device)
    clusters_t_all = torch.from_numpy(clusters.astype(np.int64)).to(device) if clusters is not None else None

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=scheduler_patience)
    best_val_loss = float("inf")
    best_state = None
    wait = 0
    batch = min(64, max(1, len(train_idx)))

    epoch_logs = []
    log_file_path = OUTPUT_DIR / f"finetune_log_{str(log_prefix).replace(os.sep, '_').replace(' ', '_')}.csv" if log_prefix is not None else None

    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(train_idx))
        epoch_loss = 0.0
        for i in range(0, len(train_idx), batch):
            bidx = train_idx[perm[i:i + batch]]
            xb = X_t_all[bidx]
            yb = y_t_all[bidx]
            cb = torch.zeros((xb.shape[0],), dtype=torch.long, device=device) if clusters_t_all is None else clusters_t_all[bidx]
            optimizer.zero_grad()
            out = model(xb, cb)
            if isinstance(out, (tuple, list)):
                out = out[0]
            loss = loss_fn(out.view(-1), yb.view(-1))
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * xb.shape[0]
        epoch_loss /= max(1, len(train_idx))

        val_rmse = None
        if val_idx.size > 0:
            model.eval()
            with torch.no_grad():
                xbv = X_t_all[val_idx]
                ybv = y_t_all[val_idx]
                cbv = torch.zeros((xbv.shape[0],), dtype=torch.long, device=device) if clusters_t_all is None else clusters_t_all[val_idx]
                outv = model(xbv, cbv)
                if isinstance(outv, (tuple, list)):
                    outv = outv[0]
                vloss = loss_fn(outv.view(-1), ybv.view(-1))
                val_rmse = float(np.sqrt(float(vloss.item())))
                scheduler.step(val_rmse)
        else:
            scheduler.step(epoch_loss)

        monitor = val_rmse if val_idx.size > 0 else epoch_loss
        if (monitor + min_delta) < best_val_loss:
            best_val_loss = monitor
            try:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            except Exception:
                best_state = None
            wait = 0
        else:
            wait += 1

        current_lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else lr
        epoch_logs.append({"epoch": ep + 1, "train_loss": epoch_loss, "val_rmse": val_rmse if val_rmse is not None else float("nan"), "lr": current_lr, "wait": wait})
        if log_file_path is not None:
            pd.DataFrame(epoch_logs).to_csv(log_file_path, index=False)

        print(f"  finetune epoch {ep + 1}/{epochs}, train_loss={epoch_loss:.6f}, val_rmse={(val_rmse if val_rmse is not None else float('nan')):.6f}, wait={wait}, lr={current_lr:.5g}")

        if (ep + 1) >= min_epochs_before_stop and wait >= patience:
            print("Early stopping triggered.")
            break

    if best_state is not None:
        try:
            model.load_state_dict(best_state, strict=False)
        except Exception as e:
            print(f"Failed to restore best fine-tune state: {e}")
    model.eval()
    return model


def prepare_X_for_df(df: pd.DataFrame, helper: Optional[dict]):
    target_col = find_target_column(df)
    features_df, y_true, idx = prepare_features_raw(df, target_col)
    tab_cols = helper.get("tab_cols") if helper is not None else None
    col_medians = helper.get("col_medians") if helper is not None else None

    if tab_cols is not None:
        X_aligned = np.zeros((features_df.shape[0], len(tab_cols)), dtype=float)
        for i, c in enumerate(tab_cols):
            if c in df.columns:
                colvals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
                if np.any(~np.isfinite(colvals)):
                    if col_medians is not None and i < len(col_medians) and col_medians[i] is not None:
                        fill = col_medians[i]
                    else:
                        finite = colvals[np.isfinite(colvals)]
                        fill = float(np.nanmedian(finite)) if finite.size > 0 else 0.0
                    colvals[~np.isfinite(colvals)] = fill
                X_aligned[:, i] = colvals
            else:
                X_aligned[:, i] = col_medians[i] if (col_medians is not None and i < len(col_medians)) else 0.0
        X_proc = X_aligned.astype(np.float32)
    else:
        X_proc = features_df.to_numpy(dtype=np.float32)

    scaler = helper.get("scaler") if helper is not None else None
    if scaler is not None:
        try:
            X_proc = scaler.transform(X_proc)
        except Exception:
            pass

    clusters_arr = None
    cluster_map = helper.get("cluster_map") if helper is not None else None
    if cluster_map is not None and "cluster" in df.columns:
        mapped = []
        for v in df["cluster"].to_numpy():
            try:
                mapped.append(cluster_map.get(int(v), 0))
            except Exception:
                mapped.append(0)
        clusters_arr = np.array(mapped, dtype=np.int64)

    return X_proc, clusters_arr, y_true, idx, target_col


def run_prediction_for_df(df: pd.DataFrame, model_a: Optional[nn.Module], model_b: Optional[nn.Module], model_c: Optional[nn.Module], helper: Optional[dict], choice_map: Dict[int, str], lower_threshold: float, upper_threshold: float):
    X_proc, clusters_arr, y_true, idx, _ = prepare_X_for_df(df, helper)

    if "_orig_row" in df.columns:
        orig_indices = df["_orig_row"].to_numpy()
    elif "index" in df.columns:
        orig_indices = df["index"].to_numpy()
    else:
        orig_indices = df.index.to_numpy()

    relative_distance_col_local = find_relative_distance_column(df)
    local_relative_distance_vals = pd.to_numeric(df[relative_distance_col_local], errors="coerce").to_numpy() if relative_distance_col_local is not None else None

    per_row_choice = []
    for i_row, original_idx in enumerate(orig_indices):
        chosen = None
        key = int(original_idx) - 1 if "_orig_row" in df.columns else int(original_idx)
        if key in choice_map:
            chosen = choice_map[key]
        elif local_relative_distance_vals is not None:
            chosen = choose_model_name_from_value(local_relative_distance_vals[i_row], lower_threshold, upper_threshold)
        if chosen is None:
            chosen = DEFAULT_CHOICE
        per_row_choice.append(chosen)
    per_row_choice = np.array(per_row_choice)

    y_pred = np.full((X_proc.shape[0],), np.nan, dtype=np.float32)
    for model_name in ["Model-A", "Model-B", "Model-C"]:
        mask = per_row_choice == model_name
        if not mask.any():
            continue
        model = resolve_model_for_name(model_name, model_a, model_b, model_c)
        if model is None:
            continue
        xi = X_proc[mask]
        ci = clusters_arr[mask] if clusters_arr is not None else None
        try:
            preds = run_inference_on_array(model, xi.astype(np.float32), BATCH_SIZE, DEVICE, clusters=ci)
            y_pred[mask] = preds
        except Exception as e:
            print(f"Inference failed for {model_name}: {e}")

    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    metrics = compute_metrics(y_true[valid_mask], y_pred[valid_mask]) if valid_mask.any() else {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan"), "MAPE(%)": float("nan")}
    return y_true, y_pred, idx, metrics


def evaluate_sampled_and_combined(sampled_dfs: Dict[str, pd.DataFrame], combined_df: pd.DataFrame, model_a: Optional[nn.Module], model_b: Optional[nn.Module], model_c: Optional[nn.Module], helper: Optional[dict], choice_map: Dict[int, str], output_dir: Path, prefix: str):
    results_summary = {}
    combined_rows = []

    for key, sdf in sampled_dfs.items():
        if sdf is None or sdf.shape[0] == 0:
            continue
        print(f"[{prefix}] Evaluating {key}, n={sdf.shape[0]}")
        y_true, y_pred, idx, metrics = run_prediction_for_df(sdf, model_a, model_b, model_c, helper, choice_map, LOWER_THRESHOLD, UPPER_THRESHOLD)
        results_summary[key] = metrics
        combined_rows.append(pd.DataFrame({"group": key, "index": idx, "true_SOH": y_true, "pred_SOH": y_pred, "error": y_true - y_pred}))

        out_df = pd.DataFrame({"true_SOH": y_true, "pred_SOH": y_pred, "error": y_true - y_pred}, index=idx)
        out_df.to_excel(output_dir / f"predictions_sampled_{key}_{prefix}.xlsx", index=True)

        valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
        plot_regression(y_true[valid_mask], y_pred[valid_mask], metrics, output_dir / f"regression_sampled_{key}_{prefix}.png", f"True vs Pred - sampled {key} ({prefix})")

    metrics_df = pd.DataFrame(results_summary).T
    metrics_df.to_excel(output_dir / f"metrics_sampled_summary_{prefix}.xlsx")

    if combined_df is not None and not combined_df.empty:
        print(f"[{prefix}] Evaluating combined set, n={combined_df.shape[0]}")
        y_true_c, y_pred_c, idx_c, metrics_c = run_prediction_for_df(combined_df, model_a, model_b, model_c, helper, choice_map, LOWER_THRESHOLD, UPPER_THRESHOLD)
        combined_pred_df = pd.DataFrame({"true_SOH": y_true_c, "pred_SOH": y_pred_c, "error": y_true_c - y_pred_c}, index=idx_c)
        combined_pred_df.to_excel(output_dir / f"predictions_combined_{prefix}.xlsx", index=True)
        valid_mask_c = np.isfinite(y_true_c) & np.isfinite(y_pred_c)
        plot_regression(y_true_c[valid_mask_c], y_pred_c[valid_mask_c], metrics_c, output_dir / f"regression_combined_{prefix}.png", f"True vs Pred - combined ({prefix})")
    else:
        combined_pred_df = pd.DataFrame()

    return results_summary, combined_pred_df


def main():
    torch.manual_seed(RNG_SEED)
    np.random.seed(RNG_SEED)

    helper = None
    if SCALERS_JOBLIB.exists():
        try:
            helper = joblib.load(SCALERS_JOBLIB)
            print("Loaded scalers_and_map.joblib")
        except Exception as e:
            print(f"Failed to load scalers_and_map.joblib: {e}")
    else:
        for jb in [MODEL_A_JOBLIB, MODEL_B_JOBLIB, MODEL_C_JOBLIB]:
            if jb.exists():
                _, jh = try_load_joblib_model_or_helper(jb)
                if jh is not None:
                    helper = jh
                    print(f"Loaded helper from {jb.name}")
                    break

    model_a, _ = load_model_flexible(MODEL_A_PTH, MODEL_A_JSON, helper)
    model_b, _ = load_model_flexible(MODEL_B_PTH, MODEL_B_JSON, helper)
    model_c, _ = load_model_flexible(MODEL_C_PTH, MODEL_C_JSON, helper)

    if model_a is None and MODEL_A_JOBLIB.exists():
        jm, jh = try_load_joblib_model_or_helper(MODEL_A_JOBLIB)
        if helper is None and jh is not None:
            helper = jh
        if isinstance(jm, nn.Module):
            try:
                params = {}
                if MODEL_A_JSON.exists():
                    with open(MODEL_A_JSON, "r", encoding="utf-8") as f:
                        params = json.load(f)
                model_a = reconstruct_soh_from_state(jm.state_dict(), params, helper)
            except Exception:
                model_a = jm.to(DEVICE).eval()

    if model_b is None and MODEL_B_JOBLIB.exists():
        jm, jh = try_load_joblib_model_or_helper(MODEL_B_JOBLIB)
        if helper is None and jh is not None:
            helper = jh
        if isinstance(jm, nn.Module):
            try:
                params = {}
                if MODEL_B_JSON.exists():
                    with open(MODEL_B_JSON, "r", encoding="utf-8") as f:
                        params = json.load(f)
                model_b = reconstruct_soh_from_state(jm.state_dict(), params, helper)
            except Exception:
                model_b = jm.to(DEVICE).eval()

    if model_c is None and MODEL_C_JOBLIB.exists():
        jm, jh = try_load_joblib_model_or_helper(MODEL_C_JOBLIB)
        if helper is None and jh is not None:
            helper = jh
        if isinstance(jm, nn.Module):
            try:
                params = {}
                if MODEL_C_JSON.exists():
                    with open(MODEL_C_JSON, "r", encoding="utf-8") as f:
                        params = json.load(f)
                model_c = reconstruct_soh_from_state(jm.state_dict(), params, helper)
            except Exception:
                model_c = jm.to(DEVICE).eval()

    if model_a is None and model_b is None and model_c is None:
        raise RuntimeError("No models could be loaded.")

    if not TEST_EXCEL.exists():
        raise FileNotFoundError(f"Test excel not found: {TEST_EXCEL}")

    xls = pd.ExcelFile(TEST_EXCEL)
    if SOURCE_SHEET not in xls.sheet_names:
        raise RuntimeError(f"'{SOURCE_SHEET}' sheet not found in test excel.")

    df_all = pd.read_excel(xls, SOURCE_SHEET)
    sampled_dfs, combined_test_df = build_sampled_sets_and_export(df_all)
    choice_map = build_choice_map_from_alltrue(TEST_EXCEL, LOWER_THRESHOLD, UPPER_THRESHOLD)

    print("\n=== Pre-finetune evaluation ===")
    _, pre_combined_df = evaluate_sampled_and_combined(sampled_dfs, combined_test_df, model_a, model_b, model_c, helper, choice_map, OUTPUT_DIR, "pre_finetune")

    train_added_df = pd.DataFrame()
    if TRAIN_EXCEL.exists():
        try:
            df_train = pd.read_excel(TRAIN_EXCEL)
            n_train = df_train.shape[0]
            k_train = min(max(1, int(np.round(0.01 * n_train))), n_train)
            if k_train > 0:
                sel_idx_t = np.random.choice(df_train.index.to_numpy(), size=k_train, replace=False)
                train_added_df = df_train.loc[sel_idx_t].copy()
                train_added_df["_orig_source"] = "train_1pct"
                print(f"Added {k_train} rows from training workbook for fine-tuning.")
        except Exception as e:
            print(f"Failed sampling training workbook for fine-tuning: {e}")

    finetune_parts = []
    base_k = MODEL_B_FINETUNE_PER_SHEET
    for key in ["range_1", "range_2", "range_3"]:
        sdf = sampled_dfs.get(key, pd.DataFrame())
        if sdf is None or sdf.shape[0] == 0:
            continue
        if key == "range_1":
            continue
        k_sel = min(sdf.shape[0], base_k * 2) if key == "range_2" else min(sdf.shape[0], base_k)
        sel_idx = np.random.choice(sdf.index.to_numpy(), size=k_sel, replace=False)
        part = sdf.loc[sel_idx].copy()
        part["_orig_variant"] = key
        finetune_parts.append(part)

    if not train_added_df.empty:
        finetune_parts.append(train_added_df.copy())

    finetune_df = pd.concat(finetune_parts, ignore_index=False).reset_index(drop=False) if finetune_parts else pd.DataFrame()

    if not finetune_df.empty:
        X_fine, clusters_fine, y_fine, _, _ = prepare_X_for_df(finetune_df, helper)
    else:
        X_fine = np.zeros((0, 0), dtype=np.float32)
        clusters_fine = None
        y_fine = np.array([], dtype=np.float32)

    model_a_orig_state = model_a.state_dict() if model_a is not None else None
    model_b_orig_state = model_b.state_dict() if model_b is not None else None
    model_c_orig_state = model_c.state_dict() if model_c is not None else None

    any_finetune_done = False
    if X_fine.shape[0] > 0:
        any_finetune_done = True
        var_name = "1pct"
        print(f"\nStarting fine-tune variant '{var_name}' (n={X_fine.shape[0]})")

        for strat in FINETUNE_STRATEGIES:
            print(f"\n=== Variant {var_name} | Strategy {strat} ===")

            if model_a is not None and model_a_orig_state is not None:
                try:
                    model_a.load_state_dict(model_a_orig_state)
                    model_a.to(DEVICE)
                    model_a.eval()
                except Exception:
                    pass
            if model_b is not None and model_b_orig_state is not None:
                try:
                    model_b.load_state_dict(model_b_orig_state)
                    model_b.to(DEVICE)
                    model_b.eval()
                except Exception:
                    pass
            if model_c is not None and model_c_orig_state is not None:
                try:
                    model_c.load_state_dict(model_c_orig_state)
                    model_c.to(DEVICE)
                    model_c.eval()
                except Exception:
                    pass

            if model_a is not None:
                set_finetune_mode(model_a, strat)
            if model_b is not None:
                set_finetune_mode(model_b, strat)
            if model_c is not None:
                set_finetune_mode(model_c, strat)

            if model_a is not None:
                print("Fine-tuning Model-A...")
                model_a = finetune_model(model_a, X_fine, y_fine, clusters_fine, MODEL_A_FINETUNE_MAX_EPOCHS, MODEL_A_FINETUNE_LR, DEVICE, patience=MODEL_A_FINETUNE_PATIENCE, scheduler_patience=MODEL_A_SCHEDULER_PATIENCE, min_epochs_before_stop=MODEL_A_MIN_EPOCHS_BEFORE_STOP, log_prefix=f"{var_name}_{strat}_Model-A")

            if model_b is not None:
                print("Fine-tuning Model-B...")
                model_b = finetune_model(model_b, X_fine, y_fine, clusters_fine, MODEL_B_FINETUNE_MAX_EPOCHS, MODEL_B_FINETUNE_LR, DEVICE, patience=MODEL_B_FINETUNE_PATIENCE, scheduler_patience=MODEL_B_SCHEDULER_PATIENCE, min_epochs_before_stop=MODEL_B_MIN_EPOCHS_BEFORE_STOP, log_prefix=f"{var_name}_{strat}_Model-B")

            if model_c is not None:
                print("Fine-tuning Model-C...")
                model_c = finetune_model(model_c, X_fine, y_fine, clusters_fine, MODEL_C_FINETUNE_MAX_EPOCHS, MODEL_C_FINETUNE_LR, DEVICE, patience=MODEL_C_FINETUNE_PATIENCE, scheduler_patience=MODEL_C_SCHEDULER_PATIENCE, min_epochs_before_stop=MODEL_C_MIN_EPOCHS_BEFORE_STOP, log_prefix=f"{var_name}_{strat}_Model-C")

            strat_prefix = f"post_finetune_{var_name}_{strat}"
            _, post_combined_df = evaluate_sampled_and_combined(sampled_dfs, combined_test_df, model_a, model_b, model_c, helper, choice_map, OUTPUT_DIR, strat_prefix)
            post_combined_df.to_excel(OUTPUT_DIR / f"predictions_combined_{strat_prefix}.xlsx", index=True)

    if not any_finetune_done:
        print("No fine-tune samples were found. Skipping fine-tune.")

    try:
        pre_combined_df.to_excel(OUTPUT_DIR / "predictions_combined_pre_finetune.xlsx", index=False)
    except Exception:
        pass

    print("All done. Outputs in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
