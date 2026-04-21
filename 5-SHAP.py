#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import os
import json
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt
from sklearn.utils import resample

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR
TEST_EXCEL = MODEL_DIR / "Test-dataset_features_extracted.xlsx"
MODEL_A_PTH = MODEL_DIR / "Model-A.pth"
MODEL_A_JSON = MODEL_DIR / "Model-A.json"
MODEL_A_JOBLIB = MODEL_DIR / "Model-A.joblib"
MODEL_B_PTH = MODEL_DIR / "Model-B.pth"
MODEL_B_JSON = MODEL_DIR / "Model-B.json"
MODEL_B_JOBLIB = MODEL_DIR / "Model-B.joblib"
MODEL_C_PTH = MODEL_DIR / "Model-C.pth"
MODEL_C_JSON = MODEL_DIR / "Model-C.json"
MODEL_C_JOBLIB = MODEL_DIR / "Model-C.joblib"
SCALERS_JOBLIB = MODEL_DIR / "scalers_and_map.joblib"
OUTPUT_DIR = MODEL_DIR / "shap_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHEET_TO_EXPLAIN = "sheet2"
NUM_BACKGROUND = 100
NUM_SAMPLES = 200
RANDOM_STATE = 42
BATCH_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLD_A = 0.11
THRESHOLD_B = 0.33
DEFAULT_CHOICE = "Model-C"

PER_PART_N = 300
PART_RANGES_1BASED = [(1, 531), (531, 1742), (1742, 3984)]

print("Device:", DEVICE)


class DomainClassifier(nn.Module):
    def __init__(self, in_dim: int = 128, hidden: Optional[List[int]] = None):
        super().__init__()
        if hidden is None:
            hidden = [64, 32]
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

    def forward(self, x_tab, cluster_ids):
        b, td = x_tab.shape
        x_tokens = x_tab.unsqueeze(-1)
        x_proj = self.token_proj(x_tokens)
        pe = self.pos_emb
        if pe.shape[1] >= td:
            pos = pe[:, :td, :].to(x_proj.device)
        else:
            pad_len = td - pe.shape[1]
            pad = torch.zeros((1, pad_len, pe.shape[2]), device=pe.device, dtype=pe.dtype)
            pos = torch.cat([pe.to(x_proj.device), pad], dim=1)
        x_proj = x_proj + pos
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
        self.cluster_emb = nn.Embedding(max(1, num_clusters), cluster_emb_dim)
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

    def get_tab_emb(self, x_tab):
        x_in = x_tab.unsqueeze(1)
        x_conv = self.cnn(x_in)
        x_proj = x_conv.permute(0, 2, 1).contiguous()
        pe = self.pos_emb
        if pe.shape[1] >= x_proj.shape[1]:
            pos = pe[:, :x_proj.shape[1], :].to(x_proj.device)
        else:
            pad_len = x_proj.shape[1] - pe.shape[1]
            pad = torch.zeros((1, pad_len, pe.shape[2]), device=pe.device, dtype=pe.dtype)
            pos = torch.cat([pe.to(x_proj.device), pad], dim=1)
        x_proj = x_proj + pos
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


def try_torch_load_with_retry(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device)
    except Exception as e:
        msg = str(e)
        print(f"torch.load failed for {path}: {msg}")
        if (
            "Weights only load failed" in msg
            or "Unsupported global" in msg
            or "WeightsUnpickler" in msg
            or "Can't get attribute" in msg
            or "weights_only" in msg
        ):
            try:
                safe = getattr(torch.serialization, "add_safe_globals", None)
                if callable(safe):
                    safe([DomainClassifier, SOHNet])
            except Exception:
                pass
            print("Retrying torch.load with weights_only=False.")
            return torch.load(path, map_location=device, weights_only=False)
        raise


def find_target_column(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if str(c).lower() in ("soh", "target", "label", "y", "true")]
    if candidates:
        return candidates[0]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        raise RuntimeError("No numeric columns found in sheet.")
    return numeric_cols[-1]


def find_relative_distance_column(df: pd.DataFrame) -> Optional[str]:
    exact = {"relative distance", "relative_distance", "relativedistance"}
    for c in df.columns:
        key = str(c).strip().lower().replace("-", " ")
        if key in exact:
            return c
    for c in df.columns:
        key = str(c).strip().lower().replace("_", " ").replace("-", " ")
        if "relative" in key and "distance" in key:
            return c
    return None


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


def run_inference_on_array(model: nn.Module, X: np.ndarray, batch_size: int, device: torch.device, clusters: Optional[np.ndarray] = None) -> np.ndarray:
    model.to(device)
    model.eval()
    preds = []
    n = X.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = X[i : i + batch_size]
            xb_t = torch.from_numpy(xb).to(device)
            if clusters is None:
                cluster_batch = torch.zeros((xb_t.shape[0],), dtype=torch.long, device=device)
            else:
                cluster_batch = torch.from_numpy(clusters[i : i + batch_size]).to(device)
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
                if sv.shape == tv.shape:
                    new_state[k] = sv.clone()
                else:
                    min_dims = tuple(min(sv.shape[d], tv.shape[d]) for d in range(len(tv.shape)))
                    tcopy = tv.clone()
                    idx = tuple(slice(0, md) for md in min_dims)
                    tcopy[idx] = sv[idx]
                    new_state[k] = tcopy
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
        return SOHNet_Token(
            tab_dim=tab_dim,
            cluster_emb_dim=cluster_emb_dim,
            num_clusters=num_clusters_safe,
            hidden_sizes=dense_units,
            dropout=dropout,
            trans_n_layers=trans_n_layers,
            trans_n_heads=trans_n_heads,
            trans_d_model=trans_d_model,
            trans_dim_feedforward=trans_dim_feedforward,
            trans_dropout=trans_dropout,
        )
    return SOHNet_CNN(
        tab_dim=tab_dim,
        cluster_emb_dim=cluster_emb_dim,
        num_clusters=num_clusters_safe,
        hidden_sizes=dense_units,
        dropout=dropout,
        trans_n_layers=trans_n_layers,
        trans_n_heads=trans_n_heads,
        trans_d_model=trans_d_model,
        trans_dim_feedforward=trans_dim_feedforward,
        trans_dropout=trans_dropout,
    )


def reconstruct_soh_from_state(state: Dict[str, torch.Tensor], params: Dict[str, Any], helper: Optional[dict]):
    if helper is None or helper.get("tab_cols") is None:
        raise RuntimeError("Cannot reconstruct model without helper containing tab_cols.")
    tab_dim = len(helper.get("tab_cols"))
    params = params or {}
    variant = detect_variant_from_state(state)
    model = build_model_from_params_variant(tab_dim, params, helper, variant)
    merged_state = smart_state_copy(model.state_dict(), state)
    model.load_state_dict(merged_state, strict=False)
    model.to(DEVICE)
    model.eval()
    print(f"Reconstructed model variant={variant} tab_dim={tab_dim}.")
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
    except Exception as e:
        print(f"Failed to load joblib {joblib_path}: {e}")
        return None, None


def load_model_flexible(pth_path: Path, json_path: Path, helper: Optional[dict]) -> Optional[nn.Module]:
    model = None
    loaded_obj = None
    if pth_path.exists():
        try:
            loaded_obj = try_torch_load_with_retry(pth_path, DEVICE)
            print(f"Loaded checkpoint: {pth_path.name}")
        except Exception as e:
            print(f"Checkpoint load failed for {pth_path}: {e}")
            loaded_obj = None

    state_candidate = None
    params = None

    if isinstance(loaded_obj, dict):
        if "model" in loaded_obj and isinstance(loaded_obj["model"], nn.Module):
            try:
                state_candidate = loaded_obj["model"].state_dict()
                params = loaded_obj.get("params", None)
            except Exception:
                pass
        if "model_state_dict" in loaded_obj:
            state_candidate = loaded_obj["model_state_dict"]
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
        if params is None and json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    params = json.load(f)
            except Exception:
                params = {}
        params = params or {}
        try:
            model = reconstruct_soh_from_state(state_candidate, params, helper)
        except Exception as e:
            print(f"Reconstruction failed for {pth_path.name}: {e}")
            model = None

    if model is None and pth_path.suffix == ".pth":
        joblib_path = pth_path.with_suffix(".joblib")
        if joblib_path.exists():
            joblib_model, joblib_helper = try_load_joblib_model_or_helper(joblib_path)
            if helper is None and joblib_helper is not None:
                helper = joblib_helper
            if isinstance(joblib_model, nn.Module):
                try:
                    params = {}
                    if json_path.exists():
                        with open(json_path, "r", encoding="utf-8") as f:
                            params = json.load(f)
                    model = reconstruct_soh_from_state(joblib_model.state_dict(), params, helper)
                except Exception:
                    model = joblib_model
                    model.to(DEVICE)
                    model.eval()
    return model


def normalize_inputs_for_model(x_np: np.ndarray, model: nn.Module) -> np.ndarray:
    if not hasattr(model, "tab_dim"):
        return x_np
    expected = int(getattr(model, "tab_dim"))
    if x_np.shape[1] == expected:
        return x_np
    if x_np.shape[1] > expected:
        return x_np[:, :expected]
    pad = np.zeros((x_np.shape[0], expected - x_np.shape[1]), dtype=x_np.dtype)
    return np.concatenate([x_np, pad], axis=1)


def route_model_name_from_relative_distance(value: float) -> str:
    if np.isfinite(value):
        if value < THRESHOLD_A:
            return "Model-A"
        if value < THRESHOLD_B:
            return "Model-B"
        return "Model-C"
    return DEFAULT_CHOICE


def build_choice_labels(relative_values: np.ndarray) -> np.ndarray:
    return np.array([route_model_name_from_relative_distance(v) for v in relative_values], dtype=object)


def map_cluster_ids_from_input(cluster_values: np.ndarray, helper: Optional[dict], default_n: int) -> np.ndarray:
    rounded = np.rint(cluster_values).astype(int)
    cluster_map = helper.get("cluster_map") if helper is not None else None
    if isinstance(cluster_map, dict) and cluster_map:
        mapped = [cluster_map.get(int(v), 0) for v in rounded]
        return np.asarray(mapped, dtype=np.int64)
    if default_n <= 0:
        return np.zeros((len(cluster_values),), dtype=np.int64)
    clipped = np.clip(rounded, 0, default_n - 1)
    return clipped.astype(np.int64)


def sample_indices_by_parts(n_total: int, rng: np.random.RandomState) -> Dict[str, np.ndarray]:
    parts = {}
    for i, (start1, end1) in enumerate(PART_RANGES_1BASED, start=1):
        s0 = max(0, int(start1) - 1)
        e0 = min(int(end1) - 1, n_total - 1)
        available = np.arange(s0, e0 + 1, dtype=int) if s0 <= e0 else np.array([], dtype=int)
        if available.size == 0:
            sel = np.array([], dtype=int)
        else:
            k = min(PER_PART_N, available.size)
            sel = rng.choice(available, size=k, replace=False)
            sel = np.sort(sel)
        parts[f"part{i}"] = sel
    return parts


def save_sampled_workbook(df: pd.DataFrame, sampled_parts: Dict[str, np.ndarray]):
    rows = []
    for part_name, idxs in sampled_parts.items():
        if idxs.size == 0:
            continue
        sub = df.iloc[idxs].copy().reset_index().rename(columns={"index": "orig_index"})
        sub.insert(0, "part", part_name)
        rows.append(sub)
    if not rows:
        return
    out_df = pd.concat(rows, ignore_index=True)
    out_path = OUTPUT_DIR / f"sampled_{PER_PART_N * len(sampled_parts)}_rows.xlsx"
    out_df.to_excel(out_path, index=False)
    print(f"Saved sampled workbook to {out_path}")


def apply_scaler_with_extras(x_raw: np.ndarray, n_scaled: int, scaler) -> np.ndarray:
    if scaler is None:
        return x_raw.astype(np.float32)
    out = x_raw.astype(np.float32).copy()
    if n_scaled <= 0:
        return out
    try:
        out[:, :n_scaled] = scaler.transform(out[:, :n_scaled])
    except Exception:
        try:
            out[:, :n_scaled] = scaler.transform(x_raw[:, :n_scaled])
        except Exception:
            pass
    return out


def compute_shap_moe(
    model_a: Optional[nn.Module],
    model_b: Optional[nn.Module],
    model_c: Optional[nn.Module],
    helper: Optional[dict],
    X_proc: np.ndarray,
    feature_names: List[str],
    df_sheet: pd.DataFrame,
    out_prefix: str,
):
    rel_idx = None
    cluster_idx = None
    for i, fn in enumerate(feature_names):
        key = str(fn).strip().lower().replace("_", " ").replace("-", " ")
        if rel_idx is None and "relative" in key and "distance" in key:
            rel_idx = i
        if cluster_idx is None and key == "cluster":
            cluster_idx = i
    if rel_idx is None:
        raise RuntimeError("Relative distance feature not found in the aligned SHAP feature set.")

    scaler = helper.get("scaler") if helper is not None else None
    cluster_map = helper.get("cluster_map") if helper is not None else None
    num_clusters = len(cluster_map) if isinstance(cluster_map, dict) and cluster_map else 1

    def predict_moe(x_np: np.ndarray) -> np.ndarray:
        n = x_np.shape[0]
        preds = np.zeros((n,), dtype=np.float32)
        relative_vals = x_np[:, rel_idx]
        choices = build_choice_labels(relative_vals)

        if cluster_idx is not None:
            cluster_vals = x_np[:, cluster_idx]
            cluster_ids = map_cluster_ids_from_input(cluster_vals, helper, num_clusters)
        else:
            cluster_ids = np.zeros((n,), dtype=np.int64)

        mapping = {
            "Model-A": (model_a, np.where(choices == "Model-A")[0]),
            "Model-B": (model_b, np.where(choices == "Model-B")[0]),
            "Model-C": (model_c, np.where(choices == "Model-C")[0]),
        }

        for _, (model_obj, indices) in mapping.items():
            if model_obj is None or len(indices) == 0:
                continue
            x_batch = normalize_inputs_for_model(x_np[indices], model_obj)
            c_batch = cluster_ids[indices] if cluster_idx is not None else None
            batch_preds = run_inference_on_array(model_obj, x_batch.astype(np.float32), BATCH_SIZE, DEVICE, clusters=c_batch)
            preds[indices] = batch_preds
        return preds

    bg_size = max(1, min(NUM_BACKGROUND, X_proc.shape[0]))
    bg = resample(X_proc, n_samples=bg_size, random_state=RANDOM_STATE) if X_proc.shape[0] > bg_size else X_proc
    print(f"Creating KernelExplainer with background {bg.shape}")
    explainer = shap.KernelExplainer(predict_moe, bg)
    print(f"Computing SHAP values for {X_proc.shape}")
    shap_vals = explainer.shap_values(X_proc, nsamples=NUM_SAMPLES)
    shap_arr = np.array(shap_vals)
    if shap_arr.ndim == 3:
        shap_arr = shap_arr[0]

    np.save(out_prefix + "_moe_shap_matrix.npy", shap_arr)
    shap_df = pd.DataFrame(shap_arr, columns=feature_names)
    shap_rows_csv = out_prefix + "_moe_shap_matrix_rowsamples.csv"
    shap_df.to_csv(shap_rows_csv, index=False)

    sample_ids = df_sheet.index.astype(str).tolist()
    shap_df_t = shap_df.T
    if len(sample_ids) == shap_df.shape[0]:
        shap_df_t.columns = sample_ids
    shap_trans_csv = out_prefix + "_moe_shap_matrix_features_by_sample.csv"
    shap_df_t.to_csv(shap_trans_csv)

    mean_abs = np.nanmean(np.abs(shap_arr), axis=0)
    importance_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    importance_csv = out_prefix + "_moe_shap_summary.csv"
    importance_df.to_csv(importance_csv, index=False)

    importance_no_cluster = importance_df[~importance_df["feature"].astype(str).str.strip().str.lower().eq("cluster")].copy()
    importance_sorted = importance_no_cluster.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance_sorted_csv = out_prefix + "_moe_shap_feature_importance_sorted_no_cluster.csv"
    importance_sorted.to_csv(importance_sorted_csv, index=False)

    plt.figure(figsize=(8, max(4, len(importance_sorted) * 0.25)))
    plt.barh(importance_sorted["feature"][::-1], importance_sorted["mean_abs_shap"][::-1])
    plt.xlabel("mean(|SHAP value|)")
    plt.title("MOE feature importance (cluster omitted)")
    plt.tight_layout()
    bar_path = out_prefix + "_moe_shap_feature_importance_bar_no_cluster.png"
    plt.savefig(bar_path, dpi=150)
    plt.close()

    if cluster_idx is not None:
        keep_idx = [i for i in range(len(feature_names)) if i != cluster_idx]
        heatmap_data = shap_arr[:, keep_idx].T
        heatmap_feature_names = [feature_names[i] for i in keep_idx]
    else:
        heatmap_data = shap_arr.T
        heatmap_feature_names = feature_names

    heatmap_df = pd.DataFrame(heatmap_data, index=heatmap_feature_names)
    if heatmap_data.shape[1] == len(sample_ids):
        heatmap_df.columns = sample_ids
    heatmap_csv = out_prefix + "_moe_shap_matrix_features_by_sample_no_cluster.csv"
    heatmap_df.to_csv(heatmap_csv)

    plt.figure(figsize=(min(40, max(8, heatmap_data.shape[1] * 0.02)), min(20, max(6, heatmap_data.shape[0] * 0.25))))
    im = plt.imshow(heatmap_data, aspect="auto", interpolation="nearest", cmap="bwr")
    plt.colorbar(im, fraction=0.02, pad=0.02)
    plt.yticks(ticks=np.arange(len(heatmap_feature_names)), labels=heatmap_feature_names)
    n_samples_sub = heatmap_data.shape[1]
    if n_samples_sub <= 50:
        plt.xticks(ticks=np.arange(n_samples_sub), labels=sample_ids, rotation=90)
    else:
        step = max(1, n_samples_sub // 50)
        ticks = np.arange(0, n_samples_sub, step)
        labels = [sample_ids[i] for i in ticks]
        plt.xticks(ticks=ticks, labels=labels, rotation=90)
    plt.xlabel("Sample index")
    plt.title("MOE SHAP heatmap (cluster omitted)")
    plt.tight_layout()
    heatmap_path = out_prefix + "_moe_shap_heatmap_no_cluster.png"
    plt.savefig(heatmap_path, dpi=150)
    plt.close()

    return {
        "shap_matrix_npy": out_prefix + "_moe_shap_matrix.npy",
        "shap_rows_csv": shap_rows_csv,
        "shap_trans_csv": shap_trans_csv,
        "importance_csv": importance_csv,
        "importance_sorted_csv": importance_sorted_csv,
        "importance_bar_png": bar_path,
        "heatmap_csv": heatmap_csv,
        "heatmap_png": heatmap_path,
    }


def save_shap_excel(excel_path: str, shap_rows_csv: str, df_sub: pd.DataFrame):
    try:
        shap_df = pd.read_csv(shap_rows_csv)
        sample_ids = df_sub["orig_index"].astype(str).tolist() if "orig_index" in df_sub.columns else df_sub.index.astype(str).tolist()
        shap_df.insert(0, "orig_index", sample_ids)
        shap_df.to_excel(excel_path, index=False)
        print(f"Saved combined SHAP Excel: {excel_path}")
    except Exception as e:
        print(f"Failed saving SHAP Excel: {e}")


def build_aligned_feature_matrix(df: pd.DataFrame, helper: Optional[dict]):
    target_col = find_target_column(df)
    features_df, y_true, idx = prepare_features_raw(df, target_col)
    rel_col = find_relative_distance_column(df)
    if rel_col is not None and rel_col not in features_df.columns:
        colvals = pd.to_numeric(df[rel_col], errors="coerce")
        med = float(np.nanmedian(colvals[np.isfinite(colvals)])) if np.any(np.isfinite(colvals)) else 0.0
        features_df["Relative distance"] = colvals.fillna(med).to_numpy(dtype=float)
    if "cluster" in df.columns and "cluster" not in features_df.columns:
        colvals = pd.to_numeric(df["cluster"], errors="coerce")
        features_df["cluster"] = colvals.fillna(0).to_numpy(dtype=float)

    tab_cols = helper.get("tab_cols") if helper is not None else None
    col_medians = helper.get("col_medians") if helper is not None else None

    if tab_cols is not None:
        cols_final = list(tab_cols)
        if "Relative distance" in features_df.columns and "Relative distance" not in cols_final:
            cols_final.append("Relative distance")
        if "cluster" in features_df.columns and "cluster" not in cols_final:
            cols_final.append("cluster")
        X_raw = np.zeros((features_df.shape[0], len(cols_final)), dtype=float)
        for i, c in enumerate(cols_final):
            src_col = None
            if c in df.columns:
                src_col = c
            elif c in features_df.columns:
                src_col = c
            elif c == "Relative distance":
                alt = find_relative_distance_column(df)
                if alt is not None:
                    src_col = alt
            if src_col is not None:
                colvals = pd.to_numeric(df[src_col] if src_col in df.columns else features_df[src_col], errors="coerce").to_numpy(dtype=float)
                if np.any(~np.isfinite(colvals)):
                    if col_medians is not None and i < len(col_medians) and np.isfinite(col_medians[i]):
                        fill = float(col_medians[i])
                    else:
                        finite = colvals[np.isfinite(colvals)]
                        fill = float(np.nanmedian(finite)) if finite.size > 0 else 0.0
                    colvals[~np.isfinite(colvals)] = fill
                X_raw[:, i] = colvals
            else:
                X_raw[:, i] = float(col_medians[i]) if (col_medians is not None and i < len(col_medians) and np.isfinite(col_medians[i])) else 0.0
        scaler = helper.get("scaler") if helper is not None else None
        X_proc = apply_scaler_with_extras(X_raw, len(tab_cols), scaler)
        feature_names = cols_final
    else:
        feature_names = list(features_df.columns)
        X_raw = features_df.to_numpy(dtype=np.float32)
        X_proc = X_raw.copy()
    return X_proc.astype(np.float32), feature_names, y_true, idx


def main_shap():
    helper = None
    if SCALERS_JOBLIB.exists():
        try:
            helper = joblib.load(SCALERS_JOBLIB)
            print(f"Loaded helper from {SCALERS_JOBLIB.name}")
        except Exception as e:
            print(f"Failed loading helper: {e}")
            helper = None
    else:
        for jb in (MODEL_A_JOBLIB, MODEL_B_JOBLIB, MODEL_C_JOBLIB):
            if jb.exists():
                _, jh = try_load_joblib_model_or_helper(jb)
                if jh is not None:
                    helper = jh
                    print(f"Loaded helper from {jb.name}")
                    break

    model_a = load_model_flexible(MODEL_A_PTH, MODEL_A_JSON, helper)
    model_b = load_model_flexible(MODEL_B_PTH, MODEL_B_JSON, helper)
    model_c = load_model_flexible(MODEL_C_PTH, MODEL_C_JSON, helper)

    if model_a is None and model_b is None and model_c is None:
        raise RuntimeError("No models loaded.")

    if not TEST_EXCEL.exists():
        raise FileNotFoundError(f"Test Excel not found: {TEST_EXCEL}")
    xls = pd.ExcelFile(TEST_EXCEL)
    if SHEET_TO_EXPLAIN not in xls.sheet_names:
        raise RuntimeError(f"Sheet {SHEET_TO_EXPLAIN} not found in {TEST_EXCEL.name}")
    df = pd.read_excel(xls, SHEET_TO_EXPLAIN)

    X_proc_full, feature_names, _, _ = build_aligned_feature_matrix(df, helper)
    n_total = X_proc_full.shape[0]
    rng = np.random.RandomState(RANDOM_STATE)
    sampled_parts = sample_indices_by_parts(n_total, rng)
    save_sampled_workbook(df, sampled_parts)

    results = {}
    for i, key in enumerate(["part1", "part2", "part3"], start=1):
        sel_pos = sampled_parts[key]
        df_part = df.iloc[sel_pos].copy().reset_index().rename(columns={"index": "orig_index"})
        X_sub = X_proc_full[sel_pos]
        order = np.argsort(df_part["orig_index"].astype(int).to_numpy())
        df_part = df_part.iloc[order].reset_index(drop=True)
        X_sub = X_sub[order]
        df_part_for_shap = df_part.copy()
        df_part_for_shap.index = df_part["orig_index"].astype(str)
        out_prefix = str(OUTPUT_DIR / f"shap_MOE_{SHEET_TO_EXPLAIN}_part{i}")
        print(f"Computing SHAP for {key}: {X_sub.shape[0]} samples")
        res = compute_shap_moe(model_a, model_b, model_c, helper, X_sub, feature_names, df_part_for_shap, out_prefix)
        save_shap_excel(out_prefix + "_combined_shap_meta.xlsx", res["shap_rows_csv"], df_part)
        results[key] = {"df": df_part, "res": res}

    combined_positions = np.unique(np.concatenate([sampled_parts["part1"], sampled_parts["part2"], sampled_parts["part3"]]))
    orig_indices = df.index.values[combined_positions]
    order_combined = np.argsort(orig_indices.astype(int))
    combined_positions = combined_positions[order_combined]
    df_combined = df.iloc[combined_positions].reset_index().rename(columns={"index": "orig_index"})
    X_combined = X_proc_full[combined_positions]
    df_combined_for_shap = df_combined.copy()
    df_combined_for_shap.index = df_combined["orig_index"].astype(str)
    out_prefix_combined = str(OUTPUT_DIR / f"shap_MOE_{SHEET_TO_EXPLAIN}_combined_union")
    print(f"Computing SHAP for combined union: {X_combined.shape[0]} samples")
    res_combined = compute_shap_moe(model_a, model_b, model_c, helper, X_combined, feature_names, df_combined_for_shap, out_prefix_combined)
    save_shap_excel(out_prefix_combined + "_combined_shap_meta.xlsx", res_combined["shap_rows_csv"], df_combined)

    print(f"All done. Outputs in: {OUTPUT_DIR}")
    return {"parts": results, "combined": res_combined}


if __name__ == "__main__":
    main_shap()
