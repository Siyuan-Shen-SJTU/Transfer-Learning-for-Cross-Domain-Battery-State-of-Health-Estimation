#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the proposed domain-adversarial model or source-only candidate A from Excel.

python "4-1-Proposed Model.py" --model proposed
python "4-1-Proposed Model.py" --model A
Use --smoke-test for a real optimization step or --epochs to limit training.
"""
from __future__ import annotations
import argparse
import csv
import math
import os
import json
import random
import joblib
from typing import Tuple, Dict, Any, List, Optional
from itertools import cycle
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset

from soh_models import SourceRegressor
from soh_source import FEATURES, candidate_a_mean_curves, prepare_source_candidate_a


# ---------------- User parameters ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = str(SCRIPT_DIR)

TRAIN_FILE = os.path.join(BASE_DIR, "Train-dataset_features_extracted.xlsx")
TEST_ALL_FILE = os.path.join(BASE_DIR, "Test-dataset_features_extracted.xlsx")

TEST_ALL_SHEET = "sheet1"
SHEET_DATA = "dataset"
SHEET_MEAN = "mean"

USE_OPTUNA = False
N_TRIALS = 100
RANDOM_SEED = 42

NUM_EPOCHS_FINAL = 2000
PATIENCE_FINAL = 80
LR_STEP_PATIENCE_FINAL = 20

NUM_EPOCHS_SEARCH = 40
PATIENCE_SEARCH = 8
LR_STEP_PATIENCE_SEARCH = 4

VALID_FRAC_OF_TRAIN = 0.10
TEST_SIZE = 0.20
SUBSET_OF_TRAIN_FRAC = 0.5

IS_WINDOWS = (os.name == 'nt')
CPU_COUNT = os.cpu_count() or 4
if IS_WINDOWS:
    N_WORKERS = 0
else:
    N_WORKERS = min(4, max(1, CPU_COUNT - 2))

TEST_ALL_SAMPLE_FRAC = 1.0

Q_IDX_050: Optional[int] = None
Q_IDX_020: Optional[int] = None
FD_EPS = 1e-4
NUM_CLUSTERS: Optional[int] = None


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0, verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = np.inf
        self.best_state = None
        self.early_stop = False

    def step(self, current_loss, model):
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

    def restore_best_weights(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def safe_read_excel(path: str, sheet_name: str) -> pd.DataFrame:
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except Exception as e:
        raise RuntimeError(f"Failed to read {sheet_name} from {path}: {e}")


def prepare_train_and_mean(train_file: str, sheet_data: str, sheet_mean: str):
    df = safe_read_excel(train_file, sheet_name=sheet_data)
    if 'SOH' not in df.columns or 'cluster' not in df.columns:
        raise KeyError("Train dataset must contain 'SOH' and 'cluster' columns.")
    y = pd.to_numeric(df['SOH'], errors='coerce').to_numpy(dtype=float)
    excluded = {'SOH', 'cluster'}
    tab_cols = [c for c in df.columns if c not in excluded]
    X_tab = df[tab_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    col_medians = np.nanmedian(X_tab, axis=0)
    inds = np.where(~np.isfinite(X_tab))
    if inds[0].size > 0:
        X_tab[inds] = np.take(col_medians, inds[1])
    mean_df = safe_read_excel(train_file, sheet_name=sheet_mean)
    mean_map = {}
    for col in mean_df.columns:
        arr = pd.to_numeric(mean_df[col], errors='coerce').to_numpy(dtype=float)
        if np.all(~np.isfinite(arr)):
            continue
        finite_mask = np.isfinite(arr)
        if finite_mask.any():
            last = np.where(finite_mask)[0].max() + 1
            arr = arr[:last]
        key = str(col)
        mean_map[key] = arr
        try:
            ik = int(col)
            mean_map[str(ik)] = arr
        except Exception:
            pass
    clusters = df['cluster'].to_numpy()
    N = len(clusters)
    mean_lengths = [arr.shape[0] for arr in mean_map.values()] if mean_map else [0]
    max_len = int(max(mean_lengths)) if mean_lengths else 0
    if max_len <= 0:
        raise RuntimeError("No mean curves found in 'mean' sheet.")
    def resample_to_len(arr, L_out):
        if arr is None or arr.size == 0:
            return np.zeros(L_out, dtype=float)
        if arr.size == L_out:
            return arr.astype(float)
        orig_x = np.arange(arr.shape[0])
        new_x = np.linspace(0.0, arr.shape[0] - 1.0, num=L_out)
        out = np.interp(new_x, orig_x, arr)
        return out.astype(float)
    mean_map_resampled = {k: resample_to_len(v, max_len) for k, v in mean_map.items()}
    fallback_key = '0' if '0' in mean_map_resampled else next(iter(mean_map_resampled.keys()))
    curves = np.zeros((N, max_len), dtype=float)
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
        print(f"Warning: {len(y)-mask.sum()} samples with invalid SOH dropped.")
    X_tab = X_tab[mask]
    curves = curves[mask]
    y = y[mask]
    clusters = clusters[mask]
    return X_tab, curves, y, tab_cols, mean_map_resampled, max_len, col_medians, clusters


def load_sample_test_all(test_all_file: str, sheet: str, sample_frac: float, tab_cols: List[str],
                         mean_map_resampled: Dict[str, np.ndarray], col_medians: np.ndarray, max_len: int, seed: int):
    if not os.path.exists(test_all_file):
        print("Test all file not found:", test_all_file)
        return np.empty((0, len(tab_cols))), np.empty((0, max_len)), np.empty((0,)), [], np.array([])
    df = safe_read_excel(test_all_file, sheet_name=sheet)
    if df.shape[0] == 0:
        return np.empty((0, len(tab_cols))), np.empty((0, max_len)), np.empty((0,)), [], np.array([])
    df_s = df.sample(frac=sample_frac, random_state=seed).reset_index(drop=True)
    if 'SOH' not in df_s.columns or 'cluster' not in df_s.columns:
        raise KeyError("Test-all sheet must contain 'SOH' and 'cluster' columns.")
    y_add = pd.to_numeric(df_s['SOH'], errors='coerce').to_numpy(dtype=float)
    X_add = np.zeros((len(df_s), len(tab_cols)), dtype=float)
    for i, c in enumerate(tab_cols):
        if c in df_s.columns:
            colvals = pd.to_numeric(df_s[c], errors='coerce').to_numpy(dtype=float)
            nan_mask = ~np.isfinite(colvals)
            if nan_mask.any():
                colvals[nan_mask] = col_medians[i]
            X_add[:, i] = colvals
        else:
            X_add[:, i] = col_medians[i]
    clusters = df_s['cluster'].to_numpy()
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
    def __init__(self, X_tab: np.ndarray, clusters: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X_tab.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))
        self.clusters = torch.from_numpy(clusters.astype(np.int64)) if len(clusters)>0 else torch.zeros((self.X.shape[0],), dtype=torch.int64)
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return {'x': self.X[idx], 'y': self.y[idx], 'cluster': int(self.clusters[idx].item())}


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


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


class ProposedModel(nn.Module):
    def __init__(self, tab_dim: int, cluster_emb_dim: int, num_clusters: int, hidden_sizes: List[int], dropout: float,
                 trans_n_layers: int = 3, trans_n_heads: int = 4, trans_d_model: int = 128, trans_dim_feedforward: int = 512, trans_dropout: float = 0.1):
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
            if chosen is None:
                chosen = 2
            trans_n_heads = chosen
        encoder_layer = nn.TransformerEncoderLayer(d_model=trans_d_model, nhead=trans_n_heads, dim_feedforward=trans_dim_feedforward, dropout=trans_dropout, batch_first=True)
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
        nn.init.kaiming_uniform_(self.cnn.weight, nonlinearity='relu')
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
        x_proj = x_conv.permute(0,2,1).contiguous()
        x_proj = x_proj + self.pos_emb[:, :td, :].to(x_proj.device)
        trans_out = self.transformer(x_proj)
        tab_emb = trans_out.mean(dim=1)
        return tab_emb

    def forward(self, x_tab, cluster_ids):
        tab_emb = self.get_tab_emb(x_tab)
        cl_emb = self.cluster_emb(cluster_ids)
        x = torch.cat([tab_emb, cl_emb], dim=1)
        out = self.net(x)
        return out.squeeze(1)


def compute_metrics(preds: np.ndarray, targets: np.ndarray):
    mask = np.isfinite(preds) & np.isfinite(targets)
    if mask.sum() == 0:
        return {'mse': np.nan, 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan}
    a = preds[mask]; b = targets[mask]
    mse = mean_squared_error(b, a)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(b, a)
    r2 = r2_score(b, a)
    return {'mse': float(mse), 'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2)}


def ramp_up_coeff(epoch: int, num_epochs: int):
    p = float(epoch) / float(max(1, num_epochs))
    coeff = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
    return float(coeff)


def get_autocast_and_scaler(use_amp_flag: bool):
    if not use_amp_flag:
        return lambda: nullcontext(), None

    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast') and hasattr(torch.amp, 'GradScaler'):
        device_type = 'cuda' if (device.type == 'cuda') else 'cpu'
        def autocast_ctx():
            return torch.amp.autocast(device_type=device_type, enabled=True)
        try:
            scaler = torch.amp.GradScaler(device_type=device_type)
        except Exception:
            try:
                scaler = torch.amp.GradScaler()
            except Exception:
                scaler = None
        return autocast_ctx, scaler

    if hasattr(torch.cuda, 'amp'):
        if device.type == 'cuda':
            def autocast_ctx():
                return torch.cuda.amp.autocast(enabled=True)
            try:
                scaler = torch.cuda.amp.GradScaler(enabled=True)
            except Exception:
                scaler = None
            return autocast_ctx, scaler
        else:
            return lambda: nullcontext(), None

    return lambda: nullcontext(), None


CLIP_GRAD_NORM = 1.0


def make_dataloader(dataset, batch_size=64, shuffle=False):
    num_workers = N_WORKERS
    persistent = (num_workers > 0) and (not IS_WINDOWS)
    pin_memory = (device.type == 'cuda') and (not IS_WINDOWS)
    def _worker_init_fn(worker_id):
        seed = RANDOM_SEED + worker_id
        np.random.seed(seed)
        random.seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=pin_memory, persistent_workers=persistent,
                      worker_init_fn=_worker_init_fn if num_workers>0 else None)


def safe_iterate_dataloader(loader, fallback_to_zero_workers=True):
    try:
        for batch in loader:
            yield batch
    except RuntimeError as e:
        msg = str(e).lower()
        if fallback_to_zero_workers and ('worker' in msg or 'multiprocessing' in msg or 'exit' in msg):
            ds = loader.dataset
            params = {
                'batch_size': loader.batch_size,
                'shuffle': False
            }
            print("[Warning] DataLoader worker failed, retrying with num_workers=0 ...")
            fallback_loader = DataLoader(ds, batch_size=params['batch_size'], shuffle=False, num_workers=0, pin_memory=False)
            for batch in fallback_loader:
                yield batch
        else:
            raise


def train_epoch_dann(model, domain_clf, optimizer, criterion_reg, source_loader, target_loader_iter, device,
                     phys_lambda_base: float = 0.0, q_idx_050: Optional[int] = None, q_idx_020: Optional[int] = None,
                     domain_lambda_base: float = 1.0, grl_lambda_base: float = 1.0,
                     epoch: int = 1, num_epochs: int = 40, use_amp: bool = True):
    model.train()
    domain_clf.train()
    tot = 0.0
    steps = 0
    coeff = ramp_up_coeff(epoch, num_epochs)
    grl_lambda = grl_lambda_base * coeff
    phys_lambda = phys_lambda_base * coeff
    grl = GradientReversalLayer(lambda_=grl_lambda)

    use_amp_effective = (use_amp and (device.type == 'cuda'))
    autocast_ctx_factory, scaler = get_autocast_and_scaler(use_amp_effective)

    ce_none = nn.CrossEntropyLoss(reduction='none')
    params_for_clip = list(model.parameters()) + list(domain_clf.parameters())

    for batch_src in safe_iterate_dataloader(source_loader):
        try:
            batch_t = next(target_loader_iter)
        except StopIteration:
            target_loader_iter = cycle(target_loader_iter)
            batch_t = next(target_loader_iter)
        x_s = batch_src['x'].to(device, non_blocking=True)
        y_s = batch_src['y'].to(device, non_blocking=True)
        c_s = batch_src['cluster'].to(device, non_blocking=True) if not isinstance(batch_src['cluster'], int) else torch.tensor(batch_src['cluster'], dtype=torch.long, device=device)

        x_t = batch_t['x'].to(device, non_blocking=True)
        c_t = batch_t['cluster'].to(device, non_blocking=True) if not isinstance(batch_t['cluster'], int) else torch.tensor(batch_t['cluster'], dtype=torch.long, device=device)

        optimizer.zero_grad()
        with autocast_ctx_factory():
            preds_s = model(x_s, c_s)
            reg_loss = criterion_reg(preds_s, y_s)
            total_loss = reg_loss

            if phys_lambda and (q_idx_050 is not None) and (q_idx_020 is not None):
                eps = FD_EPS
                x_q050_plus = x_s.clone(); x_q050_minus = x_s.clone()
                x_q050_plus[:, q_idx_050] += eps
                x_q050_minus[:, q_idx_050] -= eps
                pred_q050_plus = model(x_q050_plus, c_s)
                pred_q050_minus = model(x_q050_minus, c_s)
                d_dQ050 = (pred_q050_plus - pred_q050_minus) / (2.0 * eps)

                x_q020_plus = x_s.clone(); x_q020_minus = x_s.clone()
                x_q020_plus[:, q_idx_020] += eps
                x_q020_minus[:, q_idx_020] -= eps
                pred_q020_plus = model(x_q020_plus, c_s)
                pred_q020_minus = model(x_q020_minus, c_s)
                d_dQ020 = (pred_q020_plus - pred_q020_minus) / (2.0 * eps)

                deriv = d_dQ050 - d_dQ020
                phys_pen = F.relu(-deriv)
                phys_loss = phys_pen.mean() * float(phys_lambda)
                total_loss = total_loss + phys_loss

            z_s = model.get_tab_emb(x_s)
            z_t = model.get_tab_emb(x_t)
            z_s_rev = grl(z_s)
            z_t_rev = grl(z_t)
            logits_s = domain_clf(z_s_rev)
            logits_t = domain_clf(z_t_rev)

            labels_s = torch.zeros(logits_s.size(0), dtype=torch.long, device=device)
            labels_t = torch.ones(logits_t.size(0), dtype=torch.long, device=device)
            loss_s_per = ce_none(logits_s, labels_s)
            loss_t_per = ce_none(logits_t, labels_t)
            mean_s = loss_s_per.mean()
            mean_t = loss_t_per.mean()
            domain_loss = 0.5 * (mean_s + mean_t)

            eps_small = 1e-8
            with torch.no_grad():
                reg_mag = reg_loss.detach()
                dom_mag = domain_loss.detach()
                adapt_ratio = (reg_mag / (dom_mag + eps_small)).clamp(0.1, 10.0)
                domain_lambda_adapt = float(domain_lambda_base) * float(adapt_ratio.cpu().item())
            total_loss = total_loss + domain_lambda_adapt * domain_loss

        if scaler is not None:
            try:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params_for_clip, max_norm=CLIP_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            except Exception:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(params_for_clip, max_norm=CLIP_GRAD_NORM)
                optimizer.step()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params_for_clip, max_norm=CLIP_GRAD_NORM)
            optimizer.step()

        tot += float(total_loss.item()) * x_s.size(0)
        steps += 1

    return tot / max(1, len(source_loader.dataset))


def eval_epoch(model, criterion, loader, device):
    model.eval()
    tot = 0.0
    preds_list = []
    yt_list = []
    with torch.no_grad():
        for batch in safe_iterate_dataloader(loader):
            x = batch['x'].to(device, non_blocking=True)
            y = batch['y'].to(device, non_blocking=True)
            cluster = batch['cluster'].to(device, non_blocking=True) if not isinstance(batch['cluster'], int) else torch.tensor(batch['cluster'], dtype=torch.long, device=device)
            preds = model(x, cluster)
            loss = criterion(preds, y)
            tot += loss.item() * x.size(0)
            preds_list.append(preds.detach().cpu().numpy())
            yt_list.append(y.detach().cpu().numpy())
    if preds_list:
        preds = np.concatenate(preds_list, axis=0)
        yts = np.concatenate(yt_list, axis=0)
        if np.nanstd(preds) < 1e-6:
            print("[Warning] eval predictions have extremely low standard deviation (near-constant output). Check model collapse or learning config.")
    else:
        preds = np.array([])
        yts = np.array([])
    metrics = compute_metrics(preds, yts)
    return tot / max(1, len(loader.dataset)), metrics, preds, yts


def predict_array(model, X_arr, clusters_arr, batch_size=64):
    model.eval()
    ds = SOHDataset(X_arr, clusters_arr, np.zeros((X_arr.shape[0],)))
    loader = make_dataloader(ds, batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        try:
            for batch in loader:
                x = batch['x'].to(device, non_blocking=True)
                cluster = batch['cluster'].to(device, non_blocking=True) if not isinstance(batch['cluster'], int) else torch.tensor(batch['cluster'], dtype=torch.long, device=device)
                out = model(x, cluster)
                preds.append(out.detach().cpu().numpy())
        except RuntimeError as e:
            msg = str(e).lower()
            if 'worker' in msg or 'exit' in msg or 'multiprocessing' in msg:
                print("[Warning] predict_array worker failure detected — retrying with num_workers=0")
                loader_fb = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
                for batch in loader_fb:
                    x = batch['x'].to(device, non_blocking=True)
                    cluster = batch['cluster'].to(device, non_blocking=True) if not isinstance(batch['cluster'], int) else torch.tensor(batch['cluster'], dtype=torch.long, device=device)
                    out = model(x, cluster)
                    preds.append(out.detach().cpu().numpy())
            else:
                raise
    if preds:
        return np.concatenate(preds, axis=0)
    else:
        return np.array([])


def choose_even_head_divisor(d_model: int, allowed_candidates: List[int]) -> int:
    candidates = [h for h in allowed_candidates if (d_model % h == 0) and (h % 2 == 0)]
    if candidates:
        return max(candidates)
    for candidate in [16, 8, 4, 2]:
        if candidate <= d_model and (d_model % candidate == 0):
            return candidate
    return 2


def build_model_from_params(tab_dim: int, params: Dict[str, Any]) -> nn.Module:
    emb_dim = int(params.get('emb_dim', 32))
    trans_n_layers = int(params.get('trans_n_layers', 3))
    trans_d_model = int(params.get('trans_d_model', max(64, emb_dim)))
    trans_dim_feedforward = int(params.get('trans_dim_feedforward', max(256, trans_d_model*2)))
    trans_dropout = float(params.get('trans_dropout', 0.1))

    requested_heads = int(params.get('trans_n_heads', 4))
    allowed_heads = [h for h in [16, 8, 4, 2] if h <= trans_d_model]
    if requested_heads not in allowed_heads or (trans_d_model % requested_heads != 0):
        chosen_heads = choose_even_head_divisor(trans_d_model, allowed_heads)
        trans_n_heads = chosen_heads
    else:
        trans_n_heads = requested_heads

    cluster_emb_dim = int(params.get('cluster_emb_dim', 16))

    n_dense = int(params.get('n_dense', 2))
    dense_units = [int(params.get(f'dense_{i}', 256)) for i in range(n_dense)]
    dropout = float(params.get('dropout', 0.2))

    global NUM_CLUSTERS
    if NUM_CLUSTERS is None:
        raise RuntimeError("NUM_CLUSTERS must be set before building model")

    model = ProposedModel(tab_dim, cluster_emb_dim=cluster_emb_dim, num_clusters=NUM_CLUSTERS, hidden_sizes=dense_units, dropout=dropout,
                          trans_n_layers=trans_n_layers, trans_n_heads=trans_n_heads, trans_d_model=trans_d_model,
                          trans_dim_feedforward=trans_dim_feedforward, trans_dropout=trans_dropout)
    return model


TRIAL_RECORDS: List[Dict[str, Any]] = []


def run_training_with_params_and_pruning(params: Dict[str, Any],
                                         X_train_scaled, clusters_train, y_train,
                                         X_val_scaled, clusters_val, y_val,
                                         X_test_scaled, clusters_test, y_test,
                                         X_target_scaled, clusters_target, y_target,
                                         tab_dim: int,
                                         trial: optuna.trial.Trial,
                                         num_epochs:int = NUM_EPOCHS_SEARCH,
                                         patience:int = PATIENCE_SEARCH,
                                         lr_step_patience:int = LR_STEP_PATIENCE_SEARCH,
                                         verbose: bool = False):
    model = build_model_from_params(tab_dim, params)
    domain_clf = DomainClassifier(in_dim=int(params.get('trans_d_model', 128)), hidden=params.get('domain_hidden', [128,64]))
    model.to(device); domain_clf.to(device)

    try:
        mean_y = float(np.nanmean(y_train))
        if hasattr(model.net, '__len__') and isinstance(model.net[-1], nn.Linear):
            with torch.no_grad():
                model.net[-1].bias.fill_(mean_y)
    except Exception:
        pass

    bs = int(params.get('batch_size', 64))
    train_loader = make_dataloader(SOHDataset(X_train_scaled, clusters_train, y_train), batch_size=bs, shuffle=True)
    val_loader = make_dataloader(SOHDataset(X_val_scaled, clusters_val, y_val), batch_size=bs, shuffle=False)
    test_loader = make_dataloader(SOHDataset(X_test_scaled, clusters_test, y_test), batch_size=bs, shuffle=False)
    target_loader = make_dataloader(SOHDataset(X_target_scaled, clusters_target, y_target), batch_size=bs, shuffle=True)

    lr = float(params.get('lr', 1e-3))
    wd = float(params.get('weight_decay', 1e-5))
    optimizer = torch.optim.Adam(list(model.parameters()) + list(domain_clf.parameters()), lr=lr, weight_decay=wd)
    criterion_reg = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=lr_step_patience)

    best_val_rmse = np.inf
    best_state = None
    best_domain_state = None
    epochs_no_improve = 0

    phys_lambda_base = float(params.get('phys_lambda', 0.0))
    domain_lambda_base = float(params.get('domain_lambda', 1.0))
    grl_lambda_base = float(params.get('grl_lambda', 1.0))
    global Q_IDX_050, Q_IDX_020
    q_idx_050 = Q_IDX_050
    q_idx_020 = Q_IDX_020

    target_iter = cycle(iter(target_loader))

    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch_dann(model, domain_clf, optimizer, criterion_reg, train_loader, target_iter, device,
                                      phys_lambda_base=phys_lambda_base, q_idx_050=q_idx_050, q_idx_020=q_idx_020,
                                      domain_lambda_base=domain_lambda_base, grl_lambda_base=grl_lambda_base,
                                      epoch=epoch, num_epochs=num_epochs, use_amp=True)
        val_loss, val_metrics, _, _ = eval_epoch(model, criterion_reg, val_loader, device)
        val_rmse = float(val_metrics.get('rmse', np.nan))
        try:
            scheduler.step(val_rmse)
        except Exception:
            scheduler.step(val_loss)

        trial.report(val_rmse, epoch)
        if trial.should_prune():
            if best_state is not None:
                tid = trial.number
                try:
                    torch.save({'model_state_dict': best_state, 'domain_state_dict': best_domain_state, 'params': params},
                               os.path.join(TRIALS_DIR, f"trial_{tid}_pruned_best_state.pt"))
                except Exception:
                    pass
            raise optuna.TrialPruned()

        if verbose and (epoch % 10 == 0):
            print(f"trial {trial.number} epoch {epoch}: train_loss={train_loss:.6f} val_rmse={val_rmse:.6f}")

        if val_rmse < best_val_rmse - 1e-9:
            best_val_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_domain_state = {k: v.cpu().clone() for k, v in domain_clf.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        domain_clf.load_state_dict(best_domain_state)

    test_loss, test_metrics, test_preds, test_y = eval_epoch(model, criterion_reg, test_loader, device)
    train_preds = predict_array(model, X_train_scaled, clusters_train, batch_size=bs)
    train_metrics = compute_metrics(train_preds, y_train)

    test_target_preds = predict_array(model, X_target_scaled, clusters_target, batch_size=bs)
    test_target_metrics = compute_metrics(test_target_preds, y_target)

    res = {
        'test_metrics': test_metrics,
        'train_metrics': train_metrics,
        'test_preds': test_preds,
        'test_y': test_y,
        'test_target_metrics': test_target_metrics,
        'test_target_preds': test_target_preds,
        'model_state_dict': {k: v.cpu().clone() for k, v in model.state_dict().items()},
        'domain_state_dict': {k: v.cpu().clone() for k, v in domain_clf.state_dict().items()}
    }
    return res


def objective(trial: optuna.trial.Trial,
              X_train_scaled_full, clusters_train_full, y_train_full,
              X_val_scaled_full, clusters_val_full, y_val_full,
              X_test_scaled, clusters_test, y_test,
              X_target_scaled_full, clusters_target_full, y_target_full,
              tab_dim: int, trial_idx: int):
    params = {}
    n_dense = trial.suggest_int('n_dense', 1, 4)
    params['n_dense'] = n_dense
    for i in range(n_dense):
        params[f'dense_{i}'] = trial.suggest_categorical(f'dense_{i}', [128, 256, 512, 1024])
    params['dropout'] = trial.suggest_float('dropout', 0.0, 0.3, step=0.05)
    trans_d_model = trial.suggest_categorical('trans_d_model', [64, 128, 192, 256])
    params['trans_d_model'] = trans_d_model
    candidate_heads = [h for h in [16, 8, 4, 2] if h <= trans_d_model]
    if not candidate_heads:
        candidate_heads = [2]
    params['trans_n_heads'] = trial.suggest_categorical('trans_n_heads', candidate_heads)
    params['trans_n_layers'] = trial.suggest_int('trans_n_layers', 1, 6)
    params['trans_dim_feedforward'] = trial.suggest_categorical('trans_dim_feedforward', [256, 512, 1024])
    params['trans_dropout'] = trial.suggest_float('trans_dropout', 0.0, 0.3, step=0.05)

    params['lr'] = trial.suggest_float('lr', 1e-5, 5e-4, log=True)
    params['weight_decay'] = trial.suggest_float('weight_decay', 1e-8, 1e-4, log=True)
    params['batch_size'] = trial.suggest_categorical('batch_size', [16, 32, 64])
    params['phys_lambda'] = trial.suggest_float('phys_lambda', 0.0, 20.0, step=0.1)
    params['cluster_emb_dim'] = trial.suggest_categorical('cluster_emb_dim', [8, 16, 32])

    params['domain_lambda'] = trial.suggest_float('domain_lambda', 0.0, 2.0, step=0.25)
    params['grl_lambda'] = trial.suggest_float('grl_lambda', 0.0, 2.0, step=0.25)
    params['domain_h1'] = trial.suggest_categorical('domain_h1', [32, 64, 128])
    params['domain_h2'] = trial.suggest_categorical('domain_h2', [16, 32, 64])
    params['domain_hidden'] = [params['domain_h1'], params['domain_h2']]

    n_total = X_train_scaled_full.shape[0]
    subset_n = max(1, int(n_total * SUBSET_OF_TRAIN_FRAC))
    rng = np.random.default_rng(RANDOM_SEED + trial.number)
    subset_idx = rng.choice(n_total, size=subset_n, replace=False)

    X_train_scaled = X_train_scaled_full[subset_idx]
    clusters_train = clusters_train_full[subset_idx]
    y_train = y_train_full[subset_idx]

    X_val_scaled = X_val_scaled_full
    clusters_val = clusters_val_full
    y_val = y_val_full

    X_target_scaled = X_target_scaled_full
    clusters_target = clusters_target_full
    y_target = y_target_full

    set_seed(RANDOM_SEED + trial_idx)
    try:
        res = run_training_with_params_and_pruning(params,
                                   X_train_scaled, clusters_train, y_train,
                                   X_val_scaled, clusters_val, y_val,
                                   X_test_scaled, clusters_test, y_test,
                                   X_target_scaled, clusters_target, y_target,
                                   tab_dim, trial,
                                   num_epochs=NUM_EPOCHS_SEARCH,
                                   patience=PATIENCE_SEARCH,
                                   lr_step_patience=LR_STEP_PATIENCE_SEARCH,
                                   verbose=False)
    except optuna.TrialPruned:
        rec = {'trial': trial.number, 'pruned': True, 'test_rmse': np.nan}
        for k, v in params.items():
            try:
                rec[k] = v
            except Exception:
                rec[k] = str(v)
        TRIAL_RECORDS.append(rec)
        raise

    test_rmse = res['test_metrics']['rmse']
    trial_record = {'trial': trial.number, 'test_rmse': test_rmse, 'pruned': False}
    for k, v in params.items():
        try:
            trial_record[k] = v
        except Exception:
            trial_record[k] = str(v)
    TRIAL_RECORDS.append(trial_record)

    tid = trial.number
    try:
        torch.save({'model_state_dict': res['model_state_dict'], 'domain_state_dict': res['domain_state_dict'], 'params': params},
                   os.path.join(TRIALS_DIR, f"trial_{tid}_state.pt"))
    except Exception:
        pass

    del res
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(test_rmse)


def train_proposed(output_dir, epochs, selected_device, smoke_test=False, use_optuna=False):
    global device, USE_OPTUNA, OUTPUT_DIR, TRIALS_DIR
    global OPTUNA_SUMMARY_CSV, BEST_PARAMS_JSON, BEST_MODEL_PTH, FINAL_METRICS_XLSX
    global optuna
    device = selected_device
    USE_OPTUNA = use_optuna
    OUTPUT_DIR = str(output_dir)
    OPTUNA_SUMMARY_CSV = os.path.join(OUTPUT_DIR, "optuna_trials_summary.csv")
    BEST_PARAMS_JSON = os.path.join(OUTPUT_DIR, "optuna_best_params.json")
    BEST_MODEL_PTH = os.path.join(OUTPUT_DIR, "best_model_proposed_model.pth")
    FINAL_METRICS_XLSX = os.path.join(OUTPUT_DIR, "final_metrics_proposed_model.xlsx")
    TRIALS_DIR = os.path.join(OUTPUT_DIR, "trials")
    TRIAL_RECORDS.clear()
    if USE_OPTUNA:
        import optuna
        from optuna.pruners import MedianPruner
        from optuna.samplers import TPESampler
        os.makedirs(TRIALS_DIR, exist_ok=True)
    if not smoke_test:
        output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(8, CPU_COUNT // 2)))
    set_seed(RANDOM_SEED)

    X_tab_all, curves_all, y_all, tab_cols, mean_map_resampled, max_len, col_medians, clusters_all_raw = prepare_train_and_mean(TRAIN_FILE, SHEET_DATA, SHEET_MEAN)
    print("Loaded train dataset:", X_tab_all.shape, "curves shape:", curves_all.shape)

    global Q_IDX_050, Q_IDX_020, NUM_CLUSTERS
    try:
        Q_IDX_050 = tab_cols.index('Q_0.50')
        Q_IDX_020 = tab_cols.index('Q_0.20')
    except ValueError:
        raise RuntimeError("Required feature columns 'Q_0.50' and/or 'Q_0.20' not found in training features (tab_cols).")
    print(f"Found Q indices: Q_0.50 -> {Q_IDX_050}, Q_0.20 -> {Q_IDX_020}")

    unique_clusters = np.unique(clusters_all_raw)
    cluster_map = {int(v): i for i, v in enumerate(sorted(unique_clusters))}
    clusters_all = np.array([cluster_map[int(v)] for v in clusters_all_raw], dtype=np.int64)
    NUM_CLUSTERS = int(len(unique_clusters))
    print(f"Detected {NUM_CLUSTERS} unique clusters; mapping applied.")

    X_train_full, X_test_orig, curves_train_full, curves_test_orig, y_train_full, y_test_orig, clusters_train_full_raw, clusters_test_orig_raw = train_test_split(
        X_tab_all, curves_all, y_all, clusters_all, test_size=TEST_SIZE, random_state=RANDOM_SEED, shuffle=True
    )
    print(f"Train_full / Test_orig sizes: {len(y_train_full)} / {len(y_test_orig)}")

    X_train, X_val, curves_train, curves_val, y_train, y_val, clusters_train, clusters_val = train_test_split(
        X_train_full, curves_train_full, y_train_full, clusters_train_full_raw, test_size=VALID_FRAC_OF_TRAIN, random_state=RANDOM_SEED, shuffle=True
    )
    print(f"Train/Val sizes inside trials: {len(y_train)} / {len(y_val)}")

    X_add, curves_add, y_add, idxs, clusters_add_raw = load_sample_test_all(TEST_ALL_FILE, TEST_ALL_SHEET, TEST_ALL_SAMPLE_FRAC, tab_cols,
                                                          mean_map_resampled, col_medians, max_len, RANDOM_SEED)
    clusters_add = np.array([cluster_map.get(int(v), 0) for v in clusters_add_raw], dtype=np.int64) if len(clusters_add_raw) > 0 else np.array([], dtype=np.int64)
    if len(X_add) == 0:
        raise ValueError("Domain-adversarial training requires target input rows.")
    print("Loaded target domain (test_all):", X_add.shape[0])

    scaler = StandardScaler()
    X_train_full_scaled = scaler.fit_transform(X_train_full)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_orig_scaled = scaler.transform(X_test_orig)
    X_add_scaled = scaler.transform(X_add) if X_add.shape[0] > 0 else np.empty((0, X_train_full_scaled.shape[1]))

    if not smoke_test:
        joblib.dump({'scaler': scaler, 'mean_map_resampled': mean_map_resampled, 'tab_cols': tab_cols, 'cluster_map': cluster_map},
                    os.path.join(OUTPUT_DIR, 'scalers_and_map.joblib'))

    if USE_OPTUNA:
        sampler = TPESampler(seed=RANDOM_SEED)
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=3)
        study = optuna.create_study(direction='minimize', sampler=sampler, pruner=pruner)
        print(f"Starting Proposed Model study with {N_TRIALS} trials (subset_of_train_frac={SUBSET_OF_TRAIN_FRAC}, reduced epochs={NUM_EPOCHS_SEARCH})...")
        def _objective(trial):
            return objective(trial,
                             X_train_scaled, clusters_train, y_train,
                             X_val_scaled, clusters_val, y_val,
                             X_test_orig_scaled, clusters_test_orig_raw, y_test_orig,
                             X_add_scaled, clusters_add, y_add,
                             tab_dim=X_train_scaled.shape[1], trial_idx=trial.number)
        study.optimize(_objective, n_trials=N_TRIALS)

        print("Proposed Model study finished. Best trial:", study.best_trial.number, "value (test_orig_rmse):", study.best_value)
        best_params = study.best_trial.params
        with open(BEST_PARAMS_JSON, 'w') as f:
            json.dump(best_params, f, indent=2)
        print("Saved best params to", BEST_PARAMS_JSON)
    else:
        print("Optuna is disabled. Using fixed Proposed Model hyperparameters.")
        best_params = {
            "n_dense": 1,
            "dense_0": 128,
            "dropout": 0.0,
            "trans_d_model": 128,
            "trans_n_heads": 16,
            "trans_n_layers": 6,
            "trans_dim_feedforward": 512,
            "trans_dropout": 0.0,
            "lr": 0.00043337311542033667,
            "weight_decay": 6.007656980655718e-07,
            "batch_size": 16,
            "phys_lambda": 5.5,
            "cluster_emb_dim": 16,
            "domain_lambda": 0.75,
            "grl_lambda": 1.0,
            "domain_h1": 128,
            "domain_h2": 64,
            "domain_hidden": [64, 32]
        }
        if not smoke_test:
            with open(BEST_PARAMS_JSON, 'w') as f:
                json.dump(best_params, f, indent=2)
            print("Saved fixed params to", BEST_PARAMS_JSON)

    if len(TRIAL_RECORDS) > 0:
        df_trials = pd.DataFrame(TRIAL_RECORDS)
        param_cols = [c for c in df_trials.columns if c not in ('trial','pruned','test_rmse')]
        param_cols_sorted = sorted(param_cols)
        cols = ['trial','pruned','test_rmse'] + param_cols_sorted
        df_trials = df_trials.reindex(columns=cols)
        df_trials.to_csv(OPTUNA_SUMMARY_CSV, index=False)
        print("Saved trials summary to", OPTUNA_SUMMARY_CSV)
    else:
        print("No trial records collected; no summary CSV produced.")

    params_final = {}
    params_final.update(best_params)
    params_final['n_dense'] = int(params_final.get('n_dense', 2))
    params_final['batch_size'] = int(params_final.get('batch_size', 32))
    params_final['dropout'] = float(params_final.get('dropout', 0.0))
    params_final['lr'] = float(params_final.get('lr', 1.2256e-4))
    params_final['weight_decay'] = float(params_final.get('weight_decay', 3.02e-6))
    params_final['phys_lambda'] = float(params_final.get('phys_lambda', 11.0))
    params_final['trans_n_layers'] = int(params_final.get('trans_n_layers', 5))
    params_final['trans_n_heads'] = int(params_final.get('trans_n_heads', 4))
    params_final['trans_d_model'] = int(params_final.get('trans_d_model', 128))
    params_final['trans_dim_feedforward'] = int(params_final.get('trans_dim_feedforward', 512))
    params_final['trans_dropout'] = float(params_final.get('trans_dropout', 0.0))
    params_final['cluster_emb_dim'] = int(params_final.get('cluster_emb_dim', 32))
    params_final['domain_lambda'] = float(params_final.get('domain_lambda', 1.0)) if 'domain_lambda' in params_final else 1.0
    params_final['grl_lambda'] = float(params_final.get('grl_lambda', 1.0)) if 'grl_lambda' in params_final else 1.0
    params_final['domain_hidden'] = params_final.get('domain_hidden', [64,32])
    for i in range(params_final['n_dense']):
        params_final.setdefault(f'dense_{i}', int(params_final.get(f'dense_{i}', 256)))

    if VALID_FRAC_OF_TRAIN and VALID_FRAC_OF_TRAIN > 0.0:
        X_final_train, X_final_val, y_final_train, y_final_val, clusters_final_train, clusters_final_val = train_test_split(
            X_train_full_scaled, y_train_full, clusters_train_full_raw, test_size=VALID_FRAC_OF_TRAIN, random_state=RANDOM_SEED, shuffle=True
        )
    else:
        X_final_train, X_final_val, y_final_train, y_final_val, clusters_final_train, clusters_final_val = X_train_full_scaled, X_train_full_scaled, y_train_full, y_train_full, clusters_train_full_raw, clusters_train_full_raw

    model_final = build_model_from_params(X_final_train.shape[1], params_final)
    domain_clf_final = DomainClassifier(in_dim=params_final['trans_d_model'], hidden=params_final['domain_hidden'])
    model_final.to(device); domain_clf_final.to(device)
    bs_final = params_final['batch_size']

    try:
        mean_y = float(np.nanmean(y_final_train))
        if hasattr(model_final.net, '__len__') and isinstance(model_final.net[-1], nn.Linear):
            with torch.no_grad():
                model_final.net[-1].bias.fill_(mean_y)
    except Exception:
        pass

    train_loader_final = make_dataloader(SOHDataset(X_final_train, clusters_final_train, y_final_train), batch_size=bs_final, shuffle=True)
    val_loader_final = make_dataloader(SOHDataset(X_final_val, clusters_final_val, y_final_val), batch_size=bs_final, shuffle=False)
    test_loader_final_orig = make_dataloader(SOHDataset(X_test_orig_scaled, clusters_test_orig_raw, y_test_orig), batch_size=bs_final, shuffle=False)
    test_loader_final_target = make_dataloader(SOHDataset(X_add_scaled, clusters_add, y_add), batch_size=bs_final, shuffle=False) if X_add_scaled.shape[0] > 0 else None

    optimizer_final = torch.optim.Adam(list(model_final.parameters()) + list(domain_clf_final.parameters()), lr=params_final['lr'], weight_decay=params_final['weight_decay'])
    criterion = nn.MSELoss()
    if smoke_test:
        # Run a full-strength update on one source/target batch. FP32 prevents AMP
        # overflow skips from hiding whether the model actually updated.
        source = make_dataloader(SOHDataset(X_final_train[:bs_final],
                                 clusters_final_train[:bs_final], y_final_train[:bs_final]), bs_final)
        target = make_dataloader(SOHDataset(X_add_scaled[:bs_final], clusters_add[:bs_final],
                                 y_add[:bs_final]), bs_final)
        head_before = model_final.net[-1].weight.detach().clone()
        domain_head = next(domain_clf_final.parameters())
        domain_before = domain_head.detach().clone()
        loss = train_epoch_dann(
            model_final, domain_clf_final, optimizer_final, criterion, source, iter(target), device,
            phys_lambda_base=params_final["phys_lambda"], q_idx_050=Q_IDX_050, q_idx_020=Q_IDX_020,
            domain_lambda_base=params_final["domain_lambda"], grl_lambda_base=params_final["grl_lambda"],
            epoch=1, num_epochs=1, use_amp=False,
        )
        val = make_dataloader(SOHDataset(X_final_val[:64], clusters_final_val[:64], y_final_val[:64]), bs_final)
        _, metrics, _, _ = eval_epoch(model_final, criterion, val, device)
        if not np.isfinite([loss, metrics["rmse"]]).all():
            raise FloatingPointError("Non-finite proposed model loss or validation RMSE.")
        if (torch.equal(head_before, model_final.net[-1].weight)
                or torch.equal(domain_before, domain_head)):
            raise RuntimeError("Expected regression and domain heads to update.")
        print(f"Proposed model check passed: source/target batch {bs_final}, loss {loss:.7f}, "
              f"source validation RMSE {metrics['rmse']:.7f}.")
        return
    scheduler_final = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_final, mode='min', factor=0.5, patience=LR_STEP_PATIENCE_FINAL)

    es = EarlyStopping(patience=PATIENCE_FINAL, min_delta=1e-8, verbose=True)

    history = {'train_loss': [], 'val_loss': [], 'test_rmse_orig': [], 'test_rmse_target': []}

    print("Starting final Proposed Model training (subset-prune workflow)...")
    target_iter_base = cycle(iter(make_dataloader(SOHDataset(X_add_scaled, clusters_add, y_add), batch_size=bs_final, shuffle=True)))
    # A shortened run preserves the original training schedule through its last epoch.
    for epoch in range(1, epochs + 1):
        target_iter = target_iter_base
        train_loss = train_epoch_dann(model_final, domain_clf_final, optimizer_final, criterion, train_loader_final, target_iter, device,
                                      phys_lambda_base=params_final.get('phys_lambda', 0.0),
                                      q_idx_050=Q_IDX_050, q_idx_020=Q_IDX_020,
                                      domain_lambda_base=params_final.get('domain_lambda', 1.0),
                                      grl_lambda_base=params_final.get('grl_lambda', 1.0),
                                      epoch=epoch, num_epochs=NUM_EPOCHS_FINAL, use_amp=True)
        val_loss, val_metrics, _, _ = eval_epoch(model_final, criterion, val_loader_final, device)
        val_rmse = float(val_metrics.get('rmse', np.nan))
        scheduler_final.step(val_rmse)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        test_loss_orig, test_metrics_orig, _, _ = eval_epoch(model_final, criterion, test_loader_final_orig, device)
        if test_loader_final_target is not None:
            test_loss_target, test_metrics_target, _, _ = eval_epoch(model_final, criterion, test_loader_final_target, device)
        else:
            test_metrics_target = {'mse':np.nan,'rmse':np.nan,'mae':np.nan,'r2':np.nan}

        history['test_rmse_orig'].append(test_metrics_orig['rmse'])
        history['test_rmse_target'].append(test_metrics_target['rmse'] if test_loader_final_target is not None else np.nan)

        print(f"[final] epoch {epoch}: train_loss={train_loss:.6f}, val_rmse={val_rmse:.6f}, test_orig_rmse={test_metrics_orig['rmse']:.6f}, test_target_rmse={test_metrics_target['rmse'] if test_loader_final_target is not None else np.nan:.6f}")

        es.step(val_rmse, model_final)
        if es.early_stop:
            print(f"Early stopping at epoch {epoch}. Restoring best weights (by val_rmse).")
            es.restore_best_weights(model_final)
            break

    try:
        if es.best_state is not None:
            model_final.load_state_dict(es.best_state)
    except Exception:
        print("Warning: could not restore best state - using current weights.")

    train_preds_final = predict_array(model_final, X_train_full_scaled, clusters_train_full_raw, batch_size=bs_final)
    train_metrics_final = compute_metrics(train_preds_final, y_train_full)

    test_preds_orig_final = predict_array(model_final, X_test_orig_scaled, clusters_test_orig_raw, batch_size=bs_final)
    test_metrics_orig_final = compute_metrics(test_preds_orig_final, y_test_orig)

    test_preds_target_final = predict_array(model_final, X_add_scaled, clusters_add, batch_size=bs_final) if X_add_scaled.shape[0] > 0 else np.array([])
    test_metrics_target_final = compute_metrics(test_preds_target_final, y_add) if X_add_scaled.shape[0] > 0 else {'mse':np.nan,'rmse':np.nan,'mae':np.nan,'r2':np.nan}

    with pd.ExcelWriter(FINAL_METRICS_XLSX, engine='openpyxl') as writer:
        pd.DataFrame([train_metrics_final]).to_excel(writer, sheet_name='train_full_metrics', index=False)
        pd.DataFrame([test_metrics_orig_final]).to_excel(writer, sheet_name='test_orig_metrics', index=False)
        pd.DataFrame([test_metrics_target_final]).to_excel(writer, sheet_name='test_target_metrics', index=False)
    print("Saved final metrics to", FINAL_METRICS_XLSX)

    pd.DataFrame({'y_true': y_train_full, 'y_pred': train_preds_final}).to_csv(os.path.join(OUTPUT_DIR, 'train_full_predictions.csv'), index=False)
    pd.DataFrame({'y_true': y_test_orig, 'y_pred': test_preds_orig_final}).to_csv(os.path.join(OUTPUT_DIR, 'test_orig_predictions.csv'), index=False)
    pd.DataFrame({'y_true': y_add, 'y_pred': test_preds_target_final}).to_csv(os.path.join(OUTPUT_DIR, 'test_target_predictions.csv'), index=False)

    def scatter_and_save(y_true, y_pred, png_path, title):
        plt.figure(figsize=(6,6))
        plt.scatter(y_true, y_pred, s=20, alpha=0.6)
        if y_true.size == 0 or y_pred.size == 0:
            print(f"[Warning] empty arrays for plotting {title}")
            return
        mn = np.nanmin(np.concatenate([y_true, y_pred]))
        mx = np.nanmax(np.concatenate([y_true, y_pred]))
        rng = mx - mn if mx > mn else 1.0
        plt.plot([mn - 0.05*rng, mx + 0.05*rng], [mn - 0.05*rng, mx + 0.05*rng], 'k--', lw=1)
        plt.xlabel('True SOH'); plt.ylabel('Predicted SOH'); plt.title(title)
        plt.grid(True); plt.tight_layout()
        plt.savefig(png_path, dpi=300); plt.close()

    scatter_and_save(y_train_full, train_preds_final, os.path.join(OUTPUT_DIR, 'train_full_true_vs_pred.png'), 'Proposed Model Train Full')
    scatter_and_save(y_test_orig, test_preds_orig_final, os.path.join(OUTPUT_DIR, 'test_orig_true_vs_pred.png'), 'Proposed Model Test Original')
    if X_add_scaled.shape[0] > 0:
        scatter_and_save(y_add, test_preds_target_final, os.path.join(OUTPUT_DIR, 'test_target_true_vs_pred.png'), 'Proposed Model Test Target')

    with open(os.path.join(OUTPUT_DIR, 'best_params_final.json'), 'w') as f:
        json.dump(params_final, f, indent=2)
    try:
        torch.save({'model': model_final, 'domain_classifier': domain_clf_final, 'params': params_final}, BEST_MODEL_PTH)
        print("Saved final Proposed Model + domain classifier to", BEST_MODEL_PTH)
    except Exception as e:
        print("Warning: failed to save full objects:", e)
        try:
            torch.save({'model_state_dict': model_final.state_dict(), 'domain_state_dict': domain_clf_final.state_dict(), 'params': params_final}, BEST_MODEL_PTH + '.state_dict.pt')
            print("Saved fallback state_dict to", BEST_MODEL_PTH + '.state_dict.pt')
        except Exception as e2:
            print("Also failed to save state_dict fallback:", e2)

    print("All done. Outputs in:", OUTPUT_DIR)


CANDIDATE_A_PARAMS = {
  "n_dense": 1,
  "dense_0": 128,
  "dropout": 0.0,
  "trans_d_model": 128,
  "trans_n_heads": 16,
  "trans_n_layers": 6,
  "trans_dim_feedforward": 512,
  "trans_dropout": 0.0,
  "lr": 0.0001,
  "weight_decay": 6.007656980655718e-07,
  "batch_size": 64,
  "phys_lambda": 0.5,
  "cluster_emb_dim": 16
}
SEED = 42
WARMUP_END = 20
FULL_OBJECTIVE_EPOCH = 80
MIN_EPOCHS = 240
MAX_EPOCHS = 1200


def configure_runtime():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)


def create_model(params, device):
    return SourceRegressor(
        len(FEATURES), params["cluster_emb_dim"], 12,
        [params[f"dense_{i}"] for i in range(params["n_dense"])], params["dropout"],
        params["trans_n_layers"], params["trans_n_heads"], params["trans_d_model"],
        params["trans_dim_feedforward"], params["trans_dropout"],
    ).to(device)


def effective_weight(epoch, base_weight):
    progress = min(1.0, max(0.0, (epoch - WARMUP_END) / (FULL_OBJECTIVE_EPOCH - WARMUP_END)))
    return base_weight * 0.5 * (1.0 - math.cos(math.pi * progress))


def train_step(model, optimizer, x, clusters, y, weight):
    optimizer.zero_grad(set_to_none=True)
    if weight > 0:
        # Local margin in standardized feature coordinates, with cluster ID held fixed.
        epsilon = 1e-4
        views = [x]
        for feature in ("Q_0.50", "Q_0.20"):
            plus, minus = x.clone(), x.clone()
            col = FEATURES.index(feature)
            plus[:, col] += epsilon
            minus[:, col] -= epsilon
            views.extend([plus, minus])
        p, p1, m1, p2, m2 = model(torch.cat(views), clusters.repeat(5)).split(len(x))
        margin = (p1 - m1 - p2 + m2) / (2 * epsilon)
        penalty = F.relu(-margin).mean()
    else:
        p = model(x, clusters)
        penalty = p.new_zeros(())
    mse = F.mse_loss(p, y)
    loss = mse + weight * penalty
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite source training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), mse.item(), penalty.item()


@torch.no_grad()
def validation_rmse(model, x, clusters, y, device):
    model.eval()
    predictions = []
    for start in range(0, len(x), 128):
        batch = slice(start, start + 128)
        pred = model(x[batch].to(device), clusters[batch].to(device))
        predictions.append(pred.cpu().numpy())
    error = np.concatenate(predictions).astype(np.float64) - y.astype(np.float64)
    return float(np.sqrt(np.mean(error ** 2)))


def train_model_a(output_dir, epochs, device, smoke_test=False):
    configure_runtime()
    params = CANDIDATE_A_PARAMS.copy()
    x, clusters, y, (train, validation, _), preprocess = prepare_source_candidate_a(SCRIPT_DIR)
    dataset = TensorDataset(
        torch.as_tensor(x[train], dtype=torch.float32),
        torch.as_tensor(clusters[train], dtype=torch.long),
        torch.as_tensor(y[train], dtype=torch.float32),
    )
    initial_bias = float(y[train].mean())
    x_val = torch.as_tensor(x[validation], dtype=torch.float32)
    c_val = torch.as_tensor(clusters[validation], dtype=torch.long)
    y_val = y[validation]
    model = create_model(params, device)
    with torch.no_grad():
        model.net[-1].bias.fill_(initial_bias)
    loader = DataLoader(dataset, batch_size=params["batch_size"], shuffle=True, num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=30, min_lr=1e-6,
    )
    # A one-batch check exercises the full local penalty and never creates a fitted checkpoint.
    if smoke_test:
        x, clusters, y = (v.to(device) for v in next(iter(loader)))
        before = model.net[-1].weight.detach().clone()
        loss, mse, penalty = train_step(model, optimizer, x, clusters, y, params["phys_lambda"])
        if torch.equal(before, model.net[-1].weight):
            raise RuntimeError("Optimizer did not update the regression head")
        rmse = validation_rmse(model, x_val, c_val, y_val, device)
        if not math.isfinite(rmse):
            raise FloatingPointError("Non-finite source validation RMSE")
        print(f"Source check passed: batch={len(x)}, validation={len(y_val)}, "
              f"MSE={mse:.7f}, penalty={penalty:.7f}, loss={loss:.7f}, validation RMSE={rmse:.7f}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.csv"
    best_path = output_dir / "Model-A.pth"
    summary_path = output_dir / "summary.json"
    if any((output_dir / name).exists() for name in
           ("Model-A.pth", "Model-A.joblib", "Model-A.json", "summary.json", "history.csv")):
        raise FileExistsError(f"Choose a fresh training output directory: {output_dir}")
    preprocess["cluster_mean_curves"] = candidate_a_mean_curves(SCRIPT_DIR, clusters, train, y)
    joblib.dump(preprocess, output_dir / "Model-A.joblib")
    (output_dir / "Model-A.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    best, best_epoch, stale = math.inf, None, 0
    with history_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "effective_lambda_p", "train_loss", "source_mse", "physics_penalty",
                         "validation_rmse_fraction", "learning_rate"])
        for epoch in range(1, epochs + 1):
            model.train()
            weight = effective_weight(epoch, params["phys_lambda"])
            totals = np.zeros(3)
            for x, clusters, y in loader:
                losses = train_step(model, optimizer, x.to(device), clusters.to(device), y.to(device), weight)
                totals += len(x) * np.array(losses)
            rmse = validation_rmse(model, x_val, c_val, y_val, device)
            if not math.isfinite(rmse):
                raise FloatingPointError("Non-finite source validation RMSE")
            if epoch >= FULL_OBJECTIVE_EPOCH:
                if rmse < best - 1e-7:
                    best, best_epoch, stale = rmse, epoch, 0
                    checkpoint = {
                        "trial_id": "B01", "epoch": epoch, "seed": SEED, "params": params,
                        "features": FEATURES, "num_clusters": 12, "dann_enabled": False,
                        "effective_lambda_p": weight, "val_metrics": {"RMSE_pp": 100 * rmse},
                        "target_used_for_training": False, "target_used_for_selection": False,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    }
                    temporary = best_path.with_suffix(".tmp")
                    torch.save(checkpoint, temporary)
                    temporary.replace(best_path)
                else:
                    stale += 1
                scheduler.step(rmse)
            writer.writerow([epoch, weight, *(totals / len(dataset)), rmse, optimizer.param_groups[0]["lr"]])
            stream.flush()
            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(f"Epoch {epoch} | source validation RMSE {100 * rmse:.5f} pp", flush=True)
            if epoch >= MIN_EPOCHS and stale >= 120:
                break
    summary = dict(epochs_completed=epoch, best_epoch=best_epoch,
                   best_source_validation_rmse_pp=100 * best if best_epoch else None,
                   selection_start_epoch=FULL_OBJECTIVE_EPOCH, source_training_rows=len(train), source_validation_rows=len(validation), seed=SEED)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if best_epoch is None:
        print(f"Checkpoint selection starts at epoch {FULL_OBJECTIVE_EPOCH}; no checkpoint was selected.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("proposed", "A"), default="proposed")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, help="Maximum epochs (default: proposed 2000; A 1200)")
    parser.add_argument("--output-dir", type=Path, help="Destination for newly trained models and metrics")
    parser.add_argument("--optuna", action="store_true", help="Search proposed-model hyperparameters before training")
    parser.add_argument("--smoke-test", action="store_true", help="Take one optimizer step and check validation")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if args.optuna and (args.model == "A" or args.smoke_test):
        parser.error("--optuna is available when training the proposed model.")
    limit = MAX_EPOCHS if args.model == "A" else NUM_EPOCHS_FINAL
    epochs = limit if args.epochs is None else args.epochs
    if not 1 <= epochs <= limit:
        parser.error(f"--epochs must be between 1 and {limit}")
    device_arg = torch.device(args.device)
    if args.model == "A":
        output_dir = args.output_dir or SCRIPT_DIR / "runs" / "Model-A"
        train_model_a(output_dir, epochs, device_arg, args.smoke_test)
    else:
        output_dir = args.output_dir or SCRIPT_DIR / "Proposed-Model_outputs"
        train_proposed(output_dir, epochs, device_arg, args.smoke_test, args.optuna)


if __name__ == "__main__":
    main()
