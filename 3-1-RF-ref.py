#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json
import random
import joblib
import time
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint

import warnings
warnings.filterwarnings("default")

# ---------------- Basic settings ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR
TRAIN_FILE = BASE_DIR / "Train-dataset_features_extracted.xlsx"
TEST_ALL_FILE = BASE_DIR / "Test-dataset_features_extracted.xlsx"

TEST_ALL_SHEET = "sheet1"
SHEET_DATA = "dataset"

OUTPUT_DIR = BASE_DIR / "RF-model_outputs_optuna"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
VALID_FRAC_OF_TRAIN = 0.10
TEST_SIZE = 0.20
TEST_ALL_SAMPLE_FRAC = 1.00

N_ITER_SEARCH = 40
CV_FOLDS = 5
PRE_DISPATCH = '2*n_jobs'

SCALER_JOBLIB = OUTPUT_DIR / "scalers_and_map.joblib"
BEST_MODEL_JOBLIB = OUTPUT_DIR / "best_model_svm.joblib"
BEST_PARAMS_JSON = OUTPUT_DIR / "best_params_svm.json"
FINAL_METRICS_XLSX = OUTPUT_DIR / "final_metrics_optuna.xlsx"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


set_seed(RANDOM_SEED)


# ---------------- IO ----------------
def safe_read_excel(path: Path, sheet_name: str) -> pd.DataFrame:
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except Exception as e:
        raise RuntimeError(f"Failed to read sheet '{sheet_name}' from {path}: {e}")


def prepare_train_tabular(train_file: Path, sheet_data: str):
    df = safe_read_excel(train_file, sheet_data)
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

    clusters = df['cluster'].to_numpy()
    mask = np.isfinite(y)
    if mask.sum() < len(y):
        print(f"Warning: {len(y) - mask.sum()} samples with invalid SOH were dropped.")

    X_tab = X_tab[mask]
    y = y[mask]
    clusters = clusters[mask]
    return X_tab, y, tab_cols, col_medians, clusters


def load_sample_test_all_tabular(
    test_all_file: Path,
    sheet: str,
    sample_frac: float,
    tab_cols: List[str],
    col_medians: np.ndarray,
    seed: int,
):
    if not test_all_file.exists():
        print(f"Test-all file not found: {test_all_file}")
        return np.empty((0, len(tab_cols))), np.empty((0,)), [], np.array([])

    df = safe_read_excel(test_all_file, sheet)
    if df.shape[0] == 0:
        return np.empty((0, len(tab_cols))), np.empty((0,)), [], np.array([])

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
    return X_add, y_add, df_s.index.tolist(), clusters


# ---------------- Metrics ----------------
def compute_metrics(preds: np.ndarray, targets: np.ndarray):
    mask = np.isfinite(preds) & np.isfinite(targets)
    if mask.sum() == 0:
        return {'mse': np.nan, 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan}

    a = preds[mask]
    b = targets[mask]
    mse = mean_squared_error(b, a)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(b, a)
    r2 = r2_score(b, a)
    return {'mse': float(mse), 'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2)}


def scatter_and_save(y_true, y_pred, png_path: Path, title: str):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=20, alpha=0.6)
    mn = np.nanmin(np.concatenate([y_true, y_pred]))
    mx = np.nanmax(np.concatenate([y_true, y_pred]))
    rng = mx - mn if mx > mn else 1.0
    plt.plot([mn - 0.05 * rng, mx + 0.05 * rng], [mn - 0.05 * rng, mx + 0.05 * rng], 'k--', lw=1)
    plt.xlabel('True SOH')
    plt.ylabel('Predicted SOH')
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()


# ---------------- RF parameter sampling ----------------
def sample_rf_params(rng: random.Random):
    params = {}
    params['n_estimators'] = int(randint.rvs(100, 1001))
    params['max_depth'] = rng.choice([None, 10, 20, 30, 50, 80, 120])
    params['min_samples_split'] = int(randint.rvs(2, 11))
    params['min_samples_leaf'] = int(randint.rvs(1, 6))
    params['max_features'] = rng.choice(['sqrt', 'log2', 0.2, 0.5, 0.8, None])
    params['bootstrap'] = rng.choice([True, False])
    return params


# ---------------- Main ----------------
def main():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(f"Train file not found: {TRAIN_FILE}")

    X_tab_all, y_all, tab_cols, col_medians, clusters_all = prepare_train_tabular(TRAIN_FILE, SHEET_DATA)
    print(f"Loaded train dataset: {X_tab_all.shape}")

    X_train_full, X_test_orig, y_train_full, y_test_orig, clusters_train_full, clusters_test_orig = train_test_split(
        X_tab_all,
        y_all,
        clusters_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    X_train, X_val, y_train, y_val, clusters_train, clusters_val = train_test_split(
        X_train_full,
        y_train_full,
        clusters_train_full,
        test_size=VALID_FRAC_OF_TRAIN,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    print(f"Train/Val/Test_orig sizes: {len(y_train)}, {len(y_val)}, {len(y_test_orig)}")

    X_add, y_add, idxs, clusters_add = load_sample_test_all_tabular(
        TEST_ALL_FILE,
        TEST_ALL_SHEET,
        TEST_ALL_SAMPLE_FRAC,
        tab_cols,
        col_medians,
        RANDOM_SEED,
    )
    print(f"Sampled from test-all: {X_add.shape[0]}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_orig_scaled = scaler.transform(X_test_orig)
    X_add_scaled = scaler.transform(X_add) if X_add.shape[0] > 0 else np.empty((0, X_train_scaled.shape[1]))

    if X_add_scaled.shape[0] > 0:
        X_test_combined_scaled = np.vstack([X_test_orig_scaled, X_add_scaled])
        y_test_combined = np.concatenate([y_test_orig, y_add])
        clusters_test_combined = np.concatenate([clusters_test_orig, clusters_add])
        n_orig = X_test_orig_scaled.shape[0]
        n_add = X_add_scaled.shape[0]
        idx_orig_range = (0, n_orig)
        idx_add_range = (n_orig, n_orig + n_add)
    else:
        X_test_combined_scaled = X_test_orig_scaled.copy()
        y_test_combined = y_test_orig.copy()
        clusters_test_combined = clusters_test_orig.copy()
        n_orig = X_test_orig_scaled.shape[0]
        n_add = 0
        idx_orig_range = (0, n_orig)
        idx_add_range = (n_orig, n_orig)

    joblib.dump({'scaler': scaler, 'tab_cols': tab_cols}, SCALER_JOBLIB)
    print(f"Saved scaler and tab_cols to {SCALER_JOBLIB}")

    print(f"Starting sequential randomized search ({N_ITER_SEARCH} candidates, {CV_FOLDS}-fold CV)...")
    rng = random.Random(RANDOM_SEED)

    X_train_search = np.asarray(X_train_scaled, dtype=np.float32)
    y_train_search = np.asarray(y_train, dtype=np.float32)

    best_score = float('inf')
    best_params = None
    results_list = []

    start_all = time.time()
    for i in range(1, N_ITER_SEARCH + 1):
        params = sample_rf_params(rng)
        params_display = params.copy()
        params_display['random_state'] = RANDOM_SEED
        print(f"[{i}/{N_ITER_SEARCH}] Trying params: {params_display}")
        t0 = time.time()
        try:
            rf = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1, **params)
            scores = cross_val_score(
                rf,
                X_train_search,
                y_train_search,
                scoring='neg_mean_squared_error',
                cv=CV_FOLDS,
                n_jobs=1,
            )
            mean_mse = -np.mean(scores)
            std_mse = np.std(-scores)
            mean_rmse = float(np.sqrt(mean_mse))
            std_rmse = float(0.5 * (np.sqrt(mean_mse + std_mse) - np.sqrt(max(1e-12, mean_mse - std_mse)))) if std_mse > 0 else 0.0
            elapsed = time.time() - t0
            print(f"    -> mean RMSE (CV): {mean_rmse:.6f}   (elapsed {elapsed:.1f}s)")
            results_list.append({
                'idx': i,
                'params': params,
                'mean_rmse': mean_rmse,
                'std_mse': float(std_mse),
                'std_rmse': std_rmse,
                'success': True,
            })
            if mean_rmse < best_score:
                best_score = mean_rmse
                best_params = params.copy()
                print(f"    ** New best (RMSE={best_score:.6f}) **")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"    !! Candidate failed with exception (elapsed {elapsed:.1f}s): {e}")
            results_list.append({
                'idx': i,
                'params': params,
                'mean_rmse': np.nan,
                'std_mse': np.nan,
                'std_rmse': np.nan,
                'success': False,
                'error': str(e),
            })

    total_elapsed = time.time() - start_all
    print(f"Sequential search finished in {total_elapsed:.1f}s. Best RMSE: {best_score:.6f}  Best params: {best_params}")

    try:
        with open(OUTPUT_DIR / 'rf_search_results.json', 'w', encoding='utf-8') as f:
            json.dump({'results': results_list, 'best_score': best_score, 'best_params': best_params}, f, indent=2)
    except Exception:
        pass

    with open(BEST_PARAMS_JSON, 'w', encoding='utf-8') as f:
        json.dump(best_params, f, indent=2)
    print(f"Saved best params to {BEST_PARAMS_JSON}")

    if best_params is None:
        raise RuntimeError("No successful candidate found during search; cannot proceed to final training.")

    best_estimator = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=1, **best_params)
    best_estimator.fit(X_train_scaled, y_train)
    val_preds = best_estimator.predict(X_val_scaled)
    val_metrics = compute_metrics(val_preds, y_val)
    print(f"Validation metrics with chosen best estimator: {val_metrics}")

    print("Retraining final RandomForest on train_full using best hyperparameters...")
    X_train_full_scaled = scaler.transform(X_train_full)
    final_params = dict(best_params)
    final_params.setdefault('random_state', RANDOM_SEED)
    final_params['n_jobs'] = -1
    final_rf = RandomForestRegressor(**final_params)
    print(f"Final RF params: {final_params}")
    t_final_start = time.time()
    final_rf.fit(X_train_full_scaled, y_train_full)
    t_final_elapsed = time.time() - t_final_start
    print(f"Final training finished in {t_final_elapsed:.1f}s.")

    train_preds_final = final_rf.predict(X_train_full_scaled)
    train_metrics_final = compute_metrics(train_preds_final, y_train_full)

    test_preds_final = final_rf.predict(X_test_combined_scaled)
    test_metrics_final = compute_metrics(test_preds_final, y_test_combined)

    test_preds_orig_final = test_preds_final[idx_orig_range[0]:idx_orig_range[1]] if n_orig > 0 else np.array([])
    y_orig_final = y_test_combined[idx_orig_range[0]:idx_orig_range[1]] if n_orig > 0 else np.array([])
    test_metrics_orig_final = compute_metrics(test_preds_orig_final, y_orig_final) if n_orig > 0 else {'mse': np.nan, 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan}

    test_preds_added_final = test_preds_final[idx_add_range[0]:idx_add_range[1]] if n_add > 0 else np.array([])
    y_add_final = y_test_combined[idx_add_range[0]:idx_add_range[1]] if n_add > 0 else np.array([])
    test_metrics_added_final = compute_metrics(test_preds_added_final, y_add_final) if n_add > 0 else {'mse': np.nan, 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan}

    with pd.ExcelWriter(FINAL_METRICS_XLSX, engine='openpyxl') as writer:
        pd.DataFrame([train_metrics_final]).to_excel(writer, sheet_name='train_metrics', index=False)
        pd.DataFrame([test_metrics_final]).to_excel(writer, sheet_name='test_all_metrics', index=False)
        pd.DataFrame([test_metrics_orig_final]).to_excel(writer, sheet_name='test_orig_metrics', index=False)
        pd.DataFrame([test_metrics_added_final]).to_excel(writer, sheet_name='test_added_metrics', index=False)
    print(f"Saved final metrics to {FINAL_METRICS_XLSX}")

    pd.DataFrame({'y_true': y_train_full, 'y_pred': train_preds_final}).to_csv(OUTPUT_DIR / 'train_full_predictions.csv', index=False)
    pd.DataFrame({'y_true': y_test_combined, 'y_pred': test_preds_final}).to_csv(OUTPUT_DIR / 'test_all_predictions.csv', index=False)
    if n_orig > 0:
        pd.DataFrame({'y_true': y_orig_final, 'y_pred': test_preds_orig_final}).to_csv(OUTPUT_DIR / 'test_orig_predictions.csv', index=False)
    if n_add > 0:
        pd.DataFrame({'y_true': y_add_final, 'y_pred': test_preds_added_final}).to_csv(OUTPUT_DIR / 'test_added_predictions.csv', index=False)

    scatter_and_save(y_train_full, train_preds_final, OUTPUT_DIR / 'train_full_true_vs_pred.png', 'Train Full: True vs Predicted')
    scatter_and_save(y_test_combined, test_preds_final, OUTPUT_DIR / 'test_all_true_vs_pred.png', 'Test All: True vs Predicted')
    if n_orig > 0:
        scatter_and_save(y_orig_final, test_preds_orig_final, OUTPUT_DIR / 'test_orig_true_vs_pred.png', 'Test Original: True vs Predicted')
    if n_add > 0:
        scatter_and_save(y_add_final, test_preds_added_final, OUTPUT_DIR / 'test_added_true_vs_pred.png', 'Test Added: True vs Predicted')

    joblib.dump({'model': final_rf, 'best_params': best_params, 'tab_cols': tab_cols}, BEST_MODEL_JOBLIB)
    try:
        joblib.dump({'search_results': results_list}, OUTPUT_DIR / 'rf_search_results.joblib')
    except Exception:
        pass

    print(f"Saved final RF model to {BEST_MODEL_JOBLIB}")
    print(f"All done. Outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
