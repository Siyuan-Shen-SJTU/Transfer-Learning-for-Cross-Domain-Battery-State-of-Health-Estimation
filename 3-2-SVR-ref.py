#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json
import random
import joblib

from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.svm import SVR
from scipy.stats import expon, reciprocal

import warnings
warnings.filterwarnings("default")
warnings.filterwarnings(
    "ignore",
    message=r"Failed to kill subprocesses on this platform.*",
    category=UserWarning,
)

# ---------------- User parameters ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_FILE = SCRIPT_DIR / "Train-dataset_features_extracted.xlsx"
TEST_ALL_FILE = SCRIPT_DIR / "Test-dataset_features_extracted.xlsx"

TEST_ALL_SHEET = "sheet1"
SHEET_DATA = "dataset"

OUTPUT_DIR = SCRIPT_DIR / "SVR-model_outputs_optuna"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
VALID_FRAC_OF_TRAIN = 0.10
TEST_SIZE = 0.20
TEST_ALL_SAMPLE_FRAC = 1.00

N_ITER_SEARCH = 30
CV_FOLDS = 5
N_JOBS = 1
N_JOBS_FALLBACK = 1
PRE_DISPATCH = "1*n_jobs"

SCALER_JOBLIB = OUTPUT_DIR / "scalers_and_map.joblib"
BEST_MODEL_JOBLIB = OUTPUT_DIR / "best_model_svr.joblib"
BEST_PARAMS_JSON = OUTPUT_DIR / "best_params_svr.json"
FINAL_METRICS_XLSX = OUTPUT_DIR / "final_metrics_optuna.xlsx"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


set_seed(RANDOM_SEED)


# ---------------- IO ----------------
def safe_read_excel(path: Path, sheet_name: str) -> pd.DataFrame:
    try:
        return pd.read_excel(path, sheet_name=sheet_name)
    except Exception as e:
        raise RuntimeError(f"Failed to read {sheet_name} from {path}: {e}")


def prepare_train_tabular(train_file: Path, sheet_data: str):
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

    clusters = df["cluster"].to_numpy()
    mask = np.isfinite(y)
    if mask.sum() < len(y):
        print(f"Warning: {len(y) - mask.sum()} samples with invalid SOH dropped.")

    return X_tab[mask], y[mask], tab_cols, col_medians, clusters[mask]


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
    return X_add, y_add, df_s.index.tolist(), clusters


# ---------------- Metrics ----------------
def compute_metrics(preds: np.ndarray, targets: np.ndarray):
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


# ---------------- Main ----------------
def main() -> None:
    X_tab_all, y_all, tab_cols, col_medians, clusters_all = prepare_train_tabular(TRAIN_FILE, SHEET_DATA)
    print("Loaded train dataset:", X_tab_all.shape)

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

    joblib.dump({"scaler": scaler, "tab_cols": tab_cols}, SCALER_JOBLIB)
    print("Saved scaler and tab_cols to", SCALER_JOBLIB)

    print("Starting RandomizedSearchCV on the carved training set...")
    base_estimator = SVR()
    param_distributions = {
        "kernel": ["rbf", "poly", "sigmoid"],
        "C": reciprocal(1e-3, 1e3),
        "epsilon": expon(scale=0.1),
        "gamma": ["scale", "auto", 1e-3, 1e-2, 1e-1, 1.0],
    }

    X_train_search = np.asarray(X_train_scaled, dtype=np.float32)
    y_train_search = np.asarray(y_train, dtype=np.float32)

    rs = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=param_distributions,
        n_iter=N_ITER_SEARCH,
        scoring="neg_root_mean_squared_error",
        cv=CV_FOLDS,
        random_state=RANDOM_SEED,
        n_jobs=N_JOBS,
        pre_dispatch=PRE_DISPATCH,
        verbose=1,
        error_score=np.nan,
    )

    try:
        rs.fit(X_train_search, y_train_search)
    except Exception as e:
        print(f"Warning: RandomizedSearchCV with n_jobs={N_JOBS} failed:")
        print(str(e))
        print("Falling back to n_jobs=1.")
        rs_fallback = RandomizedSearchCV(
            estimator=base_estimator,
            param_distributions=param_distributions,
            n_iter=N_ITER_SEARCH,
            scoring="neg_root_mean_squared_error",
            cv=CV_FOLDS,
            random_state=RANDOM_SEED,
            n_jobs=N_JOBS_FALLBACK,
            pre_dispatch="1*n_jobs",
            verbose=1,
            error_score=np.nan,
        )
        rs_fallback.fit(X_train_search, y_train_search)
        rs = rs_fallback
        print("Fallback RandomizedSearchCV completed successfully.")

    print("Search complete. Best score (neg RMSE):", rs.best_score_)
    best_params = rs.best_params_
    print("Best params found:", best_params)

    with open(BEST_PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    print("Saved best params to", BEST_PARAMS_JSON)

    best_estimator = rs.best_estimator_
    val_preds = best_estimator.predict(X_val_scaled)
    val_metrics = compute_metrics(val_preds, y_val)
    print("Validation metrics with best estimator:", val_metrics)

    print("Retraining the final SVR on train_full and evaluating on the held-out test set...")
    X_train_full_scaled = scaler.transform(X_train_full)
    final_svm = SVR(**best_params)
    final_svm.fit(X_train_full_scaled, y_train_full)

    train_preds_final = final_svm.predict(X_train_full_scaled)
    train_metrics_final = compute_metrics(train_preds_final, y_train_full)

    test_preds_final = final_svm.predict(X_test_combined_scaled)
    test_metrics_final = compute_metrics(test_preds_final, y_test_combined)

    test_preds_orig_final = test_preds_final[idx_orig_range[0]:idx_orig_range[1]] if n_orig > 0 else np.array([])
    y_orig_final = y_test_combined[idx_orig_range[0]:idx_orig_range[1]] if n_orig > 0 else np.array([])
    test_metrics_orig_final = compute_metrics(test_preds_orig_final, y_orig_final) if n_orig > 0 else {
        "mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan
    }

    test_preds_added_final = test_preds_final[idx_add_range[0]:idx_add_range[1]] if n_add > 0 else np.array([])
    y_add_final = y_test_combined[idx_add_range[0]:idx_add_range[1]] if n_add > 0 else np.array([])
    test_metrics_added_final = compute_metrics(test_preds_added_final, y_add_final) if n_add > 0 else {
        "mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan
    }

    with pd.ExcelWriter(FINAL_METRICS_XLSX, engine="openpyxl") as writer:
        pd.DataFrame([train_metrics_final]).to_excel(writer, sheet_name="train_metrics", index=False)
        pd.DataFrame([test_metrics_final]).to_excel(writer, sheet_name="test_all_metrics", index=False)
        pd.DataFrame([test_metrics_orig_final]).to_excel(writer, sheet_name="test_orig_metrics", index=False)
        pd.DataFrame([test_metrics_added_final]).to_excel(writer, sheet_name="test_added_metrics", index=False)
    print("Saved final metrics to", FINAL_METRICS_XLSX)

    pd.DataFrame({"y_true": y_train_full, "y_pred": train_preds_final}).to_csv(
        OUTPUT_DIR / "train_full_predictions.csv", index=False
    )
    pd.DataFrame({"y_true": y_test_combined, "y_pred": test_preds_final}).to_csv(
        OUTPUT_DIR / "test_all_predictions.csv", index=False
    )
    if n_orig > 0:
        pd.DataFrame({"y_true": y_orig_final, "y_pred": test_preds_orig_final}).to_csv(
            OUTPUT_DIR / "test_orig_predictions.csv", index=False
        )
    if n_add > 0:
        pd.DataFrame({"y_true": y_add_final, "y_pred": test_preds_added_final}).to_csv(
            OUTPUT_DIR / "test_added_predictions.csv", index=False
        )

    scatter_and_save(y_train_full, train_preds_final, OUTPUT_DIR / "train_full_true_vs_pred.png", "Train full True vs Pred")
    scatter_and_save(y_test_combined, test_preds_final, OUTPUT_DIR / "test_all_true_vs_pred.png", "Test all True vs Pred")
    if n_orig > 0:
        scatter_and_save(y_orig_final, test_preds_orig_final, OUTPUT_DIR / "test_orig_true_vs_pred.png", "Test orig True vs Pred")
    if n_add > 0:
        scatter_and_save(y_add_final, test_preds_added_final, OUTPUT_DIR / "test_added_true_vs_pred.png", "Test added True vs Pred")

    joblib.dump({"model": final_svm, "best_params": best_params, "tab_cols": tab_cols}, BEST_MODEL_JOBLIB)
    try:
        joblib.dump(rs, OUTPUT_DIR / "random_search_object.joblib")
    except Exception:
        pass

    print("Saved final SVR model to", BEST_MODEL_JOBLIB)
    print("All done. Outputs in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
