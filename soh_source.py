"""Rebuild the source inputs and fitted preprocessing for candidate A from Excel."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from excel_protocol import source_split


ROOT = Path(__file__).resolve().parent
FEATURES = [
    "Q_max", "Q_0.50", "Q_0.45", "Q_0.40", "d1_max_Q", "Q_q3", "Q_0.35",
    "d1_min_Q", "Q_mean", "Q_0.30", "Q_median", "Q_0.25", "Q_0.20", "Q_q1",
]
CLUSTER_FEATURES = [
    "Q_mean", "Q_std", "Q_max", "Q_min", "Q_median", "Q_q1", "Q_q3",
    "d1_mean", "d1_std", "d1_max", "d1_max_V", "d1_max_Q", "d1_min",
    "d1_min_V", "d1_min_Q", "d1_median", "d1_median_V", "d1_median_Q",
] + [
    f"{prefix}_{offset / 100:.2f}"
    for offset in range(5, 51, 5) for prefix in ("Q", "dQdV", "d2QdV2")
]


def _impute(table, columns, train):
    raw = table[columns].to_numpy(dtype=float)
    valid = np.isfinite(raw)
    medians = np.nanmedian(np.where(valid[train], raw[train], np.nan), axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("A training feature contains no finite values.")
    return np.where(valid, raw, medians), medians


def prepare_source_candidate_a(root=None):
    """Fit source training rows only. Return full X, cluster IDs, y, splits and preprocessing."""
    root = ROOT if root is None else Path(root)
    table = pd.read_excel(root / "Train-dataset_features.xlsx", sheet_name=0)
    y = table["SOH"].to_numpy(dtype=float)
    train, validation, test = source_split(len(y))
    raw, medians = _impute(table, FEATURES, train)
    cluster_raw, cluster_medians = _impute(table, CLUSTER_FEATURES, train)
    cluster_raw[np.abs(cluster_raw) < 1e-20] = 0
    if not np.isfinite(y).all():
        raise ValueError("The source workbook contains a missing or non-finite SOH label.")
    with threadpool_limits(limits=4):
        model_scaler = StandardScaler().fit(raw[train])
        x = model_scaler.transform(raw).astype(np.float32)
        cluster_scaler = StandardScaler().fit(cluster_raw[train])
        standardized = cluster_scaler.transform(cluster_raw)
        pca = PCA(n_components=0.85, svd_solver="full", random_state=42).fit(standardized[train])
        scores = pca.transform(standardized)
        kmeans = KMeans(n_clusters=12, n_init=20, random_state=42).fit(scores[train])
        clusters = kmeans.predict(scores).astype(np.int64)

    preprocessing = dict(features=FEATURES, cluster_features=CLUSTER_FEATURES,
                         model_medians=medians, model_scaler=model_scaler,
                         cluster_medians=cluster_medians, cluster_scaler=cluster_scaler,
                         pca=pca, kmeans=kmeans, fit_source_rows=train)
    return x, clusters, y, (train, validation, test), preprocessing


def source_candidate_a_inputs(root=None):
    """Return 14 standardized source features and integer cluster IDs in Excel row order."""
    x, clusters, _, _, _ = prepare_source_candidate_a(root)
    return x, clusters


def candidate_a_mean_curves(root, clusters, train, labels):
    """Build one 51-point source curve per cluster using the B01 training rows."""
    curves = pd.read_excel(Path(root) / "Train-dataset.xlsx", sheet_name=0)
    if len(curves) != len(clusters) or not np.allclose(curves["SOH"], labels, rtol=0, atol=1e-12):
        raise ValueError("Source curves and feature rows do not share the same SOH order.")
    if not np.allclose(curves.columns[:51].to_numpy(float), np.arange(51) / 100, rtol=0, atol=1e-8):
        raise ValueError("Expected 51 ordered voltage offsets from 0 to 0.50 V.")
    train_curves = curves.iloc[train, :51].to_numpy(float)
    return np.stack([train_curves[clusters[train] == k].mean(axis=0) for k in range(12)])
