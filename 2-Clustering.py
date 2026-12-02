#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Relative-path PCA pipeline with KMeans and hierarchical clustering.

Inputs are searched in the same folder as this script.
- Feature workbook: prefers names containing "features"
- Extracted workbook: prefers names without "features"

Features are standardized column-wise before PCA and clustering.
Outputs are saved to ./clustering_outputs/
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.manifold import TSNE


FEATURE_FILE_CANDIDATES = [
    "Train-dataset_features.xlsx",
]
EXTRACTED_FILE_CANDIDATES = [
    "Train-dataset.xlsx",
]
FEATURE_SHEET_CANDIDATES = ["sheet1"]
EXTRACTED_SHEET_CANDIDATES = ["sheet1"]

PCA_VARIANCE_THRESHOLD = 0.85
K_MIN = 3
K_MAX = 24
K_FINAL = 12
RANDOM_STATE = 42
ID_COLS = []
TINY_THRESH = 1e-20
FALLBACK_VOLTAGES = np.arange(0.0, 0.5 + 0.01, 0.01)

GLOBAL_FS = 20
DPI = 600
SPINE_LW = 2.5
CURVE_RAW_LW = 0.35
CURVE_RAW_ALPHA = 0.35
CURVE_MEAN_LW = 2.6
CURVE_MEDOID_LW = 2.0
SCATTER_EDGE_LW_TSNE = 0.3
SCATTER_S = 100
SCATTER_EDGE_RGBA = (0.0, 0.0, 0.0, 0.12)

plt.rcParams.update({"font.family": "Arial", "font.size": GLOBAL_FS})

USER_PALETTE = [
    "#FF6B6B",
    "#45B7D1",
    "#003F5C",
    "#9370DB",
    "#2E8B57",
    "#FFD700",
    "#DC143C",
    "#1E90FF",
    "#98FB98",
    "#DDA0DD",
    "#F08080",
    "#00CED1",
]
USER_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "user_grad", ["#3b41c5", "#a981bb", "#ffc8a9"]
)


def find_input_file(script_dir: Path, preferred_names, role: str):
    files = sorted([p for p in script_dir.glob("*.xlsx") if not p.name.startswith("~$")])
    if not files:
        raise FileNotFoundError(f"No .xlsx files were found in {script_dir}")

    for name in preferred_names:
        candidate = script_dir / name
        if candidate.exists():
            return candidate

    lower_map = {p.name.lower(): p for p in files}
    for name in preferred_names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]

    if role == "feature":
        ranked = [p for p in files if "feature" in p.stem.lower()]
        if not ranked:
            ranked = [p for p in files if "feature" in p.name.lower()]
    else:
        ranked = [p for p in files if "feature" not in p.stem.lower()]
        ranked = sorted(
            ranked,
            key=lambda p: (
                0 if "train-dataset" in p.stem.lower() else 1,
                0 if "dataset" in p.stem.lower() else 1,
                p.name.lower(),
            ),
        )

    if ranked:
        return ranked[0]

    available = ", ".join(p.name for p in files)
    raise FileNotFoundError(f"Could not identify the {role} workbook. Available files: {available}")


def safe_read_excel_anysheet(path: Path, preferred_sheets=None, fallback_idx=0):
    try:
        xls = pd.ExcelFile(path)
    except Exception as exc:
        raise RuntimeError(f"Cannot open Excel file {path}: {exc}") from exc

    sheets = xls.sheet_names
    chosen = None

    if preferred_sheets:
        preferred_lower = [str(s).strip().lower() for s in preferred_sheets]
        for s in sheets:
            if str(s).strip().lower() in preferred_lower:
                chosen = s
                break

    if chosen is None:
        chosen = sheets[fallback_idx] if len(sheets) > fallback_idx else sheets[0]

    df = pd.read_excel(path, sheet_name=chosen)
    print(f"Read sheet '{chosen}' from {path.name} (shape {df.shape})")
    return df, chosen


def choose_k_by_elbow(metrics_df, bias_toward_larger_k=True, bias_strength=0.8):
    df = metrics_df.sort_values("k").reset_index(drop=True).copy()
    ks = df["k"].to_numpy(dtype=float)
    inert = df["inertia"].to_numpy(dtype=float)
    ks_n = (ks - ks.min()) / (ks.max() - ks.min() + 1e-12)
    inert_n = (inert - inert.min()) / (inert.max() - inert.min() + 1e-12)
    x1, y1 = ks_n[0], inert_n[0]
    x2, y2 = ks_n[-1], inert_n[-1]
    num = np.abs((y2 - y1) * ks_n - (x2 - x1) * inert_n + x2 * y1 - y2 * x1)
    den = np.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2) + 1e-12
    dists = num / den
    scores = dists * (1.0 + bias_strength * ks_n) if bias_toward_larger_k and bias_strength > 0.0 else dists
    df["distance"] = dists
    df["score"] = scores

    if len(scores) <= 2:
        chosen_k = int(df["k"].iloc[-1])
    else:
        idx = int(np.nanargmax(scores))
        if idx == 0 or idx == len(scores) - 1:
            idx = int(np.argsort(scores)[-2])
        chosen_k = int(df["k"].iloc[idx])

    return chosen_k, df


def compute_pseudo_inertia(X, labels):
    labels = np.asarray(labels)
    inertia = 0.0
    for lab in np.unique(labels):
        members = X[labels == lab]
        if members.shape[0] == 0:
            continue
        center = np.mean(members, axis=0)
        inertia += np.sum((members - center) ** 2)
    return float(inertia)


def compute_medoid_robust(arr):
    if arr.size == 0:
        return np.array([]), -1

    n, _ = arr.shape
    valid = np.isfinite(arr)
    scores = np.full(n, np.inf, dtype=float)

    for i in range(n):
        diffs = arr - arr[i]
        both = valid & valid[i:i + 1, :]
        sq = diffs ** 2
        sum_sq = np.nansum(np.where(both, sq, np.nan), axis=1)
        counts = np.sum(both, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            avg = np.where(counts > 0, sum_sq / counts, np.inf)
        scores[i] = np.nansum(avg)

    medoid_idx = int(np.nanargmin(scores))
    return arr[medoid_idx].copy(), medoid_idx


def build_cluster_cmap(n_clusters):
    if n_clusters <= len(USER_PALETTE):
        return mpl.colors.ListedColormap(USER_PALETTE[:n_clusters])
    repeats = int(np.ceil(n_clusters / len(USER_PALETTE)))
    return mpl.colors.ListedColormap((USER_PALETTE * repeats)[:n_clusters])


def detect_curve_columns(subset: pd.DataFrame):
    exclude_cols = set(ID_COLS + ["cluster", "SOH"])
    candidate_cols = [c for c in subset.columns if c not in exclude_cols]
    return [c for c in candidate_cols if pd.api.types.is_numeric_dtype(subset[c])]


def infer_voltage_axis(curvenum_cols, curves_array, extracted_df):
    voltages = np.full(len(curvenum_cols), np.nan, dtype=float)

    try:
        firstrow = extracted_df.iloc[0]
        for i, col in enumerate(curvenum_cols):
            val = firstrow.get(col, np.nan)
            try:
                voltages[i] = float(val)
            except Exception:
                voltages[i] = np.nan
    except Exception:
        voltages = np.full(len(curvenum_cols), np.nan, dtype=float)

    if np.isnan(voltages).any() or len(voltages) != curves_array.shape[1]:
        parsed_ok = False
        try:
            parsed = np.array([float(c) for c in curvenum_cols], dtype=float)
            if parsed.shape[0] == curves_array.shape[1]:
                voltages = parsed
                parsed_ok = True
        except Exception:
            parsed_ok = False

        if not parsed_ok:
            voltages = FALLBACK_VOLTAGES.copy()
            if curves_array.shape[1] != len(voltages):
                target_len = len(voltages)
                orig_x = np.arange(curves_array.shape[1])
                new_x = np.linspace(0, curves_array.shape[1] - 1, target_len)
                curves_resampled = np.empty((curves_array.shape[0], target_len))
                for r in range(curves_array.shape[0]):
                    curves_resampled[r, :] = np.interp(new_x, orig_x, curves_array[r, :])
                curves_array = curves_resampled

    try:
        voltages = np.asarray(voltages, dtype=float)
        valid_voltage_range = (
            np.isfinite(voltages).all()
            and (voltages.min() >= -1e-8)
            and (voltages.max() <= 0.50001)
            and np.all(np.diff(voltages) > -1e-8)
        )
    except Exception:
        valid_voltage_range = False

    if not valid_voltage_range or voltages.shape[0] != curves_array.shape[1]:
        voltages = np.linspace(0.0, 0.5, curves_array.shape[1])

    return voltages, curves_array


def save_pca_feature_heatmap(pca, feature_names, out_png, out_csv):
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[f"PC{i + 1}" for i in range(pca.components_.shape[0])],
    )
    loadings_df.to_csv(out_csv, index=True)

    vmax = np.nanmax(np.abs(loadings_df.values)) if loadings_df.size else 1.0
    fig_w = min(24, max(8, 0.6 * loadings_df.shape[1] + 4))
    fig_h = min(24, max(8, 0.22 * loadings_df.shape[0] + 2))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(loadings_df.values, aspect="auto", interpolation="nearest", cmap="bwr", vmin=-vmax, vmax=vmax)
    ax.set_xlabel("Principal Component", fontsize=GLOBAL_FS)
    ax.set_ylabel("Feature", fontsize=GLOBAL_FS)
    ax.set_title("PCA Loadings Heatmap", fontsize=GLOBAL_FS)
    ax.set_xticks(np.arange(loadings_df.shape[1]))
    ax.set_xticklabels(loadings_df.columns, rotation=45, ha="right", fontsize=max(8, GLOBAL_FS - 8))
    ax.set_yticks(np.arange(loadings_df.shape[0]))
    ax.set_yticklabels(loadings_df.index, fontsize=max(6, GLOBAL_FS - 10))
    for sp in ax.spines.values():
        sp.set_linewidth(SPINE_LW / 2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=max(8, GLOBAL_FS - 8))
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def save_cluster_feature_heatmap(X_scaled, feature_names, labels, k_final, out_png, out_csv):
    scaled_df = pd.DataFrame(X_scaled, columns=feature_names)
    scaled_df["cluster"] = labels
    heatmap_df = scaled_df.groupby("cluster")[feature_names].mean().reindex(range(k_final)).fillna(0.0)
    heatmap_df.to_csv(out_csv, index=True)

    vmax = np.nanmax(np.abs(heatmap_df.values)) if heatmap_df.size else 1.0
    fig_w = min(24, max(10, 0.22 * heatmap_df.shape[1] + 4))
    fig_h = min(18, max(6, 0.5 * heatmap_df.shape[0] + 2))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(heatmap_df.values, aspect="auto", interpolation="nearest", cmap="bwr", vmin=-vmax, vmax=vmax)
    ax.set_xlabel("Feature", fontsize=GLOBAL_FS)
    ax.set_ylabel("Cluster", fontsize=GLOBAL_FS)
    ax.set_title("Cluster-Feature Heatmap (Standardized Means)", fontsize=GLOBAL_FS)
    ax.set_xticks(np.arange(heatmap_df.shape[1]))
    ax.set_xticklabels(heatmap_df.columns, rotation=45, ha="right", fontsize=max(7, GLOBAL_FS - 10))
    ax.set_yticks(np.arange(heatmap_df.shape[0]))
    ax.set_yticklabels([str(i) for i in heatmap_df.index], fontsize=max(8, GLOBAL_FS - 8))
    for sp in ax.spines.values():
        sp.set_linewidth(SPINE_LW / 2)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=max(8, GLOBAL_FS - 8))
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_four_metrics(metrics_df, k_final, out_png, inertia_label):
    fig_metrics, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs = axs.ravel()
    metric_specs = [
        ("inertia", inertia_label),
        ("silhouette", "Silhouette Score"),
        ("calinski_harabasz", "Calinski-Harabasz Index"),
        ("davies_bouldin", "Davies-Bouldin Score"),
    ]
    xticks = list(range(4, K_MAX + 1, 4)) or [4]

    for ax, (col, ylabel) in zip(axs, metric_specs):
        ax.plot(metrics_df["k"], metrics_df[col], marker="o", linewidth=CURVE_MEAN_LW, markersize=6)
        ax.set_xlabel("k", fontsize=max(12, GLOBAL_FS - 2), fontname="Arial")
        ax.set_ylabel(ylabel, fontsize=max(12, GLOBAL_FS - 4), fontname="Arial")
        ax.set_xticks(xticks)
        ax.tick_params(axis="both", labelsize=max(10, GLOBAL_FS - 6), width=SPINE_LW / 1.2, length=5)
        for sp in ax.spines.values():
            sp.set_linewidth(SPINE_LW / 1.2)
        if k_final in metrics_df["k"].values:
            y_val = metrics_df.loc[metrics_df["k"] == k_final, col].values[0]
            ax.scatter([k_final], [y_val], s=120, facecolors="none", edgecolors="red", linewidths=1.8)

    fig_metrics.tight_layout()
    fig_metrics.savefig(out_png, dpi=DPI)
    plt.close(fig_metrics)


def merge_with_extracted(extracted_df, result_df):
    try:
        if len(extracted_df) == len(result_df):
            merged = extracted_df.reset_index(drop=True).copy()
            merged["cluster"] = result_df["cluster"].values
            return merged

        common_cols = list(set(extracted_df.columns).intersection(set(result_df.columns)))
        if common_cols:
            return extracted_df.merge(result_df[["cluster"] + common_cols], on=common_cols, how="left")

        merged = extracted_df.reset_index(drop=True).copy()
        merged["cluster"] = np.nan
        take_n = min(len(merged), len(result_df))
        merged.loc[: take_n - 1, "cluster"] = result_df.loc[: take_n - 1, "cluster"].values
        print("Warning: row counts differ; clusters were assigned to the top matching rows only.")
        return merged
    except Exception as exc:
        print("Error while merging extracted and feature data; using feature table only. Error:", exc)
        return result_df.copy()


def export_clustered_outputs(result_df, merged, extracted_df, output_dir, prefix, k_final):
    clustered_output_xlsx = output_dir / f"{prefix}_clustered_curves_by_sheet.xlsx"

    with pd.ExcelWriter(clustered_output_xlsx, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="features_with_cluster", index=False)

        if merged is not None and "cluster" in merged.columns:
            cluster_list = sorted(merged["cluster"].dropna().unique().astype(int)) if merged["cluster"].dropna().size > 0 else []
            for cl in cluster_list:
                subset = merged[merged["cluster"] == cl].copy()
                subset.to_excel(writer, sheet_name=f"cluster_{cl}"[:31], index=False)

                curvenum_cols = detect_curve_columns(subset)
                if len(curvenum_cols) < 2:
                    print(f"{prefix} cluster {cl}: not enough numeric curve columns to plot ({len(curvenum_cols)} found)")
                    continue

                curves_array = subset[curvenum_cols].to_numpy(dtype=float)
                voltages, curves_array = infer_voltage_axis(curvenum_cols, curves_array, extracted_df)

                if curves_array.size == 0 or not np.isfinite(curves_array).any():
                    mean_df = pd.DataFrame({"voltage": voltages, "mean_curve": np.full_like(voltages, np.nan, dtype=float)})
                    medoid_df = pd.DataFrame({"voltage": voltages, "medoid_curve": np.full_like(voltages, np.nan, dtype=float)})
                    mean_df.to_excel(writer, sheet_name=f"cluster_{cl}_mean"[:31], index=False)
                    medoid_df.to_excel(writer, sheet_name=f"cluster_{cl}_center"[:31], index=False)
                    continue

                with np.errstate(invalid="ignore", divide="ignore"):
                    mean_curve = np.nanmean(curves_array, axis=0)
                medoid_curve, medoid_idx = compute_medoid_robust(curves_array)
                if medoid_idx < 0:
                    finite_rows = np.where(np.isfinite(curves_array).any(axis=1))[0]
                    if finite_rows.size > 0:
                        dists = np.linalg.norm(np.nan_to_num(curves_array[finite_rows] - mean_curve[None, :]), axis=1)
                        medoid_idx = int(np.argmin(dists))
                        medoid_curve = curves_array[medoid_idx].copy()
                    else:
                        medoid_curve = np.full_like(mean_curve, np.nan)

                pd.DataFrame({"voltage": voltages, "mean_curve": mean_curve}).to_excel(
                    writer, sheet_name=f"cluster_{cl}_mean"[:31], index=False
                )
                pd.DataFrame({"voltage": voltages, "medoid_curve": medoid_curve}).to_excel(
                    writer, sheet_name=f"cluster_{cl}_center"[:31], index=False
                )

                soh_list = subset["SOH"].to_numpy() if "SOH" in subset.columns else np.array([np.nan] * len(subset))
                soh_list = np.array([
                    np.nan if (s is None or (isinstance(s, float) and np.isnan(s))) else round(float(s), 1) for s in soh_list
                ], dtype=float)
                norm_fixed = mpl.colors.Normalize(vmin=0.75, vmax=1.0)

                fig1, ax1 = plt.subplots(figsize=(8, 4))
                try:
                    ax1.set_box_aspect(1)
                except Exception:
                    ax1.set_aspect("equal", adjustable="box")

                for idx_row, curve in enumerate(curves_array):
                    s = soh_list[idx_row] if len(soh_list) > idx_row else np.nan
                    if s is None or (isinstance(s, float) and np.isnan(s)):
                        base_rgba = mpl.colors.to_rgba("lightgray", 0.55)
                    else:
                        s_clamped = min(max(float(s), 0.75), 1.0)
                        base_rgba = USER_CMAP(norm_fixed(s_clamped))
                        base_rgba = (base_rgba[0], base_rgba[1], base_rgba[2], CURVE_RAW_ALPHA)
                    ax1.plot(voltages, curve, color=base_rgba, linewidth=CURVE_RAW_LW, alpha=CURVE_RAW_ALPHA, zorder=1)

                ax1.plot(voltages, mean_curve, color="black", linewidth=CURVE_MEAN_LW, alpha=0.95, zorder=3)
                if np.isfinite(medoid_curve).any():
                    ax1.plot(voltages, medoid_curve, color="black", linewidth=CURVE_MEDOID_LW, linestyle="--", alpha=0.95, zorder=4)

                ax1.set_xlabel("Voltage (V)", fontsize=GLOBAL_FS, fontname="Arial")
                ax1.set_ylabel("Capacity (raw)", fontsize=GLOBAL_FS, fontname="Arial")
                ax1.tick_params(axis="both", labelsize=GLOBAL_FS, width=SPINE_LW, length=6)
                for sp in ax1.spines.values():
                    sp.set_linewidth(SPINE_LW)
                ax1.set_xlim(0.0, 0.5)
                ax1.set_xticks(np.round(np.linspace(0.0, 0.5, 3), 2))
                ymin, ymax = ax1.get_ylim()
                ax1.set_yticks(np.linspace(ymin, ymax, 4))
                ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.2f}"))

                if "SOH" in subset.columns:
                    sm = mpl.cm.ScalarMappable(cmap=USER_CMAP, norm=norm_fixed)
                    sm.set_array([])
                    cbar = fig1.colorbar(sm, ax=ax1, pad=0.02, fraction=0.045)
                    cbar.ax.tick_params(length=0)
                    for sp in cbar.ax.spines.values():
                        sp.set_linewidth(SPINE_LW / 1.6)
                    cbar.ax.tick_params(labelsize=GLOBAL_FS)
                    cbar.set_label("SOH (clipped 0.75-1.0)", fontsize=GLOBAL_FS, fontname="Arial")

                plotfn = output_dir / f"{prefix}_cluster_{cl}_curves_raw_with_center.png"
                plt.subplots_adjust(right=0.88)
                fig1.savefig(plotfn, dpi=DPI, bbox_inches="tight")
                plt.close(fig1)

    print(f"Saved {prefix} clustered Excel to {clustered_output_xlsx}")


def run_algorithm(algorithm_name, X_pca, X_scaled, raw_feature_df, extracted_df, tsne_coords, output_dir):
    algo_dir = output_dir / algorithm_name
    algo_dir.mkdir(parents=True, exist_ok=True)

    def get_labels_for_k(k):
        if algorithm_name == "kmeans":
            model = KMeans(n_clusters=k, n_init=20 if k == K_FINAL else 5, random_state=RANDOM_STATE)
            labels = model.fit_predict(X_pca)
            inertia = float(model.inertia_)
            return labels, inertia
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(X_pca)
        inertia = compute_pseudo_inertia(X_pca, labels)
        return labels, inertia

    records = []
    for k in range(K_MIN, K_MAX + 1):
        print(f"[{algorithm_name}] Computing metrics for k={k} ...")
        labels_tmp, inertia = get_labels_for_k(k)
        try:
            sil = silhouette_score(X_pca, labels_tmp)
        except Exception:
            sil = np.nan
        try:
            cal = calinski_harabasz_score(X_pca, labels_tmp)
        except Exception:
            cal = np.nan
        try:
            db = davies_bouldin_score(X_pca, labels_tmp)
        except Exception:
            db = np.nan
        records.append({
            "k": k,
            "inertia": inertia,
            "silhouette": sil,
            "calinski_harabasz": cal,
            "davies_bouldin": db,
        })

    metrics_df = pd.DataFrame.from_records(records)
    metrics_csv = algo_dir / "k_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    chosen_k_elbow, metrics_with_distance = choose_k_by_elbow(metrics_df, bias_toward_larger_k=True, bias_strength=0.8)
    metrics_with_score_csv = algo_dir / "k_metrics_with_score.csv"
    metrics_with_distance.to_csv(metrics_with_score_csv, index=False)
    print(f"[{algorithm_name}] Elbow detection selected k={chosen_k_elbow} (final K is fixed to {K_FINAL})")

    inertia_label = "Inertia (SSE)" if algorithm_name == "kmeans" else "Inertia (Pseudo-SSE)"
    plot_four_metrics(metrics_df, K_FINAL, algo_dir / "elbow_k_inertia.png", inertia_label)

    final_labels, final_inertia = get_labels_for_k(K_FINAL)
    print(f"[{algorithm_name}] Final inertia: {final_inertia:.4f}")

    result_df = raw_feature_df.reset_index(drop=True).copy()
    result_df["cluster"] = final_labels
    result_df.to_excel(algo_dir / "features_with_cluster_labels.xlsx", index=False)

    tsne_df = pd.DataFrame({
        "tsne1": tsne_coords[:, 0],
        "tsne2": tsne_coords[:, 1],
        "cluster": final_labels,
    })
    tsne_df.to_csv(algo_dir / "tsne_2d_clusters.csv", index=False)

    cluster_cmap = build_cluster_cmap(K_FINAL)
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.scatter(
        tsne_coords[:, 0],
        tsne_coords[:, 1],
        c=final_labels,
        cmap=cluster_cmap,
        s=SCATTER_S,
        alpha=0.9,
        edgecolors=[SCATTER_EDGE_RGBA],
        linewidths=SCATTER_EDGE_LW_TSNE,
    )
    ax2.set_xlabel("tsne1", fontsize=GLOBAL_FS, fontname="Arial")
    ax2.set_ylabel("tsne2", fontsize=GLOBAL_FS, fontname="Arial")
    ax2.tick_params(axis="both", labelsize=GLOBAL_FS, width=SPINE_LW, length=6)
    for sp in ax2.spines.values():
        sp.set_linewidth(SPINE_LW)
    fig2.tight_layout()
    fig2.savefig(algo_dir / "tsne_2d_clusters.png", dpi=DPI)
    plt.close(fig2)

    save_cluster_feature_heatmap(
        X_scaled,
        list(raw_feature_df.columns),
        final_labels,
        K_FINAL,
        algo_dir / "cluster_feature_heatmap.png",
        algo_dir / "cluster_feature_heatmap.csv",
    )

    counts = [(final_labels == i).sum() for i in range(K_FINAL)]
    counts_df = pd.DataFrame({"cluster": list(range(K_FINAL)), "count": counts})
    counts_df.to_csv(algo_dir / "cluster_counts.csv", index=False)

    fig_bar, ax_bar = plt.subplots(figsize=(12, 6))
    colors = (USER_PALETTE * int(np.ceil(K_FINAL / len(USER_PALETTE))))[:K_FINAL]
    ax_bar.bar(range(K_FINAL), counts, color=colors, edgecolor="black", linewidth=SPINE_LW / 2)
    ax_bar.set_xlabel("Cluster", fontsize=GLOBAL_FS, fontname="Arial")
    ax_bar.set_ylabel("Count", fontsize=GLOBAL_FS, fontname="Arial")
    ax_bar.set_xticks(range(K_FINAL))
    ax_bar.set_xticklabels([str(i) for i in range(K_FINAL)], fontsize=GLOBAL_FS)
    max_count = max(counts) if counts else 0
    ax_bar.set_ylim(0, max(1, int(np.ceil(max_count * 1.05))))
    ax_bar.tick_params(axis="y", labelsize=GLOBAL_FS, width=SPINE_LW, length=6)
    ax_bar.tick_params(axis="x", labelsize=GLOBAL_FS, width=SPINE_LW, length=6)
    for sp in ax_bar.spines.values():
        sp.set_linewidth(SPINE_LW)
    fig_bar.tight_layout()
    fig_bar.savefig(algo_dir / "cluster_counts_bar.png", dpi=DPI)
    plt.close(fig_bar)

    merged = merge_with_extracted(extracted_df, result_df)
    export_clustered_outputs(result_df, merged, extracted_df, algo_dir, algorithm_name, K_FINAL)


def main():
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "clustering_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_path = find_input_file(script_dir, FEATURE_FILE_CANDIDATES, role="feature")
    extracted_path = find_input_file(script_dir, EXTRACTED_FILE_CANDIDATES, role="extracted")

    print(f"Feature workbook: {feature_path.name}")
    print(f"Extracted workbook: {extracted_path.name}")

    print("Loading feature sheet...")
    feat_df, _ = safe_read_excel_anysheet(feature_path, preferred_sheets=FEATURE_SHEET_CANDIDATES, fallback_idx=0)

    print("Loading extracted sheet...")
    extracted_df, _ = safe_read_excel_anysheet(extracted_path, preferred_sheets=EXTRACTED_SHEET_CANDIDATES, fallback_idx=0)

    feature_cols = [c for c in feat_df.columns if c not in ID_COLS]
    print(f"Using {len(feature_cols)} columns as features (IDs excluded: {ID_COLS})")

    data_df = feat_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    data_df = data_df.apply(lambda col: col.fillna(col.median()), axis=0)
    data_df = data_df.mask(data_df.abs() < TINY_THRESH, 0.0)

    nunique = data_df.nunique(dropna=True)
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        preview = f"{const_cols[:10]}{'...' if len(const_cols) > 10 else ''}"
        print(f"Removing {len(const_cols)} constant columns: {preview}")
        data_sel_df = data_df.drop(columns=const_cols).copy()
    else:
        data_sel_df = data_df.copy()

    if data_sel_df.shape[1] == 0:
        raise RuntimeError("No variable features available after removing constants.")

    print("Applying column-wise standardization before clustering...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data_sel_df.values)

    print(f"Running PCA to reach cumulative explained variance >= {PCA_VARIANCE_THRESHOLD} ...")
    try:
        pca = PCA(n_components=PCA_VARIANCE_THRESHOLD, svd_solver="full", random_state=RANDOM_STATE)
        X_pca = pca.fit_transform(X_scaled)
        explained = float(np.sum(pca.explained_variance_ratio_))
        print(f"PCA done: selected n_components={pca.n_components_} (explained variance: {explained:.4f})")
    except Exception as exc:
        print("PCA with variance threshold failed; using fallback. Error:", exc)
        pca = PCA(n_components=min(X_scaled.shape[0], X_scaled.shape[1]), random_state=RANDOM_STATE)
        X_pca = pca.fit_transform(X_scaled)
        print(f"PCA done: n_components={pca.n_components_}")

    save_pca_feature_heatmap(
        pca,
        list(data_sel_df.columns),
        output_dir / "pca_feature_heatmap.png",
        output_dir / "pca_feature_heatmap.csv",
    )

    print("Computing shared t-SNE coordinates from PCA space...")
    tsne2 = TSNE(n_components=2, random_state=RANDOM_STATE, init="pca")
    X_tsne2 = tsne2.fit_transform(X_pca)

    run_algorithm("kmeans", X_pca, X_scaled, data_sel_df, extracted_df, X_tsne2, output_dir)
    run_algorithm("hierarchical", X_pca, X_scaled, data_sel_df, extracted_df, X_tsne2, output_dir)

    print(f"All done. Check outputs at: {output_dir}")


if __name__ == "__main__":
    main()
