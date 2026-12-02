#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import argparse
import re
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker

plt.rcParams.update({'font.family': 'Arial'})

USER_COLORS = [
    "#C1282D", "#D75728", "#ED8622", "#F6B66B", "#FCE7CE",
    "#C9DFEF", "#5CA0CF", "#0D67A6", "#174263", "#211D1F"
]
TARGET_V = np.round(np.arange(0.05, 0.50 + 1e-9, 0.05), 8).tolist()
GLOBAL_GRID = np.round(np.arange(0.0, 0.51001, 0.01), 4)
SPEARMAN_FEATURES = [
    "Q_max", "Q_0.50", "Q_0.45", "Q_0.40", "d1_max_Q", "Q_q3", "Q_0.35",
    "d1_min_Q", "Q_mean", "Q_0.30", "Q_median", "Q_0.25", "Q_0.20", "Q_q1",
    "cluster", "SOH"
]
SPECIAL_INTERVAL_SHEETS = {"Source #1", "Source #2", "Target #2"}


def make_user_cmap(name="user_grad"):
    return mpl.colors.LinearSegmentedColormap.from_list(name, USER_COLORS)


def safe_sheetname(name: str) -> str:
    s = re.sub(r"[:\\/?*\[\]]", "_", str(name))
    return s[:31]


def safe_to_numeric(arr):
    return pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)


def interp_nans(x, xp):
    x = np.asarray(x, dtype=float)
    xp = np.asarray(xp, dtype=float)
    if np.all(np.isnan(x)):
        return x
    mask = np.isfinite(x)
    if mask.sum() == len(x):
        return x
    xp_good = xp[mask]
    x_good = x[mask]
    x_interp = np.interp(xp, xp_good, x_good)
    out = x.copy()
    out[~mask] = x_interp[~mask]
    return out


def savitzky_golay(y, window_size=31, order=3, deriv=0):
    if window_size % 2 != 1 or window_size < 1:
        raise ValueError("window_size must be a positive odd integer")
    if window_size < order + 2:
        raise ValueError("window_size is too small for the polynomial order")
    half = (window_size - 1) // 2
    A = np.zeros((window_size, order + 1))
    for i in range(-half, half + 1):
        for j in range(order + 1):
            A[i + half, j] = i ** j
    coeffs = np.linalg.pinv(A.T.dot(A)).dot(A.T)
    conv_coeffs = coeffs[deriv] * math.factorial(deriv)
    if len(y) < window_size:
        idx = np.arange(len(y))
        coefs = np.polyfit(idx, y, min(order, len(y) - 1))
        return np.polyval(coefs, idx)
    firstvals = y[0] - np.abs(y[1:half + 1][::-1] - y[0])
    lastvals = y[-1] + np.abs(y[-half - 1:-1][::-1] - y[-1])
    y_padded = np.concatenate([firstvals, y, lastvals])
    return np.convolve(y_padded, conv_coeffs[::-1], mode="valid")


def compute_ica_for_curve(V, Q, n_points=1000, smooth=True, sg_window=31, sg_order=3):
    V = np.asarray(V, dtype=float)
    Q = np.asarray(Q, dtype=float)
    mask = ~np.isnan(V) & ~np.isnan(Q)
    V = V[mask]
    Q = Q[mask]
    if len(V) < 5:
        return None

    sort_idx = np.argsort(V)
    V = V[sort_idx]
    Q = Q[sort_idx]
    V_grid = np.linspace(V.min(), V.max(), n_points)
    Q_interp = np.interp(V_grid, V, Q)

    if smooth:
        wl = sg_window
        if wl >= len(Q_interp):
            wl = len(Q_interp) - (1 - (len(Q_interp) % 2))
        if wl % 2 == 0:
            wl -= 1
        if wl < (sg_order + 2):
            wl = sg_order + 3 if (sg_order + 2) % 2 == 0 else sg_order + 2
        try:
            Q_smooth = savitzky_golay(Q_interp, window_size=wl, order=sg_order, deriv=0)
        except Exception:
            Q_smooth = Q_interp
    else:
        Q_smooth = Q_interp

    dQdV = np.gradient(Q_smooth, V_grid)
    try:
        wl2 = min(9, max(3, len(dQdV) // 20 * 2 + 1))
        if wl2 % 2 == 0:
            wl2 += 1
        dQdV_s = savitzky_golay(dQdV, window_size=wl2, order=2, deriv=0)
    except Exception:
        dQdV_s = dQdV

    return {"V_grid": V_grid, "Q_smooth": Q_smooth, "dQdV_smooth": dQdV_s}


def detect_voltage_columns(df):
    first_row = df.iloc[0]
    isnum = pd.to_numeric(first_row, errors="coerce").notnull()
    return list(np.where(isnum.values)[0])


def detect_soh_column(df, voltage_cols):
    candidate = None
    best_frac = 0
    n_data_rows = df.shape[0] - 1
    if n_data_rows <= 0:
        return None

    for col in df.columns:
        if int(col) in voltage_cols:
            continue
        col_vals = pd.to_numeric(df.iloc[1:, col], errors="coerce")
        frac = col_vals.notnull().mean()
        if frac < 0.5:
            continue
        mn = np.nanmin(col_vals)
        mx = np.nanmax(col_vals)
        if np.isfinite(mn) and np.isfinite(mx) and (mn >= -5) and (mx <= 200):
            if frac > best_frac:
                best_frac = frac
                candidate = col
    return candidate


def read_sheet_curves(df, voltage_cols, soh_col):
    voltages = pd.to_numeric(df.iloc[0, voltage_cols], errors="coerce").values.astype(float)
    data_rows = df.iloc[1:, voltage_cols]
    curves = []
    soh_list = []

    for i in range(data_rows.shape[0]):
        row = pd.to_numeric(data_rows.iloc[i].values, errors="coerce")
        if np.all(np.isnan(row)):
            continue
        curves.append(row.astype(float))
        if soh_col is not None:
            v = pd.to_numeric(df.iloc[1 + i, soh_col], errors="coerce")
            soh_list.append(np.nan if pd.isna(v) else float(v))
        else:
            soh_list.append(np.nan)
    return voltages, curves, soh_list


def sheet_minmax_normalize(arr):
    a = np.asarray(arr, dtype=float).copy()
    mask = ~np.isnan(a)
    if not np.any(mask):
        return a
    vmin = np.nanmin(a[mask])
    vmax = np.nanmax(a[mask])
    if np.isclose(vmax, vmin):
        a[mask] = 0.0
        return a
    a[mask] = (a[mask] - vmin) / (vmax - vmin)
    return a


def three_xticks_from_data(x_values, data_matrix_rows):
    arr = np.asarray(data_matrix_rows)
    if arr.ndim == 1:
        mask_any = ~np.isnan(arr)
    else:
        mask_any = np.any(~np.isnan(arr), axis=0)
    valid_idx = np.where(mask_any)[0]
    if valid_idx.size == 0:
        xmin, xmax = float(np.nanmin(x_values)), float(np.nanmax(x_values))
        return np.array([xmin, (xmin + xmax) / 2.0, xmax])
    first_idx = valid_idx[0]
    last_idx = valid_idx[-1]
    mid_idx = valid_idx[len(valid_idx) // 2]
    return np.array([x_values[first_idx], x_values[mid_idx], x_values[last_idx]])


def three_ticks_from_range(data_array):
    arr = np.asarray(data_array).flatten()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([0.0, 0.5, 1.0])
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    return np.array([vmin, (vmin + vmax) / 2.0, vmax])


def aggregate_selected_columns(values, matrix):
    if values.size == 0:
        return np.array([], dtype=float), np.empty((matrix.shape[0], 0), dtype=float)
    uniq_vals, first_idx = np.unique(values, return_index=True)
    order = np.argsort(first_idx)
    uniq_vals_ordered = uniq_vals[order]
    val_to_pos = {v: i for i, v in enumerate(uniq_vals_ordered)}
    groups = [[] for _ in range(len(uniq_vals_ordered))]
    for col_pos, v in enumerate(values):
        groups[val_to_pos[v]].append(col_pos)
    out = np.full((matrix.shape[0], len(uniq_vals_ordered)), np.nan, dtype=float)
    for j, cols in enumerate(groups):
        out[:, j] = np.nanmean(matrix[:, cols], axis=1)
    return np.asarray(uniq_vals_ordered, dtype=float), out


def get_voltage_ranges(sheet_name):
    if sheet_name in SPECIAL_INTERVAL_SHEETS:
        return 3.0, 3.51, 3.0, 3.5

    sheet_lower = str(sheet_name).lower()
    is_lfp_like = ("lfp" in sheet_lower) or (sheet_name == "LFP-D_CH_1_33")
    is_dna = ("d-na" in sheet_lower) or ("d_na" in sheet_lower)
    if is_lfp_like or is_dna:
        return 3.0, 3.51, 3.0, 3.5
    return 3.5, 4.01, 3.5, 4.0


def build_feature_rows(extracted_records, target_v):
    rows = []
    V = np.asarray(GLOBAL_GRID, dtype=float)
    for rec in extracted_records:
        Q_raw = np.full(len(V), np.nan, dtype=float)
        caps = np.asarray(rec["caps_norm_for_saving"], dtype=float)
        n_put = min(len(V), len(caps))
        if n_put > 0:
            Q_raw[:n_put] = caps[:n_put]
        if np.all(np.isnan(Q_raw)):
            continue

        Q = interp_nans(Q_raw, V)

        try:
            d1 = np.gradient(Q, V)
            d2 = np.gradient(d1, V)
        except Exception:
            d1 = np.full_like(Q, np.nan)
            d2 = np.full_like(Q, np.nan)

        Q_targets = np.interp(target_v, V, Q)
        d1_targets = np.interp(target_v, V, d1)
        d2_targets = np.interp(target_v, V, d2)

        feat = {
            "sheet": rec["sheet"],
            "curve_id_in_sheet": rec["curve_id_in_sheet"],
            "SOH": rec["soh"],
            "cluster": np.nan,
            "Q_mean": float(np.nanmean(Q_targets)),
            "Q_std": float(np.nanstd(Q_targets, ddof=0)),
            "Q_max": float(np.nanmax(Q_targets)),
            "Q_min": float(np.nanmin(Q_targets)),
            "Q_median": float(np.nanmedian(Q_targets)),
            "Q_q1": float(np.nanpercentile(Q_targets, 25)),
            "Q_q3": float(np.nanpercentile(Q_targets, 75)),
            "d1_mean": float(np.nanmean(d1_targets)),
            "d1_std": float(np.nanstd(d1_targets, ddof=0)),
        }

        if np.all(np.isnan(d1_targets)):
            feat.update({
                "d1_max": np.nan, "d1_max_V": np.nan, "d1_max_Q": np.nan,
                "d1_min": np.nan, "d1_min_V": np.nan, "d1_min_Q": np.nan,
                "d1_median": np.nan, "d1_median_V": np.nan, "d1_median_Q": np.nan,
            })
        else:
            idx_max = int(np.nanargmax(d1_targets))
            idx_min = int(np.nanargmin(d1_targets))
            d1_median_val = float(np.nanmedian(d1_targets))
            idx_med = int(np.nanargmin(np.abs(d1_targets - d1_median_val)))
            feat.update({
                "d1_max": float(d1_targets[idx_max]),
                "d1_max_V": float(target_v[idx_max]),
                "d1_max_Q": float(Q_targets[idx_max]),
                "d1_min": float(d1_targets[idx_min]),
                "d1_min_V": float(target_v[idx_min]),
                "d1_min_Q": float(Q_targets[idx_min]),
                "d1_median": float(d1_targets[idx_med]),
                "d1_median_V": float(target_v[idx_med]),
                "d1_median_Q": float(Q_targets[idx_med]),
            })

        for i, v in enumerate(target_v):
            feat[f"Q_{v:.2f}"] = float(Q_targets[i]) if np.isfinite(Q_targets[i]) else np.nan
            feat[f"dQdV_{v:.2f}"] = float(d1_targets[i]) if np.isfinite(d1_targets[i]) else np.nan
            feat[f"d2QdV2_{v:.2f}"] = float(d2_targets[i]) if np.isfinite(d2_targets[i]) else np.nan

        rows.append(feat)
    return rows


def save_extracted_table(records, outfile):
    first_row = ["sheet", "curve_id_in_sheet"] + [float(f"{v:.4f}") for v in GLOBAL_GRID] + ["SOH"]
    data_rows = [first_row]
    for rec in records:
        row = [""] * (2 + len(GLOBAL_GRID) + 1)
        row[0] = rec["sheet"]
        row[1] = rec["curve_id_in_sheet"]
        caps = np.asarray(rec["caps_norm_for_saving"], dtype=float)
        n_put = min(len(GLOBAL_GRID), len(caps))
        for i in range(n_put):
            row[2 + i] = float(caps[i]) if np.isfinite(caps[i]) else np.nan
        row[-1] = rec["soh"]
        data_rows.append(row)
    pd.DataFrame(data_rows).to_excel(outfile, sheet_name="extracted_all", header=False, index=False)


def main(args):
    script_dir = Path(__file__).resolve().parent
    infile = script_dir / args.input
    if not infile.exists():
        raise FileNotFoundError(f"Input file not found: {infile}")

    images_dir = script_dir / "images"
    excel_dir = script_dir / "excel"
    images_dir.mkdir(parents=True, exist_ok=True)
    excel_dir.mkdir(parents=True, exist_ok=True)

    out_base = infile.stem
    xls = pd.ExcelFile(infile, engine="openpyxl")
    cmap = make_user_cmap() if args.cmap is None else plt.get_cmap(args.cmap)

    figsize = (6, 6)
    dpi = 600
    line_alpha = 0.9
    line_width = 0.9
    spine_lw = 2.5
    tick_length = 12
    tick_width = 2.5
    norm = mpl.colors.Normalize(vmin=0.75, vmax=1.0)

    all_extracted_records = []

    print(f"[Start] Processing file: {infile.name}")
    for sheet in xls.sheet_names:
        print(f"[Sheet] {sheet}")
        df_raw = pd.read_excel(xls, sheet_name=sheet, header=None, engine="openpyxl")
        if df_raw.dropna(how="all").shape[0] == 0:
            print("  Skip empty sheet")
            continue

        voltage_cols = detect_voltage_columns(df_raw)
        if len(voltage_cols) == 0:
            print("  Skip: no voltage columns detected")
            continue

        soh_col = None
        if args.soh_col is not None:
            try:
                soh_col = int(args.soh_col)
            except Exception:
                soh_col = args.soh_col
            if soh_col not in df_raw.columns:
                soh_col = None

        if soh_col is None:
            soh_col = detect_soh_column(df_raw, voltage_cols)
            if soh_col is None:
                print("  SOH column not found; SOH will be NaN")
            else:
                print(f"  SOH column detected: {soh_col}")

        voltages, curves, soh_list = read_sheet_curves(df_raw, voltage_cols, soh_col)
        if len(curves) == 0:
            print("  Skip: no valid curves")
            continue

        if len(voltages) > 1 and not np.all(np.diff(voltages) > 0):
            sidx = np.argsort(voltages)
            voltages = voltages[sidx]
            curves = [c[sidx] for c in curves]

        curves_array = np.array(curves)
        curves_norm_array = sheet_minmax_normalize(curves_array)
        safe_name = safe_sheetname(sheet)

        fig1, ax1 = plt.subplots(figsize=figsize)
        for idx, curve in enumerate(curves_norm_array):
            s = soh_list[idx]
            color = "lightgray" if np.isnan(s) else cmap(norm(float(s)))
            ax1.plot(voltages, curve, color=color, linewidth=line_width, alpha=line_alpha)
        ax1.set_xticks(three_xticks_from_data(voltages, curves_norm_array))
        ax1.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        ax1.set_yticks(three_ticks_from_range(curves_norm_array))
        ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        try:
            ax1.set_box_aspect(1)
        except Exception:
            ax1.set_aspect("equal", adjustable="box")
        for sp in ["top", "right", "left", "bottom"]:
            ax1.spines[sp].set_linewidth(spine_lw)
        ax1.tick_params(axis="x", labelbottom=True, length=tick_length, width=tick_width, direction="out")
        ax1.tick_params(axis="y", labelleft=True, length=tick_length, width=tick_width, direction="out")
        fig1.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.08)
        fig1.savefig(images_dir / f"{out_base}_{safe_name}_curves_normalized.png", dpi=dpi)
        plt.close(fig1)

        common_Vg = None
        dqdv_list = []
        valid_ica_orig_indices = []
        for cid, curve in enumerate(curves):
            ica_res = compute_ica_for_curve(
                voltages,
                curve,
                n_points=args.n_points,
                smooth=not args.no_smooth,
                sg_window=args.sg_window,
                sg_order=args.sg_order,
            )
            if ica_res is None:
                continue
            Vg = ica_res["V_grid"]
            dQdV_s = ica_res["dQdV_smooth"]
            if common_Vg is None:
                common_Vg = Vg
            elif not np.allclose(common_Vg, Vg):
                dQdV_s = np.interp(common_Vg, Vg, dQdV_s, left=np.nan, right=np.nan)
            dqdv_list.append(dQdV_s)
            valid_ica_orig_indices.append(cid)

        if dqdv_list:
            dqdv_norm_array = sheet_minmax_normalize(np.vstack(dqdv_list))
            fig2, ax2 = plt.subplots(figsize=figsize)
            for idx_local in range(dqdv_norm_array.shape[0]):
                orig_idx = valid_ica_orig_indices[idx_local]
                s = soh_list[orig_idx]
                color = "lightgray" if np.isnan(s) else cmap(norm(float(s)))
                ax2.plot(common_Vg, dqdv_norm_array[idx_local], color=color, linewidth=line_width, alpha=line_alpha)
            ax2.set_xticks(three_xticks_from_data(common_Vg, dqdv_norm_array))
            ax2.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
            ax2.set_yticks(three_ticks_from_range(dqdv_norm_array))
            ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
            try:
                ax2.set_box_aspect(1)
            except Exception:
                ax2.set_aspect("equal", adjustable="box")
            for sp in ["top", "right", "left", "bottom"]:
                ax2.spines[sp].set_linewidth(spine_lw)
            ax2.tick_params(axis="x", labelbottom=True, length=tick_length, width=tick_width, direction="out")
            ax2.tick_params(axis="y", labelleft=True, length=tick_length, width=tick_width, direction="out")
            fig2.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.08)
            fig2.savefig(images_dir / f"{out_base}_{safe_name}_ICA_dQdV.png", dpi=dpi)
            plt.close(fig2)

        low_save, high_save, low_plot, high_plot = get_voltage_ranges(sheet)
        print(f"  Interval for {sheet}: save {low_save:.2f}-{high_save:.2f} V, plot {low_plot:.2f}-{high_plot:.2f} V")

        sel_mask_save = (voltages >= low_save) & (voltages <= high_save)
        sel_mask_plot = (voltages >= low_plot) & (voltages <= high_plot)
        sel_vs_save = voltages[sel_mask_save]
        sel_vs_plot = voltages[sel_mask_plot]

        sel_vs_unique_save = np.array([], dtype=float)
        sel_norm_unique_save = np.empty((curves_array.shape[0], 0), dtype=float)
        sel_vs_unique_plot = np.array([], dtype=float)
        sel_norm_unique_plot = np.empty((curves_array.shape[0], 0), dtype=float)

        if sel_vs_save.size > 0:
            sel_vs_unique_save, sel_norm_unique_save = aggregate_selected_columns(
                sel_vs_save,
                curves_norm_array[:, sel_mask_save],
            )

        if sel_vs_plot.size > 0:
            sel_vs_unique_plot, sel_norm_unique_plot = aggregate_selected_columns(
                sel_vs_plot,
                curves_norm_array[:, sel_mask_plot],
            )

            fig3, ax3 = plt.subplots(figsize=figsize)
            for idx_row in range(sel_norm_unique_plot.shape[0]):
                s = soh_list[idx_row]
                color = "lightgray" if np.isnan(s) else cmap(norm(float(s)))
                ax3.plot(sel_vs_unique_plot, sel_norm_unique_plot[idx_row, :], color=color, linewidth=line_width, alpha=line_alpha)
            ax3.set_xticks(three_xticks_from_data(sel_vs_unique_plot, sel_norm_unique_plot))
            ax3.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
            ax3.set_yticks(three_ticks_from_range(sel_norm_unique_plot))
            ax3.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
            try:
                ax3.set_box_aspect(1)
            except Exception:
                ax3.set_aspect("equal", adjustable="box")
            for sp in ["top", "right", "left", "bottom"]:
                ax3.spines[sp].set_linewidth(spine_lw)
            ax3.tick_params(axis="x", labelbottom=True, length=tick_length, width=tick_width, direction="out")
            ax3.tick_params(axis="y", labelleft=True, length=tick_length, width=tick_width, direction="out")
            fig3.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.08)
            fig3.savefig(images_dir / f"{out_base}_{safe_name}_extracted_normalized_plotrange.png", dpi=dpi)
            plt.close(fig3)

        if sel_vs_unique_save.size > 0:
            for cid in range(sel_norm_unique_save.shape[0]):
                all_extracted_records.append({
                    "sheet": sheet,
                    "curve_id_in_sheet": int(cid),
                    "sel_vs": sel_vs_unique_save.copy(),
                    "caps_norm_for_saving": sel_norm_unique_save[cid].copy(),
                    "soh": np.nan if np.isnan(soh_list[cid]) else float(soh_list[cid]),
                })

    if not all_extracted_records:
        print("[Done] No extracted records were generated.")
        return

    extracted_outfile = excel_dir / f"{out_base}_extracted_only_intervals.xlsx"
    save_extracted_table(all_extracted_records, extracted_outfile)
    print(f"[Saved] Extracted table: {extracted_outfile}")

    feature_rows = build_feature_rows(all_extracted_records, TARGET_V)
    if feature_rows:
        features_df = pd.DataFrame(feature_rows)
        features_outfile = excel_dir / f"{out_base}_features.xlsx"
        features_df.to_excel(features_outfile, index=False)
        print(f"[Saved] Feature table: {features_outfile}")

        selected_columns = [col for col in SPEARMAN_FEATURES if col in features_df.columns]
        spearman_df = features_df[selected_columns].copy()
        for col in SPEARMAN_FEATURES:
            if col not in spearman_df.columns:
                spearman_df[col] = np.nan
        spearman_df = spearman_df[SPEARMAN_FEATURES]
        spearman_outfile = excel_dir / f"{out_base}_spearman_selected_features.xlsx"
        spearman_df.to_excel(spearman_outfile, index=False)
        print(f"[Saved] Spearman-selected feature table: {spearman_outfile}")
        print("[Note] The 'cluster' column is created as NaN because no clustering step is defined in this script.")

    print(f"[Done] Images saved to: {images_dir}")
    print(f"[Done] Excel files saved to: {excel_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process one workbook in the same folder as this script.")
    parser.add_argument("--input", "-i", default="All-dataset.xlsx", help="Workbook name in the same folder as this script")
    parser.add_argument("--cmap", default=None, help="Optional matplotlib colormap name")
    parser.add_argument("--soh-col", default=None, help="Optional SOH column index")
    parser.add_argument("--n-points", dest="n_points", type=int, default=1000, help="Interpolation points for ICA")
    parser.add_argument("--sg-window", dest="sg_window", type=int, default=31, help="Savitzky-Golay window size")
    parser.add_argument("--sg-order", dest="sg_order", type=int, default=3, help="Savitzky-Golay polynomial order")
    parser.add_argument("--no-smooth", action="store_true", help="Disable capacity smoothing before ICA")
    main(parser.parse_args())
