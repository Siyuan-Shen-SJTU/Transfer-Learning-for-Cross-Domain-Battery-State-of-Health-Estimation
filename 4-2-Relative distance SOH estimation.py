"""Predict SOH with seven strategies, export their metrics and draw the two manuscript panels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from soh_inference import (
    CURVE_COLUMNS, FEATURES, ROOT, metric_table, paper_predictions, predict_strategies, workbook_predictions,
)

STRATEGIES = {
    "Fixed A": "Model A", "Fixed B": "Model B", "Fixed C": "Model C",
    "Pure random": "Random", "Uniform average": "Uniform",
    "Interval soft": "Soft", "Adaptive": "Adaptive",
}
BLUE, PINK, RED = "#3996bc", "#f0b5b7", "#d75f58"


def save(figure, directory, name):
    for extension in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(figure)


def strategy_bars(frame, directory):
    observed = frame["observed"].to_numpy()
    residual = frame[list(STRATEGIES)].to_numpy() - observed[:, None]
    metrics = (
        np.abs(residual).mean(axis=0) * 100,
        np.sqrt(np.mean(residual ** 2, axis=0)) * 100,
        [r2_score(observed, frame[name]) for name in STRATEGIES],
    )
    fig, ax = plt.subplots(figsize=(9.2, 2.8), layout="constrained")
    right = ax.twinx()
    positions = np.arange(len(STRATEGIES))
    legend = []
    ax.set_ylim(0, np.max(metrics[:2]) * 1.23)
    right.set_ylim(min(0, min(metrics[2]) - 0.08), 1.15)
    right.set_yticks(np.arange(0, 1.01, 0.2))
    for j, (values, axis, label, color) in enumerate(zip(
        metrics, (ax, ax, right), ("MAE", "RMSE", "R²"), (BLUE, PINK, RED)
    )):
        bars = axis.bar(positions + (j - 1) * 0.25, values, 0.22, color=color, label=label)
        axis.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        legend.append(bars)
    ax.set_xticks(positions, list(STRATEGIES.values()))
    ax.set_ylabel("SOH error (pp)")
    right.set_ylabel("R²")
    ax.legend(legend, ["MAE", "RMSE", "R²"], loc="upper center", ncol=3,
              frameon=False, bbox_to_anchor=(0.5, 1.22))
    save(fig, directory, "seven_strategies")


def adaptive_scatter(frame, directory):
    x = frame["observed"].to_numpy()
    y = frame["Adaptive"].to_numpy()
    limits = (min(x.min(), y.min()) - 0.005, max(x.max(), y.max()) + 0.005)
    fig = plt.figure(figsize=(5.1, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 5], width_ratios=[5, 1],
                            wspace=0.02, hspace=0.02)
    ax = fig.add_subplot(grid[1, 0])
    top = fig.add_subplot(grid[0, 0], sharex=ax)
    right = fig.add_subplot(grid[1, 1], sharey=ax)
    bins = np.linspace(*limits, 28)
    top.hist(x, bins=bins, color=BLUE, alpha=0.8)
    right.hist(y, bins=bins, color=PINK, orientation="horizontal")
    top.axis("off")
    right.axis("off")
    ax.plot(limits, limits, color="0.30", linewidth=1, linestyle="--", zorder=0)
    for domain, group in frame.groupby("domain", sort=False):
        colors = {"LCO target": BLUE, "NFM target": PINK, "NCA target": RED}
        ax.scatter(group["observed"], group["Adaptive"], s=9, alpha=0.65,
                   color=colors.get(domain, "0.4"), linewidth=0.2, edgecolor="black",
                   label=domain)
    error = y - x
    ax.text(0.035, 0.97, f"Adaptive\nR² = {r2_score(x, y):.4f}\n"
            f"RMSE = {np.sqrt(np.mean(error ** 2)):.4f}\n"
            f"MAE = {np.mean(abs(error)):.4f}\nN = {len(frame):,}",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.set(xlabel="Observed SOH", ylabel="Estimated SOH", xlim=limits, ylim=limits)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.legend(loc="lower right", frameon=False, fontsize=8, handletextpad=0.15)
    save(fig, directory, "adaptive_observed_vs_estimated")


def read_table(path, columns):
    reader = pd.read_excel if path.suffix.lower() == ".xlsx" else pd.read_csv
    return reader(path, usecols=columns, dtype={"sample_id": str})


def custom_predictions(path, label_path, seed):
    columns = ["sample_id", "domain", *FEATURES, *CURVE_COLUMNS]
    feature_rows = read_table(path, columns)
    if feature_rows[["sample_id", "domain"]].isna().any().any():
        raise ValueError("Each custom row must supply both its sample ID and domain.")
    frame = predict_strategies(feature_rows, feature_rows[CURVE_COLUMNS].to_numpy(), seed=seed)
    if label_path is not None:
        labels = read_table(label_path, ["sample_id", "observed"])
        if set(labels.sample_id) != set(frame.sample_id):
            raise ValueError("The custom input and its label file must have the same sample IDs.")
        frame = frame.merge(labels, on="sample_id", validate="one_to_one", sort=False)
    return frame


def export(cohort, frame, output):
    metrics = metric_table(frame) if "observed" in frame else None
    frame.to_csv(output / f"{cohort}_predictions.csv", index=False)
    if metrics is not None:
        metrics.to_csv(output / f"{cohort}_metrics.csv", index=False)
        print(cohort)
        print(metrics.loc[metrics.domain == "All target"].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--input", type=Path, help="Optional CSV or XLSX with sample_id, domain, "
                        "14 descriptors and qv_00 through qv_50. Default: the root Excel workbooks.")
    parser.add_argument("--labels", type=Path, help="Optional CSV or XLSX with sample_id and observed "
                        "for --input. Omit for unlabeled inference.")
    parser.add_argument("--seed", type=int, default=42, help="Random strategy seed.")
    parser.add_argument("--threads", type=int, default=2, help="Number of CPU inference threads.")
    args = parser.parse_args()
    if args.threads < 1 or (args.labels and not args.input):
        parser.error("--threads must be positive and --labels requires --input.")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.input is None:
        full = workbook_predictions(seed=args.seed)
        frame = paper_predictions(seed=args.seed, full_predictions=full)
        export("paper1500", frame, args.output)
        export("target3984", full, args.output)
    else:
        frame = custom_predictions(args.input, args.labels, args.seed)
        export("custom", frame, args.output)
    if "observed" in frame and frame.observed.nunique() > 1:
        figures = args.output / "figures"
        figures.mkdir(exist_ok=True)
        strategy_bars(frame, figures)
        adaptive_scatter(frame, figures)
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
