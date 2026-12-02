"""Optional labeled-target experiment on the archived 15-label split."""
import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import r2_score

from excel_protocol import finetune_split, workbook_index
from soh_inference import (
    ROUTE_THRESHOLDS, frozen_inputs, load_candidate, paper_predictions,
    prepare_candidate, route_inputs,
)
from soh_source import source_candidate_a_inputs


ROOT = Path(__file__).resolve().parent
RATES = {"A": 5e-7, "B": 5e-7, "C": 2e-3}


def set_mode(model, mode):
    model.requires_grad_(mode == "all")
    if mode == "all":
        return
    if mode == "first":
        for name in ("token_proj", "cnn"):
            if hasattr(model, name):
                getattr(model, name).requires_grad_(True)
                return
    linear = [layer for layer in model.net.modules() if isinstance(layer, nn.Linear)]
    linear[0 if mode == "first" else -1].requires_grad_(True)


def fine_tune(model, x, clusters, labels, manifest, lr, epochs, device):
    # Restore the split and batch shuffles used by the archived run.
    random.seed(42)
    torch.manual_seed(42)
    rng = np.random.RandomState(42)
    order = rng.permutation(len(manifest))
    n_val = int(0.2 * len(order))
    val, train = order[:n_val], order[n_val:]
    if set(val) != set(np.flatnonzero(manifest["split"] == "validation")):
        raise ValueError("The internal validation manifest does not match seed 42.")
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    clusters = torch.as_tensor(clusters, dtype=torch.long, device=device)
    labels = torch.as_tensor(labels, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
    history, best_state, best_val, wait = [], None, float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = train[rng.permutation(len(train))]
        for start in range(0, len(train), 64):
            rows = shuffled[start:start + 64]
            optimizer.zero_grad()
            estimate = model(x[rows], clusters[rows]).reshape(-1)
            nn.functional.mse_loss(estimate, labels[rows]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            estimate = model(x[val], clusters[val]).reshape(-1)
            rmse = nn.functional.mse_loss(estimate, labels[val]).item() ** 0.5
        scheduler.step(rmse)
        if rmse + 1e-6 < best_val:
            best_val, wait = rmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        history.append((epoch, rmse, wait))
        if epoch >= 15 and wait >= 30:
            break
    if best_state is None:
        raise ValueError("Fine-tuning produced no finite validation loss.")
    model.load_state_dict(best_state)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/finetune")
    parser.add_argument("--mode", choices=["all", "first", "last"], nargs="+", default=["all", "last", "first"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cpu", "cuda"))
    args = parser.parse_args()
    if not 1 <= args.epochs <= 60:
        parser.error("--epochs must be between 1 and 60")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    paper = paper_predictions()
    source_index = workbook_index("source")
    manifest, replay_rows = finetune_split(paper, source_index)
    labeled = manifest.loc[manifest.pool == "target", "sample_id"]
    paper = paper.set_index("sample_id", verify_integrity=True)
    source_book = pd.read_excel(ROOT / "Train-dataset_features_extracted.xlsx", sheet_name="dataset")
    if len(source_book) != len(source_index):
        raise ValueError("The source feature workbook and the raw source sheets disagree.")
    replay = source_book.iloc[replay_rows]
    source_a, source_clusters_a = source_candidate_a_inputs(ROOT)
    features, curves = frozen_inputs()
    clusters, scores = route_inputs(curves)
    index = pd.Index(features.sample_id)
    fit_ix = index.get_indexer(labeled)
    holdout = paper.drop(index=labeled)
    hold_ix = index.get_indexer(holdout.index)
    if min(fit_ix.min(), hold_ix.min()) < 0:
        raise ValueError("Unknown target sample ID.")
    routes = np.searchsorted(ROUTE_THRESHOLDS, np.asarray(scores)[hold_ix], side="right")
    if not np.array_equal(routes, holdout.adaptive_route):
        raise ValueError("Frozen and fine-tuning routes disagree.")
    comparison = holdout[["domain", "observed", "Adaptive"]].copy()
    metrics = []
    y = np.r_[paper.loc[labeled, "observed"], replay["SOH"]].astype("float32")
    for mode in args.mode:
        estimated = np.empty(len(holdout))
        for j, key in enumerate("ABC"):
            model, helper = load_candidate(key)
            x, c = prepare_candidate(key, features, curves, helper, clusters)
            if key == "A":
                replay_x, replay_c = source_a[replay_rows], source_clusters_a[replay_rows]
            else:
                raw_x = replay[helper["features"]].to_numpy(dtype=np.float32)
                # The archived replay standardized both operands in single precision.
                scaler = helper["scaler"]
                replay_x = (raw_x - scaler.mean_.astype(np.float32)) / scaler.scale_.astype(np.float32)
                replay_c = np.array([helper["cluster_map"][int(i)] for i in replay.cluster])
            model.to(device)
            set_mode(model, mode)
            history = fine_tune(model, np.vstack((x[fit_ix], replay_x)),
                                np.r_[c[fit_ix], replay_c], y, manifest,
                                RATES[key], args.epochs, device)
            pd.DataFrame(history, columns=["epoch", "val_rmse", "wait"]).to_csv(
                output / f"{mode}_{key}_training.csv", index=False)
            torch.save(model.cpu().state_dict(), output / f"{mode}_{key}.pt")
            model.to(device).eval()
            selected = np.flatnonzero(routes == j)
            with torch.inference_mode():
                # Preserve the archived canonical input order and 64-row inference batches.
                candidate = np.empty(len(x), dtype=np.float32)
                for start in range(0, len(x), 64):
                    block = slice(start, start + 64)
                    xx = torch.as_tensor(x[block], dtype=torch.float32, device=device)
                    cc = torch.as_tensor(c[block], dtype=torch.long, device=device)
                    candidate[block] = model(xx, cc).reshape(-1).cpu().numpy()
                estimated[selected] = candidate[hold_ix[selected]]
        comparison["FT " + mode] = estimated
    for name in ["Adaptive", *["FT " + mode for mode in args.mode]]:
        error = comparison[name] - comparison.observed
        metrics.append(dict(strategy=name, n=len(comparison), MAE=error.abs().mean(),
                            RMSE=np.sqrt(np.mean(error ** 2)), R2=r2_score(comparison.observed, comparison[name]),
                            MAPE_percent=100 * (error / comparison.observed).abs().mean()))
    comparison.to_csv(output / "paired_holdout1485_predictions.csv")
    pd.DataFrame(metrics).to_csv(output / "paired_holdout1485_metrics.csv", index=False)


if __name__ == "__main__":
    main()
