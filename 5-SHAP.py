"""Feature SHAP for the frozen expert chosen by the adaptive router on each target sample.

The selected expert and its cluster embedding are held fixed during perturbations.
The 14 descriptors are the players. The attribution does not include a change of
expert, the routing score, or a change of cluster. Values are in SOH fractions.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soh_inference import (
    ROUTE_THRESHOLDS, frozen_inputs, load_candidate, paper_predictions,
    prepare_candidate, route_inputs,
)


ROOT = Path(__file__).resolve().parent
EXPERTS = ("A", "B", "C")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def predict(model, rows, cluster, batch_size=64):
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            x = torch.as_tensor(rows[start:start + batch_size], dtype=torch.float32)
            c = torch.full((len(x),), int(cluster), dtype=torch.long)
            predictions.append(model(x, c).reshape(-1).detach().cpu().numpy())
    result = np.concatenate(predictions).astype(np.float64)
    if not np.isfinite(result).all() or len(result) != len(rows):
        raise ValueError("Invalid expert output on a SHAP perturbation.")
    return result


def permutation_shap(model, x, cluster, background, n_permutations, rng):
    """Empirical interventional SHAP, sampled via forward and reverse permutations."""
    dimensions = len(x)
    base = predict(model, background, cluster).mean()
    predicted = predict(model, x[None, :], cluster)[0]
    phi = np.zeros(dimensions, dtype=np.float64)
    for _ in range(n_permutations):
        perm = rng.permutation(dimensions)
        for order in (perm, perm[::-1]):
            # Each donor supplies all missing coordinates jointly. Insert target
            # coordinates in this order; marginal increments telescope by design.
            paths = np.repeat(background[:, None, :], dimensions + 1, axis=1)
            for step, feature in enumerate(order, start=1):
                paths[:, step:, feature] = x[feature]
            outputs = predict(model, paths.reshape(-1, dimensions), cluster)
            increments = np.diff(outputs.reshape(len(background), dimensions + 1), axis=1)
            phi[order] += increments.mean(axis=0)
    phi /= 2 * n_permutations
    if abs(base + phi.sum() - predicted) > 1e-5:
        raise ValueError("SHAP base value and contributions do not reconstruct the prediction.")
    return predicted, base, phi


def plots(output, attribution, importance, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domains = list(pd.unique(attribution["domain"]))
    fig, axes = plt.subplots(1, len(domains), squeeze=False,
                             figsize=(4.5 * len(domains), 5), constrained_layout=True)
    for ax, domain in zip(axes[0], domains):
        group = importance.loc[importance["domain"] == domain].sort_values("mean_abs_shap")
        ax.barh(group["feature"], group["mean_abs_shap"], color="#378FB4")
        ax.set(xlabel="Mean |SHAP value| (SOH fraction)", title=domain)
    fig.savefig(output / "feature_importance.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(domains), squeeze=False,
                             figsize=(4.5 * len(domains), 5), constrained_layout=True)
    maximum = np.abs(attribution[names].to_numpy()).max()
    limit = maximum if maximum > 0 else 1
    for ax, domain in zip(axes[0], domains):
        group = attribution.loc[attribution["domain"] == domain]
        image = ax.imshow(group[names].to_numpy().T, cmap="RdBu_r", aspect="auto",
                          interpolation="nearest", vmin=-limit, vmax=limit)
        ax.set(title=domain, xlabel="Explained sample", yticks=range(len(names)), yticklabels=names)
    fig.colorbar(image, ax=axes[0].tolist(), label="SHAP value (SOH fraction)", shrink=0.8)
    fig.savefig(output / "feature_heatmap.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/shap")
    parser.add_argument("--samples-per-domain", type=positive_int, default=8)
    parser.add_argument("--background-per-domain", type=positive_int, default=4)
    parser.add_argument("--permutations", type=positive_int, default=4,
                        help="Number of random forward/reverse permutation pairs per sample.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    source, curves = frozen_inputs()
    cohort = paper_predictions()
    index = pd.Index(source["sample_id"].astype(str))
    if not index.is_unique or not cohort["sample_id"].is_unique or cohort.empty:
        raise ValueError("Sample IDs must be unique and the cohort nonempty.")
    cohort["position"] = index.get_indexer(cohort["sample_id"])
    if (cohort["position"] < 0).any():
        raise ValueError("One or more prediction IDs are missing from the feature data.")
    if not np.array_equal(cohort["domain"], source.iloc[cohort["position"]]["domain"]):
        raise ValueError("The cohort and source assign a sample ID to different domains.")

    rng = np.random.default_rng(args.seed)
    models = {}
    donors = []
    details = []
    importance_rows = []
    feature_names = None
    for domain, group in cohort.groupby("domain", sort=False):
        sample_rows = np.sort(rng.choice(len(group), min(len(group), args.samples_per_domain),
                                         replace=False))
        donor_rows = np.sort(rng.choice(len(group), min(len(group), args.background_per_domain),
                                        replace=False))
        chosen = group.iloc[sample_rows]
        background = group.iloc[donor_rows]
        donors.extend(background[["domain", "sample_id"]].to_dict("records"))
        positions = np.r_[chosen["position"], background["position"]].astype(int)
        frame = source.iloc[positions].reset_index(drop=True)
        selected_curves = curves[positions]
        public_clusters, scores = route_inputs(selected_curves)
        if not np.allclose(scores[:len(chosen)], chosen["score"], rtol=0, atol=2e-8):
            raise ValueError(f"Routing scores differ from the frozen Excel-based inference in {domain}.")
        routes = np.searchsorted(ROUTE_THRESHOLDS, scores[:len(chosen)], side="right")
        if not np.array_equal(routes, chosen["adaptive_route"]):
            raise ValueError(f"Selected experts differ from the frozen Excel-based inference in {domain}.")
        values = []
        for local, row in enumerate(chosen.to_dict("records")):
            route_id = int(row["adaptive_route"])
            if route_id not in (0, 1, 2):
                raise ValueError(f"Invalid route for {row['sample_id']}.")
            name = EXPERTS[route_id]
            if name not in models:
                models[name] = load_candidate(name)
            model, helper = models[name]
            model.eval()
            names = list(helper["features"])
            if feature_names is None:
                feature_names = names
            if names != feature_names:
                raise ValueError("Expert feature orders disagree.")
            ids = np.r_[local, len(chosen):len(positions)]
            x, clusters = prepare_candidate(name, frame.iloc[ids], selected_curves[ids],
                                            helper, public_clusters[ids])
            predicted, base, phi = permutation_shap(model, x[0], clusters[0], x[1:],
                                                     args.permutations, rng)
            for column in (f"Fixed {name}", "Adaptive"):
                if not np.isclose(predicted, row[column], rtol=0, atol=1e-5):
                    raise ValueError(f"{row['sample_id']} disagrees with the frozen {column} prediction.")
            details.append(dict(sample_id=row["sample_id"], domain=domain, expert=name,
                                expert_cluster_index=int(clusters[0]), base_value=base,
                                prediction=predicted, reconstruction_error=base + phi.sum() - predicted,
                                **dict(zip(names, phi))))
            values.append(phi)
        means = np.abs(values).mean(axis=0)
        for feature, mean in zip(feature_names, means):
            importance_rows.append(dict(domain=domain, feature=feature, mean_abs_shap=mean,
                                        explained_samples=len(chosen)))
    attribution = pd.DataFrame(details)
    importance = pd.DataFrame(importance_rows)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    attribution.to_csv(output / "feature_shap.csv", index=False)
    importance.to_csv(output / "feature_importance.csv", index=False)
    pd.DataFrame(donors).to_csv(output / "background_samples.csv", index=False)
    plots(output, attribution, importance, feature_names)
    metadata = dict(scope="14 descriptors, conditioned on the observed expert and its cluster",
                    algorithm="empirical interventional permutation SHAP, paired forward and reverse",
                    background="uniform sample without replacement from the same domain and cohort",
                    seed=args.seed, permutation_pairs=args.permutations,
                    prediction_source="Frozen candidates evaluated from the root Excel workbooks", explained=len(attribution),
                    max_abs_reconstruction_error=float(attribution["reconstruction_error"].abs().max()))
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Explained {len(attribution)} samples. Results: {output}")


if __name__ == "__main__":
    main()
