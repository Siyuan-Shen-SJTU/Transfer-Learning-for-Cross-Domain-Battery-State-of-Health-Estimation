"""Excel inputs, cluster-conditioned candidate inference and target-cohort scoring."""
import hashlib
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from excel_protocol import paper_manifest, workbook_index
from soh_models import DomainClassifier, SOHNet_Token, SourceRegressor


ROOT = Path(__file__).resolve().parent
ROUTE_THRESHOLDS = (0.11, 0.33)
SOFT_TEMPERATURE = 0.11
FEATURES = [
    "Q_max", "Q_0.50", "Q_0.45", "Q_0.40", "d1_max_Q", "Q_q3", "Q_0.35",
    "d1_min_Q", "Q_mean", "Q_0.30", "Q_median", "Q_0.25", "Q_0.20", "Q_q1",
]
CURVE_COLUMNS = [f"qv_{i:02d}" for i in range(51)]
STRATEGIES = ("Fixed A", "Fixed B", "Fixed C", "Pure random", "Uniform average",
              "Interval soft", "Adaptive")


def _root(root):
    return ROOT if root is None else Path(root)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _curve_table(root):
    offsets = np.arange(51) / 100
    curve_table = pd.read_excel(root / "Test-dataset.xlsx", usecols=range(51))
    if not np.allclose(curve_table.columns.to_numpy(float), offsets, rtol=0, atol=1e-8):
        raise ValueError("The curve workbook must have 51 ordered columns from 0 to 0.50 V.")
    return curve_table.to_numpy(float)


def frozen_inputs(root=None):
    """Read sample IDs, descriptors and curves from the target workbooks."""
    root = _root(root)
    ids = workbook_index("target", root)[["sample_id", "domain"]].reset_index(drop=True)
    feature_table = pd.read_excel(root / "Test-dataset_features.xlsx", usecols=FEATURES)
    curves = _curve_table(root)
    if not (len(feature_table) == len(curves) == len(ids)) or not ids.sample_id.is_unique:
        raise ValueError("Target sample IDs, feature rows and curve rows must align.")
    # These recorded capacities also occur directly in the curve workbook.
    offsets = [20, 25, 30, 35, 40, 45, 50]
    descriptors = feature_table[[f"Q_0.{offset}" for offset in offsets]].to_numpy(float)
    if not np.allclose(descriptors, curves[:, offsets], rtol=0, atol=1e-9):
        raise ValueError("The feature and curve workbooks contain different or reordered target rows.")
    return pd.concat([ids, feature_table], axis=1), curves


def _matched_clusters(curves, means):
    curves, means = np.asarray(curves, dtype=float), np.asarray(means, dtype=float)
    if curves.ndim != 2 or curves.shape[1] != 51 or not np.isfinite(curves).all():
        raise ValueError("Each input curve must have 51 finite windowed capacity values.")
    x = curves - curves.mean(axis=1, keepdims=True)
    m = means - means.mean(axis=1, keepdims=True)
    sx, sm = np.linalg.norm(x, axis=1), np.linalg.norm(m, axis=1)
    if np.any(sx == 0) or np.any(sm == 0):
        raise ValueError("Pearson cluster matching is undefined for a constant curve.")
    return (x @ m.T / (sx[:, None] * sm)).argmax(axis=1)


def _centered_distances(q):
    d = np.abs(q[:, :, None] - q[:, None, :])
    return d - d.mean(1, keepdims=True) - d.mean(2, keepdims=True) + d.mean((1, 2), keepdims=True)


def _association(curves, means):
    """Archived association statistic on a curve and its closest source prototype."""
    curves = np.asarray(curves, dtype=float)
    clusters = _matched_clusters(curves, means)
    reference = _centered_distances(means)
    raw = np.empty(len(curves), dtype=float)
    for start in range(0, len(curves), 128):
        block = slice(start, start + 128)
        x, y = _centered_distances(curves[block]), reference[clusters[block]]
        cov = (x * y).mean((1, 2))
        vx, vy = (x * x).mean((1, 2)), (y * y).mean((1, 2))
        raw[block] = np.sqrt(np.maximum(cov, 0)) / (np.sqrt(vx) * np.sqrt(vy))
    return clusters, raw


def route_inputs(curves, root=None, *, calibration_curves=None):
    """Match source prototypes and normalize against the reference target workbook.

    A custom sample uses the same scale regardless of other rows in its batch.
    Internal callers may supply the complete calibration workbook already in memory.
    """
    root = _root(root)
    mean_table = pd.read_excel(root / "Train-dataset_features_extracted.xlsx", sheet_name="mean")
    if not np.allclose(mean_table["voltage"], np.arange(51) / 100, rtol=0, atol=1e-8):
        raise ValueError("The source mean sheet must use the 0.00–0.50 V relative grid.")
    prototypes = mean_table.drop(columns="voltage").copy()
    prototypes.columns = prototypes.columns.astype(int)
    prototypes = prototypes[list(range(len(prototypes.columns)))].to_numpy(float).T
    clusters, raw = _association(curves, prototypes)
    if calibration_curves is curves:
        reference = raw
    else:
        calibration = _curve_table(root) if calibration_curves is None else calibration_curves
        _, reference = _association(calibration, prototypes)
    lo, hi = reference.min(), reference.max()
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("The reference target curves must span a finite, nonzero routing-score interval.")
    return clusters, (raw - lo) / (hi - lo)


class _LegacyUnpickler(pickle.Unpickler):
    """Resolve the two __main__ classes serialized by the released Model C."""
    def find_class(self, module, name):
        if module == "__main__" and name in ("SOHNet", "DomainClassifier"):
            return SourceRegressor if name == "SOHNet" else DomainClassifier
        return super().find_class(module, name)


class _LegacyPickle:
    Unpickler = _LegacyUnpickler
    load = staticmethod(pickle.load)


def _candidate_preprocessing(root, name, settings):
    """Load the preprocessor paired with the checkpoint.

    A's fitted scaler and source prototypes are also recorded as numeric model
    parameters in its JSON file so inference works across sklearn versions.
    New fits may instead supply their own root-level joblib preprocessor.
    """
    file = root / f"Model-{name}.joblib"
    numeric = settings.get("inference_preprocessing") if name == "A" else None
    if numeric is None:
        return joblib.load(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != numeric["joblib_sha256"]:
        raise ValueError("Model-A.json contains parameters from a different Model-A.joblib.")
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(numeric["mean"], dtype=float)
    scaler.scale_ = np.asarray(numeric["scale"], dtype=float)
    scaler.var_ = np.asarray(numeric["var"], dtype=float)
    scaler.n_features_in_ = len(scaler.mean_)
    scaler.n_samples_seen_ = numeric["n_samples_seen"]
    return dict(features=numeric["features"], model_scaler=scaler,
                model_medians=np.asarray(numeric["model_medians"], dtype=float),
                cluster_mean_curves=np.asarray(numeric["cluster_mean_curves"], dtype=float))


def load_candidate(name, root=None):
    """Return a strict CPU regressor and its own frozen preprocessing artifacts."""
    root = _root(root)
    if name not in ("A", "B", "C"):
        raise ValueError(f"Unknown candidate {name!r}.")
    torch.backends.mha.set_fastpath_enabled(False)
    path = root / f"Model-{name}.pth"
    p = _json(root / f"Model-{name}.json")
    helper = _candidate_preprocessing(root, name, p)
    if name == "C" and hashlib.sha256(path.read_bytes()).hexdigest() == p.get("legacy_module_sha256"):
        # The submitted C file contains whole modules. Other checkpoints take the tensor-only path.
        ck = torch.load(path, map_location="cpu", pickle_module=_LegacyPickle, weights_only=False)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ck, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in ck:
                ck = ck[key]
                break
    sd = ck.state_dict() if isinstance(ck, nn.Module) else ck
    helper["features"] = list(helper["features"] if name == "A" else helper["tab_cols"])
    cluster_count = len(helper["cluster_mean_curves"] if name == "A" else helper["cluster_map"])
    cls = SOHNet_Token if "token_proj.weight" in sd else SourceRegressor
    model = cls(len(helper["features"]), p["cluster_emb_dim"], cluster_count,
                [p[f"dense_{i}"] for i in range(p["n_dense"])], p["dropout"],
                p["trans_n_layers"], p["trans_n_heads"], p["trans_d_model"],
                p["trans_dim_feedforward"], p["trans_dropout"])
    required = model.state_dict()
    extras = set(sd).difference(required)
    if any(not k.startswith(("domain.", "domain_classifier.", "grl.")) for k in extras):
        raise ValueError(f"Unexpected regression checkpoint keys: {sorted(extras)}")
    model.load_state_dict({k: sd[k] for k in required}, strict=True)
    return model.eval(), helper


def prepare_candidate(name, features, curves, helper, public_clusters):
    """Use A's own source prototypes; B/C use the archived public cluster mapping."""
    if name == "A":
        x = features[helper["features"]].to_numpy(dtype=float)
        x = np.where(np.isfinite(x), x, helper["model_medians"])
        z = helper["model_scaler"].transform(x)
        c = _matched_clusters(curves, helper["cluster_mean_curves"])
    else:
        x = features[helper["features"]].to_numpy(dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"Candidate {name} requires finite values for its descriptors.")
        z = helper["scaler"].transform(x)
        c = [helper["cluster_map"][int(i)] for i in public_clusters]
    return np.ascontiguousarray(z, dtype=np.float32), np.asarray(c, dtype=np.int64)


def predict_strategies(features, curves, root=None, seed=42, *, calibration_curves=None):
    """Run all networks; both gates and mixture weights use unlabeled inputs only."""
    if not len(features) or len(features) != len(curves) or not features.sample_id.is_unique:
        raise ValueError("Provide one feature row and one curve per unique sample ID.")
    root = _root(root)
    lower, upper = ROUTE_THRESHOLDS
    clusters, score = route_inputs(curves, root, calibration_curves=calibration_curves)
    out = features[["sample_id", "domain"]].reset_index(drop=True).copy()
    out["score"] = score
    out["random_route"] = np.random.default_rng(seed).integers(0, 3, size=len(out))
    out["adaptive_route"] = np.where(score < lower, 0, np.where(score < upper, 1, 2))
    for name in "ABC":
        model, helper = load_candidate(name, root)
        z, c = prepare_candidate(name, features, curves, helper, clusters)
        chunks = []
        batch = 128 if name == "A" else 64
        with torch.inference_mode():
            for start in range(0, len(z), batch):
                block = slice(start, start + batch)
                chunks.append(model(torch.from_numpy(z[block]), torch.from_numpy(c[block])).numpy())
        out[f"Fixed {name}"] = np.concatenate(chunks).astype(float)
        out[f"cluster_{name}"] = c
    matrix = out[["Fixed A", "Fixed B", "Fixed C"]].to_numpy()
    distance = np.column_stack([np.maximum(score - lower, 0),
                                np.maximum(lower - score, 0) + np.maximum(score - upper, 0),
                                np.maximum(upper - score, 0)])
    weights = np.exp(-distance / SOFT_TEMPERATURE)
    weights /= weights.sum(axis=1, keepdims=True)
    rows = np.arange(len(out))
    out["Pure random"] = matrix[rows, out["random_route"]]
    out["Uniform average"] = matrix.mean(axis=1)
    out["Interval soft"] = (matrix * weights).sum(axis=1)
    out["Adaptive"] = matrix[rows, out["adaptive_route"]]
    return out


def workbook_predictions(root=None, seed=42):
    """Compute all predictions, then attach the observed SOH from the target feature workbook."""
    root = _root(root)
    features, curves = frozen_inputs(root)
    predictions = predict_strategies(features, curves, root, seed, calibration_curves=curves)
    truth = pd.read_excel(root / "Test-dataset_features.xlsx", usecols=["SOH"])["SOH"].to_numpy(float)
    predictions.insert(2, "observed", truth)
    return predictions


def paper_predictions(root=None, seed=42, *, full_predictions=None):
    """Return the manuscript rows; recompute from Excel when called independently."""
    root = _root(root)
    full = workbook_predictions(root, seed) if full_predictions is None else full_predictions
    manifest = paper_manifest(root).sort_values("paper_row")
    if not np.array_equal(manifest.paper_row, np.arange(1, len(manifest) + 1)) or not manifest.sample_id.is_unique:
        raise ValueError("Manuscript IDs and paper row numbers must be unique and ordered.")
    subset = full.set_index("sample_id").loc[manifest.sample_id].reset_index()
    subset["observed"] = subset.observed.astype(np.float32).astype(float)
    return subset


def metric_table(predictions):
    """Pool the same labeled rows for every strategy, overall and per domain."""
    records = []
    groups = [("All target", predictions), *predictions.groupby("domain", sort=False)]
    for domain, group in groups:
        y = group["observed"].to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Observations must be finite for evaluation.")
        variance_sum = ((y - y.mean()) ** 2).sum()
        for strategy in STRATEGIES:
            error = group[strategy].to_numpy(dtype=float) - y
            mse = np.mean(error ** 2)
            records.append(dict(domain=domain, strategy=strategy, n=len(y), MAE=np.abs(error).mean(),
                                RMSE=np.sqrt(mse), R2=1 - (error ** 2).sum() / variance_sum
                                if variance_sum else np.nan, MAPE_percent=100 * np.abs(error / y).mean()
                                if np.all(y != 0) else np.nan))
    return pd.DataFrame(records)
