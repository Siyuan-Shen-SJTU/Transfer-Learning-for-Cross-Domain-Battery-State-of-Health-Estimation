"""Training utilities shared by the manuscript SOH benchmark adapters."""
import argparse
from dataclasses import replace
import math
from pathlib import Path
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch.nn.functional as F
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from excel_protocol import paper_manifest, workbook_index
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

@dataclass(frozen=True)
class MethodConfig:
    batch_size: int
    max_epochs: int
    patience: int
    learning_rate: float
    weight_decay: float = 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(*arrays: np.ndarray, batch_size: int, shuffle: bool, seed: int,
                drop_last: bool = False) -> DataLoader:
    tensors = [torch.as_tensor(np.array(a, dtype=np.float32, copy=True)) for a in arrays]
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
        drop_last=drop_last, num_workers=0, pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
    )


def cycle_batches(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


@torch.no_grad()
def predict_module(model: nn.Module, x: np.ndarray, device: torch.device,
                   batch_size: int, selector: Callable | None = None) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    loader = make_loader(x, batch_size=batch_size, shuffle=False, seed=0)
    for (xb,) in loader:
        output = model(xb.to(device, non_blocking=True))
        if selector is not None:
            output = selector(output)
        values.append(output.detach().cpu().numpy().reshape(-1))
    return np.concatenate(values) if values else np.empty(0)


def copy_best(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def best_epoch_from_history(history: list[dict]) -> int:
    values = np.array([row["validation_rmse"] for row in history], dtype=float)
    return int(np.nanargmin(values) + 1)



class TabularBackbone(nn.Module):
    def __init__(self, input_dim: int, feature_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def learning_rate(epoch, epochs):
    if epoch <= 30:
        return 0.002 + (0.01 - 0.002) * (epoch - 1) / 29
    progress = (epoch - 31) / max(1, epochs - 31)
    return 0.0002 + 0.5 * (0.01 - 0.0002) * (1.0 + math.cos(math.pi * progress))


def fit_physics(network, data, config, seed, device):
    """Fit the two networks jointly and restore the best source-validation RMSE."""
    set_seed(seed)
    model = network(data["x_train"].shape[1]).to(device)
    # The archived trainer resets the RNG once after network initialization.
    set_seed(seed)
    optimizer = torch.optim.Adam(model.solution_parameters(), lr=0.002)
    dynamics_optimizer = torch.optim.Adam(model.dynamics.parameters(), lr=0.001)
    train = make_loader(*data["pair_arrays"], batch_size=config.batch_size, shuffle=True, seed=seed)
    y_val = np.asarray(data["y_val"], dtype=float).reshape(-1)
    history, best_rmse, best_state, stale = [], np.inf, None, 0
    for epoch in range(1, config.max_epochs + 1):
        lr = learning_rate(epoch, config.max_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        losses = []
        for batch in train:
            x1, x2, y1, y2 = (tensor.to(device) for tensor in batch)
            y1, y2 = y1.reshape(-1), y2.reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            dynamics_optimizer.zero_grad(set_to_none=True)
            u1, f1 = model.residual(x1)
            u2, f2 = model.residual(x2)
            supervised = 0.5 * F.mse_loss(u1, y1) + 0.5 * F.mse_loss(u2, y2)
            pde = 0.5 * torch.mean(f1 ** 2) + 0.5 * torch.mean(f2 ** 2)
            order = F.relu((u2 - u1) * (y1 - y2)).sum()
            loss = supervised + 0.5 * pde + 0.2 * order
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            dynamics_optimizer.step()
            losses.append([loss.item(), supervised.item(), pde.item(), order.item()])
        predicted = predict_module(model, data["x_val"], device, config.batch_size)
        rmse = float(np.sqrt(np.mean((predicted.astype(float) - y_val) ** 2)))
        total, supervised, pde, order = np.mean(losses, axis=0)
        history.append(dict(epoch=epoch, train_total_loss=total, train_data_loss=supervised,
                            train_pde_loss=pde, train_monotonic_loss=order,
                            validation_rmse=rmse, learning_rate=lr))
        if np.isfinite(rmse) and rmse < best_rmse - 1e-8:
            best_rmse, stale = rmse, 0
            best_state = copy_best(model)
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise ValueError("Training yielded no finite source-validation checkpoint.")
    model.load_state_dict(best_state, strict=True)
    return model.eval(), pd.DataFrame(history)


ROOT = Path(__file__).resolve().parent
FEATURES = [
    "Q_max", "Q_0.50", "d1_min_Q", "Q_0.45", "Q_0.40", "Q_q3", "Q_0.35",
    "d1_max_Q", "Q_0.30", "Q_mean", "Q_median", "Q_0.25", "Q_0.20", "Q_q1",
]
PHYSICS_METHODS = {"PIKAN", "PINN4SOH"}


def read_features(method):
    src = workbook_index("source", ROOT).reset_index(drop=True)
    tgt = workbook_index("target", ROOT).reset_index(drop=True)
    source = pd.read_excel(ROOT / "Train-dataset_features.xlsx", sheet_name=0, usecols=[*FEATURES, "SOH"])
    target = pd.read_excel(ROOT / "Test-dataset_features.xlsx", sheet_name=0, usecols=FEATURES)
    if len(src) != len(source) or len(tgt) != len(target):
        raise ValueError("Workbook sample identities and feature rows have different lengths.")
    train = src.partition.eq("source_train").to_numpy()
    val = src.partition.eq("source_validation").to_numpy()
    if not train.any() or not val.any() or not len(tgt):
        raise ValueError("Nonempty source training, source validation and target sets are required.")
    xs = source[FEATURES].to_numpy(float)
    xt = target[FEATURES].to_numpy(float)
    y = source["SOH"].to_numpy(np.float32)
    if not np.isfinite(xs).all() or not np.isfinite(xt).all() or not np.isfinite(y).all():
        raise ValueError("The selected descriptors and source SOH must be finite.")
    if method in PHYSICS_METHODS:
        xs = np.column_stack([xs, src.curve_id_in_sheet])
        xt = np.column_stack([xt, tgt.curve_id_in_sheet])
        scaler = MinMaxScaler(feature_range=(-1, 1))
    else:
        scaler = StandardScaler()
    scaler.fit(xs[train])
    zs = scaler.transform(xs).astype(np.float32)
    data = dict(x_train=zs[train], x_val=zs[val], x_target=scaler.transform(xt).astype(np.float32),
                y_train=y[train], y_val=y[val])
    if method in PHYSICS_METHODS:
        start_rows, end_rows = [], []
        for _, group in src.sort_values(["sheet", "curve_id_in_sheet"]).groupby("sheet", sort=False):
            rows = group.index.to_numpy()
            a, b = rows[:-1], rows[1:]
            adjacent = (np.diff(group.curve_id_in_sheet.to_numpy()) == 1) & train[a] & train[b]
            start_rows.extend(a[adjacent])
            end_rows.extend(b[adjacent])
        if not start_rows:
            raise ValueError("No consecutive source-training curves from the same sheet.")
        data["pair_arrays"] = zs[start_rows], zs[end_rows], y[start_rows], y[end_rows]
    return data, tgt


def evaluate_targets(predicted, target):
    cohort = paper_manifest(ROOT).sort_values("paper_row")[["paper_row", "sample_id"]]
    target = target[["sample_id", "domain"]].copy()
    target["predicted"] = predicted
    labels = pd.read_excel(ROOT / "Test-dataset_features.xlsx", sheet_name=0, usecols=["SOH"])
    target["observed"] = labels["SOH"].to_numpy(np.float32).astype(float)
    frame = cohort.merge(target, how="left", on="sample_id", validate="one_to_one")
    if frame.isna().any().any() or not np.isfinite(frame[["predicted", "observed"]]).all().all():
        raise ValueError("Missing evaluation IDs or non-finite SOH values.")
    rows = []
    for domain, part in [("All target", frame), *frame.groupby("domain", sort=False)]:
        y, p = part.observed.to_numpy(), part.predicted.to_numpy()
        e = y - p
        rows.append(dict(domain=domain, n=len(part), MAE=float(np.mean(abs(e))),
                         RMSE=float(np.sqrt(np.mean(e**2))), R2=r2_score(y, p) if len(y)>1 else np.nan,
                         MAPE_percent=100*np.mean(abs(e/y)) if np.all(y != 0) else np.nan))
    return frame, pd.DataFrame(rows)


def run(method, config, build_from_state, train):
    parser = argparse.ArgumentParser(description=f"Train or evaluate {method} using the root feature workbooks.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Train from the source Excel data even if frozen weights exist.")
    mode.add_argument("--checkpoint", type=Path, help="Explicit state dictionary to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Training seed.")
    parser.add_argument("--epochs", type=int, help="Training budget override.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint or (ROOT / f"Baseline-{method}.pt")
    if args.checkpoint and not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    fit = args.train or not checkpoint.is_file()
    if args.epochs is not None and (not fit or args.epochs < 1):
        parser.error("--epochs applies to training and must be positive.")
    if not fit and args.seed != 42:
        parser.error("--seed affects training only.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if args.epochs is not None:
        config = replace(config, max_epochs=args.epochs)
    output = args.output_dir or ROOT / "results" / "baselines" / method
    if not args.output_dir and fit:
        output = ROOT / "runs" / "baselines" / method / f"seed{args.seed}_epochs{config.max_epochs}"
    elif not args.output_dir and args.checkpoint:
        output = ROOT / "runs" / "baselines" / method / checkpoint.stem
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    set_seed(args.seed)
    data, target = read_features(method)
    if fit:
        print(f"Training {method} from the Excel workbooks (seed {args.seed}).", flush=True)
        if method not in PHYSICS_METHODS:
            batch = min(config.batch_size, len(data["x_train"]), len(data["x_target"]))
            if batch < 2:
                raise ValueError("Domain alignment with batch normalization requires at least two samples per domain.")
            config = replace(config, batch_size=batch)
        model, history = train(data, config, args.seed, device)
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        torch.save(copy_best(model), output / "best.pt")
    else:
        print(f"Evaluating {checkpoint.name} on the Excel data.", flush=True)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build_from_state(state)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
    selector = None if method in PHYSICS_METHODS else (lambda out: out[0])
    pred = predict_module(model, data["x_target"], device, config.batch_size, selector)
    predictions, metrics = evaluate_targets(pred, target)
    metrics.insert(0, "method", method)
    predictions.to_csv(output / "paper1500_predictions.csv", index=False)
    metrics.to_csv(output / "paper1500_metrics.csv", index=False)
    print(metrics.to_string(index=False))
    print(f"Outputs: {output.resolve()}")
