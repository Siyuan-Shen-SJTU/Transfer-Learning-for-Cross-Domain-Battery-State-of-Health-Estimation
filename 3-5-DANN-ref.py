"""Source-supervised DANN regression with unlabeled target alignment."""
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from baseline_common import (
    FEATURES, MethodConfig, TabularBackbone, best_epoch_from_history, copy_best,
    cycle_batches, make_loader, predict_module, run, set_seed,
)

class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, coefficient: float):
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.coefficient * grad_output, None


class DANNRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.backbone = TabularBackbone(input_dim)
        self.regressor = nn.Linear(256, 1)
        # TLLib DomainDiscriminator: two 1024-unit BN/ReLU blocks and sigmoid.
        self.discriminator = nn.Sequential(
            nn.Linear(256, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.backbone(x)
        return self.regressor(f).squeeze(1), f


def fit_dann(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray,
             y_val: np.ndarray, x_target: np.ndarray, config: MethodConfig,
             seed: int, device: torch.device):
    set_seed(seed)
    model = DANNRegressor(x_train.shape[1]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9,
                                weight_decay=config.weight_decay, nesterov=True)
    source_loader = make_loader(x_train, y_train, batch_size=config.batch_size,
                                shuffle=True, seed=seed, drop_last=True)
    target_loader = make_loader(x_target, batch_size=config.batch_size,
                                shuffle=True, seed=seed + 1, drop_last=True)
    target_iter = cycle_batches(target_loader)
    best_rmse, best_state, stale, iteration = np.inf, None, 0, 0
    history: list[dict] = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        totals, regs, domains, accuracies, coeffs = [], [], [], [], []
        for xs, ys in source_loader:
            (xt,) = next(target_iter)
            xs, ys, xt = xs.to(device), ys.to(device), xt.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_s, fs = model(xs)
            _, ft = model(xt)
            coefficient = 2.0 / (1.0 + math.exp(-1.0 * iteration / 1000.0)) - 1.0
            ds = model.discriminator(GradientReverse.apply(fs, coefficient)).squeeze(1)
            dt = model.discriminator(GradientReverse.apply(ft, coefficient)).squeeze(1)
            reg = F.mse_loss(pred_s, ys)
            domain = 0.5 * (F.binary_cross_entropy(ds, torch.ones_like(ds)) +
                            F.binary_cross_entropy(dt, torch.zeros_like(dt)))
            loss = reg + domain
            loss.backward()
            optimizer.step()
            # TLLib inverse decay form, adapted to a 0.01 tabular base LR.
            iteration += 1
            lr = config.learning_rate * (1.0 + 0.0001 * iteration) ** (-0.75)
            for group in optimizer.param_groups:
                group["lr"] = lr
            acc = 0.5 * ((ds >= 0.5).float().mean() + (dt < 0.5).float().mean())
            totals.append(loss.item())
            regs.append(reg.item())
            domains.append(domain.item())
            accuracies.append(acc.item())
            coeffs.append(coefficient)
        val_pred = predict_module(model, x_val, device, config.batch_size, selector=lambda out: out[0])
        val_rmse = float(np.sqrt(np.mean((y_val.astype(float) - val_pred.astype(float)) ** 2)))
        history.append({"epoch": epoch, "train_total_loss": np.mean(totals),
                        "train_regression_loss": np.mean(regs), "train_domain_loss": np.mean(domains),
                        "domain_accuracy": np.mean(accuracies), "grl_coefficient": np.mean(coeffs),
                        "learning_rate": optimizer.param_groups[0]["lr"], "validation_rmse": val_rmse})
        if np.isfinite(val_rmse) and val_rmse < best_rmse - 1e-8:
            best_rmse, best_state, stale = val_rmse, copy_best(model), 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("DANN model did not yield a finite validation checkpoint")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), {
        "best_validation_rmse": best_rmse, "best_epoch": best_epoch_from_history(history),
        "epochs_completed": len(history), "optimizer_iterations": iteration,
    }


def build_from_state(state):
    return DANNRegressor(len(FEATURES))


def train(data, config, seed, device):
    model, history, _ = fit_dann(
        data["x_train"], data["y_train"], data["x_val"], data["y_val"],
        data["x_target"], config, seed, device,
    )
    return model, history


if __name__ == "__main__":
    run("DANN", MethodConfig(128, 100, 20, 0.01, 0.001), build_from_state, train)
