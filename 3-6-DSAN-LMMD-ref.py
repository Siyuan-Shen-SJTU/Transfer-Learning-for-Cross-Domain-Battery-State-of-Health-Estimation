"""Source-supervised DSAN-LMMD regression with unlabeled target alignment."""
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

class DSANRegressor(nn.Module):
    def __init__(self, input_dim: int, n_bins: int):
        super().__init__()
        self.backbone = TabularBackbone(input_dim)
        self.regressor = nn.Linear(256, 1)
        self.bin_classifier = nn.Linear(256, n_bins)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f = self.backbone(x)
        return self.regressor(f).squeeze(1), self.bin_classifier(f), f


def gaussian_kernel(source: torch.Tensor, target: torch.Tensor,
                    kernel_mul: float = 2.0, kernel_num: int = 5) -> torch.Tensor:
    total = torch.cat([source, target], dim=0)
    distance = torch.cdist(total, total, p=2) ** 2
    n = total.shape[0]
    bandwidth = distance.detach().sum() / max(1, n * n - n)
    bandwidth = torch.clamp(bandwidth, min=1e-6) / (kernel_mul ** (kernel_num // 2))
    return sum(torch.exp(-distance / (bandwidth * (kernel_mul ** i))) for i in range(kernel_num))


def lmmd_loss(source: torch.Tensor, target: torch.Tensor, source_bins: torch.Tensor,
              target_prob: torch.Tensor, n_bins: int) -> torch.Tensor:
    ns, nt = len(source), len(target)
    source_onehot = F.one_hot(source_bins.long(), n_bins).float()
    target_hard = target_prob.argmax(dim=1)
    common = sorted(set(source_bins.detach().cpu().tolist()) & set(target_hard.detach().cpu().tolist()))
    if not common:
        return source.new_zeros(())
    mask = source.new_zeros(n_bins)
    mask[common] = 1.0
    s = source_onehot / torch.where(source_onehot.sum(0, keepdim=True) > 0,
                                    source_onehot.sum(0, keepdim=True), source_onehot.new_full((1, n_bins), 100.0))
    t = target_prob.detach() / torch.where(target_prob.detach().sum(0, keepdim=True) > 0,
                                           target_prob.detach().sum(0, keepdim=True), target_prob.new_full((1, n_bins), 100.0))
    s, t = s * mask, t * mask
    divisor = float(len(common))
    w_ss, w_tt, w_st = (s @ s.T) / divisor, (t @ t.T) / divisor, (s @ t.T) / divisor
    kernels = gaussian_kernel(source, target)
    ss, tt, st = kernels[:ns, :ns], kernels[ns:, ns:], kernels[:ns, ns:]
    return torch.sum(w_ss * ss) + torch.sum(w_tt * tt) - 2.0 * torch.sum(w_st * st)


def fit_dsan(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray,
             y_val: np.ndarray, x_target: np.ndarray, config: MethodConfig,
             seed: int, device: torch.device, n_bins: int = 10):
    set_seed(seed)
    quantiles = np.quantile(y_train, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(quantiles)
    if len(edges) - 1 < n_bins:
        n_bins = len(edges) - 1
    internal = edges[1:-1]
    source_bins = np.digitize(y_train, internal).astype(np.float32)
    model = DSANRegressor(x_train.shape[1], n_bins).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9,
                                weight_decay=config.weight_decay, nesterov=True)
    source_loader = make_loader(x_train, y_train, source_bins, batch_size=config.batch_size,
                                shuffle=True, seed=seed, drop_last=True)
    target_loader = make_loader(x_target, batch_size=config.batch_size, shuffle=True,
                                seed=seed + 1, drop_last=True)
    target_iter = cycle_batches(target_loader)
    best_rmse, best_state, stale = np.inf, None, 0
    history: list[dict] = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        ramp = 2.0 / (1.0 + math.exp(-10.0 * epoch / config.max_epochs)) - 1.0
        totals, regs, auxs, transfers = [], [], [], []
        for xs, ys, bins in source_loader:
            (xt,) = next(target_iter)
            xs, ys, bins, xt = xs.to(device), ys.to(device), bins.to(device).long(), xt.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_s, logits_s, fs = model(xs)
            _, logits_t, ft = model(xt)
            reg = F.mse_loss(pred_s, ys)
            aux = F.cross_entropy(logits_s, bins)
            transfer = lmmd_loss(fs, ft, bins, F.softmax(logits_t, dim=1), n_bins)
            loss = reg + 0.1 * aux + 0.5 * ramp * transfer
            loss.backward()
            optimizer.step()
            totals.append(loss.item())
            regs.append(reg.item())
            auxs.append(aux.item())
            transfers.append(transfer.item())
        val_pred = predict_module(model, x_val, device, config.batch_size, selector=lambda out: out[0])
        val_rmse = float(np.sqrt(np.mean((y_val.astype(float) - val_pred.astype(float)) ** 2)))
        history.append({"epoch": epoch, "train_total_loss": np.mean(totals),
                        "train_regression_loss": np.mean(regs), "train_aux_bin_loss": np.mean(auxs),
                        "train_lmmd_loss": np.mean(transfers), "lmmd_ramp": ramp,
                        "validation_rmse": val_rmse})
        if np.isfinite(val_rmse) and val_rmse < best_rmse - 1e-8:
            best_rmse, best_state, stale = val_rmse, copy_best(model), 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("DSAN model did not yield a finite validation checkpoint")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), {
        "best_validation_rmse": best_rmse, "best_epoch": best_epoch_from_history(history),
        "epochs_completed": len(history), "soh_bins": n_bins,
        "bin_edges_source_train_only": edges.tolist(),
    }


def build_from_state(state):
    return DSANRegressor(len(FEATURES), state["bin_classifier.weight"].shape[0])


def train(data, config, seed, device):
    model, history, _ = fit_dsan(
        data["x_train"], data["y_train"], data["x_val"], data["y_val"],
        data["x_target"], config, seed, device,
    )
    return model, history


if __name__ == "__main__":
    run("DSAN-LMMD", MethodConfig(128, 150, 25, 0.01, 0.0005), build_from_state, train)
