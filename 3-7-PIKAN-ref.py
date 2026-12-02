"""Source-trained PIKAN regression with a degradation-dynamics residual."""
import torch
from torch import nn

from baseline_common import FEATURES, MethodConfig, fit_physics, run
from efficient_kan import KAN


class PIKANSystem(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = KAN([input_dim, 60, 60, 32])
        self.predictor = KAN([32, 32, 1])
        self.dynamics = KAN([2 * input_dim, 60, 60, 1])

    def forward(self, inputs):
        return self.predictor(self.encoder(inputs)).squeeze(1)

    def residual(self, inputs):
        inputs = inputs.detach().requires_grad_(True)
        soh = self(inputs)
        gradient = torch.autograd.grad(soh.sum(), inputs, create_graph=True)[0]
        dynamics_input = torch.cat((inputs, soh[:, None], gradient[:, :-1]), dim=1)
        return soh, gradient[:, -1] - self.dynamics(dynamics_input).squeeze(1)

    def solution_parameters(self):
        return list(self.encoder.parameters()) + list(self.predictor.parameters())


def build_from_state(state):
    return PIKANSystem(len(FEATURES) + 1)


def train(data, config, seed, device):
    return fit_physics(PIKANSystem, data, config, seed, device)


if __name__ == "__main__":
    run("PIKAN", MethodConfig(512, 200, 20, 0.01), build_from_state, train)
