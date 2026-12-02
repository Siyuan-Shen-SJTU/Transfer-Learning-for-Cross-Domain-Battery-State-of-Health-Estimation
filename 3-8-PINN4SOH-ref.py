"""Source-trained PINN4SOH regression with a degradation-dynamics residual."""
import torch
from torch import nn

from baseline_common import FEATURES, MethodConfig, fit_physics, run


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


def sinusoidal_mlp(input_dim, output_dim):
    layers = nn.Sequential(
        nn.Linear(input_dim, 60), Sin(), nn.Linear(60, 60), Sin(),
        nn.Dropout(0.2), nn.Linear(60, output_dim),
    )
    initialize_linear(layers)
    return layers


def initialize_linear(layers):
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)


class PINNSolution(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = sinusoidal_mlp(input_dim, 32)
        self.predictor = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 32), Sin(), nn.Linear(32, 1))
        initialize_linear(self.predictor)

    def forward(self, inputs):
        return self.predictor(self.encoder(inputs)).squeeze(1)


class PINNSystem(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.solution = PINNSolution(input_dim)
        self.dynamics = sinusoidal_mlp(2 * input_dim + 1, 1)

    def forward(self, inputs):
        return self.solution(inputs)

    def residual(self, inputs):
        inputs = inputs.detach().requires_grad_(True)
        soh = self.solution(inputs)
        gradient = torch.autograd.grad(soh.sum(), inputs, create_graph=True)[0]
        derivative = gradient[:, -1]
        dynamics_input = torch.cat((inputs, soh[:, None], gradient[:, :-1], gradient[:, -1:]), dim=1)
        return soh, derivative - self.dynamics(dynamics_input).squeeze(1)

    def solution_parameters(self):
        return self.solution.parameters()


def build_from_state(state):
    return PINNSystem(len(FEATURES) + 1)


def train(data, config, seed, device):
    return fit_physics(PINNSystem, data, config, seed, device)


if __name__ == "__main__":
    run("PINN4SOH", MethodConfig(512, 200, 20, 0.01), build_from_state, train)
