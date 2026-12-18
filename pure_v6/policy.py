"""Tier A inference. No simulator, controller, environment, or expert imports."""
import torch
from torch import nn


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs,width),nn.Tanh(),nn.Linear(width,width),
                         nn.Tanh(),nn.Linear(width,outputs))


class Actor(nn.Module):
    def __init__(self, inputs, width=64, stochastic_scale=False):
        super().__init__()
        self.net = mlp(inputs,width,2 if stochastic_scale else 1)
        self.log_std = nn.Parameter(torch.tensor(-.55))
        self.stochastic_scale = stochastic_scale
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight,1.414)
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.net[-1].weight,.05)

    def distribution(self, observation):
        output = self.net(observation)
        scale = (output[...,1] if self.stochastic_scale else self.log_std).clamp(-5,1)
        return torch.distributions.Normal(output[...,0],scale.exp())

    def forward(self, observation):
        return self.net(observation)[...,0].tanh()
