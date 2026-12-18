"""Tier A inference. No simulator, controller, environment, or expert imports."""
import torch
from torch import nn


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs,width),nn.Tanh(),nn.Linear(width,width),
                         nn.Tanh(),nn.Linear(width,outputs))


class Actor(nn.Module):
    def __init__(self, inputs, width=64, stochastic_scale=False, history=1):
        super().__init__()
        outputs=2 if stochastic_scale else 1
        self.history=history
        if history==1:
            self.net=mlp(inputs,width,outputs)
        else:
            self.net=HistoryNet(inputs,history,width,outputs)
        self.log_std = nn.Parameter(torch.tensor(-.55))
        self.stochastic_scale = stochastic_scale
        for layer in self.net.modules():
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight,1.414)
                nn.init.zeros_(layer.bias)
        head=self.net[-1] if history==1 else self.net.head
        nn.init.orthogonal_(head.weight,.05)

    def distribution(self, observation):
        output = self.net(observation)
        scale = (output[...,1] if self.stochastic_scale else self.log_std).clamp(-5,1)
        return torch.distributions.Normal(output[...,0],scale.exp())

    def forward(self, observation):
        return self.net(observation)[...,0].tanh()


class HistoryNet(nn.Module):
    """Recurrent encoding of a fixed window of timestamp-ordered observations."""
    def __init__(self,inputs,history,width,outputs):
        super().__init__()
        if history<2 or inputs%history:
            raise ValueError("Expected equally sized history frames")
        self.history,self.frame_width=history,inputs//history
        self.rnn=nn.GRU(self.frame_width,width,batch_first=True)
        self.head=nn.Linear(width,outputs)

    def forward(self,observation):
        sequence=observation.reshape(-1,self.history,self.frame_width)
        _,state=self.rnn(sequence)
        return self.head(state[0]).reshape(*observation.shape[:-1],self.head.out_features)
