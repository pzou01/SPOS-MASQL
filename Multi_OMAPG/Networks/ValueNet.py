# Networks/ValueNet.py
import torch
import torch.nn as nn

class ValueNet(nn.Module):
    def __init__(self, obs_dim=2, hidden_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, obs):  # obs: [B,2]
        return self.net(obs)
