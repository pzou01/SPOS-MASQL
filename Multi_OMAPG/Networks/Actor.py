import math, torch, torch.nn as nn

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

class GaussianTanhActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=100, act_low=-10.0, act_high=10.0):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)
        self.scale = (act_high - act_low) / 2.0
        self.bias  = (act_high + act_low) / 2.0

    def forward(self, obs, deterministic=False, with_logprob=True):
        h = self.trunk(obs)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()

        if deterministic:
            pre_tanh = mu
        else:
            eps = torch.randn_like(mu)
            pre_tanh = mu + eps * std

        a = torch.tanh(pre_tanh)
        action = a * self.scale + self.bias

        logp = None
        if with_logprob:
            logp_gauss = -0.5 * (((pre_tanh - mu) / (std + 1e-8))**2 + 2*log_std + math.log(2*math.pi))
            logp_gauss = logp_gauss.sum(-1, keepdim=True)
            logp_tanh  = torch.log(1 - a*a + 1e-6).sum(-1, keepdim=True)
            logp = logp_gauss - logp_tanh
        return action, logp
