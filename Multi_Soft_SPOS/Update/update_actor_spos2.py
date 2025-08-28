# update_actor_spos2.py
import math, torch
from torch import nn
from Multi_Soft_SPOS.Update.Svgd_kernel import svgd_kernel

def update_actor_spos_batched2(
        agent_i: int,
        actor: nn.Module,
        other_actor: nn.Module,
        critic: nn.Module,
        obs_batch: torch.Tensor,
        noise_i: torch.Tensor,
        noise_other: torch.Tensor,
        K: int,
        alpha: float,
        step_size: float,
        beta: float,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        max_epoch: int,
        step: int,
        *,
        drift_on: bool = True,   # <<< 新增
        noise_on: bool = True    # <<< 新增
    ):
    B = obs_batch.size(0)
    D = 1

    # 1) 生成粒子
    o1 = obs_batch[:, 0:1].repeat_interleave(K, 0)
    o2 = obs_batch[:, 1:2].repeat_interleave(K, 0)
    a_i = actor(o1 if agent_i == 0 else o2, noise_i)
    a_i.requires_grad_(True)
    with torch.no_grad():
        a_other = other_actor(o2 if agent_i == 0 else o1, noise_other)
    a_joint = torch.cat([a_i, a_other], 1) if agent_i == 0 else torch.cat([a_other, a_i], 1)

    # 2) ∇_a Q_soft
    s_rep  = obs_batch.repeat_interleave(K, 0)
    q_vals = critic(s_rep, a_joint)
    G_full = torch.autograd.grad(q_vals.sum(), a_i, create_graph=False)[0]
    G      = G_full.view(B, K, D)
    Theta  = a_i.view(B, K, D)

    # β 退火（和你之前一致）
    initial_beta = beta
    target_beta  = 0.001
    if epoch < 100:
        beta_eff = initial_beta
    elif epoch < 115:
        p = (epoch - 100) / (115 - 100)
        beta_eff = initial_beta + (target_beta - initial_beta) * p
    else:
        beta_eff = target_beta

    step_size = step_size / (step + 1)

    # 3) 核函数
    kappa, grad_kappa = svgd_kernel(Theta)

    # 三个项
    drift   = (step_size / beta_eff) * G
    attract = (step_size / K) * torch.bmm(kappa, G)
    repel   = (step_size / K) * grad_kappa.sum(dim=2) * alpha

    # —— 用开关裁剪 ——
    if not drift_on:
        drift = torch.zeros_like(drift)

    phi = (drift + attract + repel).view(B*K, D)

    # 4) Brownian 噪声（按开关控制）
    warm_start, anneal_span = 100, 15
    if epoch < warm_start:
        noise_weight = 1.0
    elif epoch < warm_start + anneal_span:
        noise_weight = 1.0 #- (epoch - warm_start) / anneal_span
    else:
        noise_weight = 1.0

    if not noise_on:
        noise_weight = 0.0

    base_noise_std = math.sqrt(2.0 * step_size / beta_eff)
    noise_std = base_noise_std * noise_weight
    with torch.no_grad():
        a_i.add_(noise_std * torch.randn_like(a_i))

    # 5) 更新
    optimizer.zero_grad()
    a_i.backward(-phi)   # ascent
    optimizer.step()

    return phi.abs().mean().item()
