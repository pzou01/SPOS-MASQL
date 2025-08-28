import torch, math
from torch import nn
from Multi_Soft_SPOS.Update.Svgd_kernel import svgd_kernel

def update_actor_spos_batched(
        agent_i: int,               # 0 更新 actor1，1 更新 actor2
        actor: nn.Module,           # 待更新的策略
        other_actor: nn.Module,     # 队友策略 (forward 但不更新)
        critic: nn.Module,          # Centralized Q_soft(s,a1,a2)
        obs_batch: torch.Tensor,    # [B,2]  本轮 B 条状态
        noise_i: torch.Tensor,      # [B*K, z_dim]  本策略 latent noise
        noise_other: torch.Tensor,  # [B*K, z_dim]  队友 latent noise
        K: int,                     # 每状态采 K 个粒子
        alpha: float,               # Soft‑Q 温度 α
        step_size: float,           # h_k  (SVGD 论文步长)
        beta: float,                # β    (噪声温度)
        optimizer: torch.optim.Optimizer,
        epoch: int,                 # 当前训练轮次
        max_epoch: int,             # 总训练轮次
        step:int
    ):
    """
    支持线性衰减 Brownian 噪声强度的 SPOS Actor 更新
    """
    B = obs_batch.size(0)
    D = 1  # 动作维度

    # 1) 生成 B*K 个粒子动作
    o1 = obs_batch[:, 0:1].repeat_interleave(K, 0)
    o2 = obs_batch[:, 1:2].repeat_interleave(K, 0)
    a_i = actor(o1 if agent_i == 0 else o2, noise_i)  # [B*K, D]
    a_i.requires_grad_(True)

    with torch.no_grad():
        a_other = other_actor(o2 if agent_i == 0 else o1, noise_other)

    a_joint = torch.cat([a_i, a_other], dim=1) if agent_i == 0 \
              else torch.cat([a_other, a_i], dim=1)

    # 2) 计算 Soft‑Q 的梯度 ∇_a Q_soft
    s_rep  = obs_batch.repeat_interleave(K, 0)    # [B*K,2]
    q_vals = critic(s_rep, a_joint)               # [B*K,1]
    G_full = torch.autograd.grad(q_vals.sum(), a_i, create_graph=False)[0]
    G = G_full.view(B, K, D)
    #G = G_full.view(B, K, D) / alpha  # ← 这里除 α
    Theta = a_i.view(B, K, D)

    # 假设最初传进来的 beta 比如是 10
    initial_beta = beta
    target_beta = 0.001  # 你希望最后降到 0.5

    if epoch < 100:
        beta_eff = initial_beta
    elif epoch < 115:
        # 线性从 initial_beta → target_beta
        p = (epoch - 100) / (115 - 100)  # ∈ [0,1]
        beta_eff = initial_beta + (target_beta - initial_beta) * p
    else:
        beta_eff = target_beta

    step_size =  step_size / (step + 1 )
    # print("step_count " , step)

    # 3) 核函数吸引/排斥
    kappa, grad_kappa = svgd_kernel(Theta)
    # drift: 1/α ∇Q
    drift   =  (step_size / beta_eff ) * G        # [B,K,D]
    # attract: pull together
    attract =  (step_size / K) * torch.bmm(kappa, G)  # [B,K,D]
    # repel: push apart
    repel   =  (step_size / K) * grad_kappa.sum(dim=2) * alpha   # [B,K,D]

    phi = (drift + attract + repel).view(B*K, D)   # [B*K, D]

    warm_start = 100  # 退火起点
    anneal_span = 15  # 退火长度
    end_epoch = warm_start + anneal_span  # = 115

    # 和 退火一样的机制的话
   # if epoch < warm_start:
     #   noise_weight = 1.0
   # elif epoch < end_epoch:
        # 线性：100→0
      #  progress = (epoch - warm_start) / anneal_span  # ∈ [0,1)
      #  noise_weight = 1.0 - progress
    #else:
        #noise_weight = 0.0
#

    # 4) Brownian 噪声
    base_noise_std = math.sqrt(2.0 * step_size / beta_eff)
    noise_std = base_noise_std #* #noise_weight

    with torch.no_grad():
        a_i.add_(noise_std * torch.randn_like(a_i))

    # 5) 反向 & 更新
    optimizer.zero_grad()
    # 这里用正的 phi，表示朝上升方向做 ascent
    a_i.backward(-phi)
    optimizer.step()

    return phi.abs().mean().item()
