import torch
from torch import nn

# ============================================================
# 批量版 SVGD RBF Kernel（向量化）
# 输入:
#   x: [B, K, D]（此处 D=1）
# 返回:
#   kappa:      [B, K, K]
#   grad_kappa: [B, K, K, D]（对 x_i 的梯度 ∂k(x_i, x_j)/∂x_i）
# 说明:
#   带宽 h 使用 median heuristic，逐 batch 估计；避免除零做了下限裁剪
# ============================================================
def svgd_kernel_batched(x: torch.Tensor, h_min: float = 1e-6):
    assert x.dim() == 3, "x must be [B,K,D]"
    B, K, D = x.shape
    # pairwise diffs: [B, K, K, D]
    diff = x.unsqueeze(2) - x.unsqueeze(1)
    # squared distances: [B, K, K]
    dist2 = (diff ** 2).sum(dim=-1)

    # bandwidth h per batch (median heuristic)
    # 取对角线之外的 pair；简化起见直接用整体 median
    with torch.no_grad():
        # 避免把0的对角线纳入统计对带宽产生干扰
        mask = ~torch.eye(K, device=x.device, dtype=torch.bool).unsqueeze(0)  # [B,K,K]
        # 如果全是对角（极小 K 情况），退化为全部统计
        valid_dist = torch.where(mask, dist2, dist2[...,:1].expand_as(dist2))
        med = valid_dist.median(dim=-1).values.median(dim=-1).values  # [B]
        # h = med / (2 * log(K+1))
        h = med / (2.0 * torch.log(torch.tensor(float(K + 1), device=x.device)))
        h = torch.clamp(h, min=h_min)  # [B]
    # reshape 到广播形状
    h_b = h.view(B, 1, 1)  # [B,1,1]

    # RBF kernel
    kappa = torch.exp(-dist2 / h_b)  # [B,K,K]

    # grad wrt x_i: ∂k/∂x_i = -(2/h) * (x_i - x_j) * kappa
    grad_kappa = -(2.0 / h_b).unsqueeze(-1) * diff * kappa.unsqueeze(-1)  # [B,K,K,D]
    return kappa, grad_kappa


# ============================================================
# 向量化的 SVGD-Actor 更新（无 for-loop）
# 保持你的原函数签名与行为（返回 mean |phi|）
# ============================================================
def update_actor_svgd(
    agent_i: int,               # 0 或 1，表示本次更新哪一个 actor
    actor: nn.Module,           # 要更新的策略网络
    other_actor: nn.Module,     # 队友策略（不更新，立即 detach）
    critic: nn.Module,          # centralized Q(s, a1, a2)
    obs_batch: torch.Tensor,    # [B, 2]，每行 [o1, o2]
    noise_i: torch.Tensor,      # [B*K, noise_dim]，当前 actor 的粒子噪声
    noise_other: torch.Tensor,  # [B*K, noise_dim]，队友的粒子噪声
    K: int,                     # 每个状态的粒子数
    alpha: float,               # 温度
    lr: float = 3e-4,           # 学习率
):
    """
    单步 SVGD-Actor 更新（支持批量 B 个状态，K 粒子；全向量化）
    返回：mean |phi|
    """
    device = obs_batch.device
    B = obs_batch.size(0)

    # -------- 1) 生成粒子动作（向量化） --------
    # 重复观测到 [B*K, 1]
    o1 = obs_batch[:, 0:1].repeat_interleave(K, dim=0)  # [B*K, 1]
    o2 = obs_batch[:, 1:2].repeat_interleave(K, dim=0)  # [B*K, 1]

    # 当前 agent 粒子（需梯度）
    a_i = actor(o1 if agent_i == 0 else o2, noise_i)    # [B*K, 1]
    a_i.requires_grad_(True)

    # 队友粒子（不参与当前反传）
    with torch.no_grad():
        a_other = other_actor(o2 if agent_i == 0 else o1, noise_other)  # [B*K, 1]

    # 拼联合动作 [B*K, 2]
    if agent_i == 0:
        a_joint = torch.cat([a_i, a_other], dim=-1)     # [B*K, 2]
    else:
        a_joint = torch.cat([a_other, a_i], dim=-1)     # [B*K, 2]

    # -------- 2) critic 前向与 ∂Q/∂a_i --------
    s_rep = obs_batch.repeat_interleave(K, dim=0)       # [B*K, 2]
    q_vals = critic(s_rep, a_joint)                     # [B*K, 1]
    # 对当前 actor 的动作 a_i 求梯度
    grad_q = torch.autograd.grad(q_vals.sum(), a_i, create_graph=True)[0]  # [B*K, 1]

    # -------- 3) 批量 kernel + φ（完全向量化） --------
    # reshape 到 [B,K,1]
    a_i_split   = a_i.view(B, K, -1)         # [B,K,1]
    grad_q_split= grad_q.view(B, K, -1)      # [B,K,1]

    # 批量 kernel（RBF）
    kappa, grad_kappa = svgd_kernel_batched(a_i_split)  # [B,K,K], [B,K,K,1]

    # 吸引项: (B,K,K) @ (B,K,1) -> (B,K,1)
    attract = torch.matmul(kappa, grad_q_split) / K     # [B,K,1]

    # 排斥项: 对 j 维度求均值
    repulse = (alpha * grad_kappa).mean(dim=2)          # [B,K,1]

    # 合成 φ 并展平回 [B*K,1]
    phi = (attract + repulse).reshape(B * K, -1)        # [B*K,1]

    # -------- 4) 反向传播到 actor 参数 --------
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    opt.zero_grad()
    # 梯度上升：对 a_i 施加 -phi 作为“目标方向”来推动参数更新
    a_i.backward(-phi)
    opt.step()

    return phi.abs().mean().item()
