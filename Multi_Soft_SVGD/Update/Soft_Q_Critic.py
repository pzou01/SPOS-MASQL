import math, torch, torch.nn.functional as F

def update_critic(critic, target_critic, optimizer,
                  actor1, actor2,
                  batch_obs, batch_actions,
                  batch_rewards, batch_next_obs, batch_dones,
                  alpha, gamma=0.99, n_particles=16):
    """
    使用重采样近似的 MASQL critic 更新
    """
    device = batch_obs.device
    B = batch_obs.size(0)

    # -------- 1. 计算 TD 目标 --------
    with torch.no_grad():
        # 为每个 s' 复制 K 份，形状 [B, K, obs_dim]
        next_obs_rep = batch_next_obs.unsqueeze(1).expand(-1, n_particles, -1)

        # 独立噪声
        noise1 = torch.randn(B * n_particles, actor1.noise_dim, device=device)
        noise2 = torch.randn_like(noise1)

        # 每个 agent 只看自己的局部观测（这里仍假设 o1=o[:1], o2=o[1:]）
        obs1 = next_obs_rep[..., 0:1].reshape(B * n_particles, -1)
        obs2 = next_obs_rep[..., 1:2].reshape(B * n_particles, -1)

        a1_next = actor1(obs1, noise1)
        a2_next = actor2(obs2, noise2)
        a_next  = torch.cat([a1_next, a2_next], dim=-1)            # [B*K, 2]

        q_next = target_critic(
            batch_next_obs.repeat_interleave(n_particles, 0),
            a_next
        ).view(B, n_particles)

        # soft-value  α·log(1/K Σ e^{Q/α})   ← 关键补上 -log K
        v_next = alpha * (
            torch.logsumexp(q_next / alpha, dim=1, keepdim=True) -
            math.log(n_particles)
        )

        q_target = batch_rewards + (1.0 - batch_dones.float()) * gamma * v_next

    # -------- 2. 当前 Q 估计 --------
    q_pred = critic(batch_obs, batch_actions)

    # -------- 3. TD 损失 --------
    loss = F.mse_loss(q_pred, q_target)

    # -------- 4. Adam 更新 --------
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # -------- 5. 监控指标 --------
    return loss.item(), q_target.mean().item(), q_pred.mean().item()
