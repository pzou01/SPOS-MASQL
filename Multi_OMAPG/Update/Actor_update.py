# Update/Actor_update.py
import torch

def update_actor_sac(agent_id: int, actor_i, actor_j, q1, q2, actor_opt,
                     obs_b: torch.Tensor, alpha: float):
    """
    Update one agent's actor at a time.
    agent_id = 0 更新 actor_i 视为 agent1；=1 则视为 agent2。
    另一方的动作从其当前策略采样但不回传梯度。
    """
    if agent_id == 0:
        s_i, s_j = obs_b[:, 0:1], obs_b[:, 1:2]
    else:
        s_i, s_j = obs_b[:, 1:2], obs_b[:, 0:1]

    a_i, logp_i = actor_i(s_i, deterministic=False, with_logprob=True)
    with torch.no_grad():
        a_j, _ = actor_j(s_j, deterministic=False, with_logprob=True)

    if agent_id == 0:
        a_joint = torch.cat([a_i, a_j], dim=-1)
    else:
        a_joint = torch.cat([a_j, a_i], dim=-1)

    q_min = torch.minimum(q1(obs_b, a_joint), q2(obs_b, a_joint))
    # J_pi = E[ α logπ_i(a_i|s_i) - Q_min(s, a_joint) ]
    loss_pi = (alpha * logp_i - q_min).mean()

    actor_opt.zero_grad(set_to_none=True)
    loss_pi.backward()
    actor_opt.step()

    return loss_pi.item(), logp_i.mean().item(), q_min.mean().item()
