# Update/Soft_Q_Critic.py
import torch
import torch.nn.functional as F

@torch.no_grad()
def sac_bootstrap(tq1, tq2, actor1, actor2, next_obs: torch.Tensor, alpha: float):
    """V(s') = E_{a'~π}[ min(Q1,Q2)(s',a') - α log π(a'|s') ], with factorisation over agents."""
    s1 = next_obs[:, 0:1]
    s2 = next_obs[:, 1:2]
    a1_next, logp1 = actor1(s1, deterministic=False, with_logprob=True)
    a2_next, logp2 = actor2(s2, deterministic=False, with_logprob=True)
    a_next = torch.cat([a1_next, a2_next], dim=-1)
    q1n = tq1(next_obs, a_next)
    q2n = tq2(next_obs, a_next)
    qmin = torch.minimum(q1n, q2n)
    return qmin - alpha * (logp1 + logp2)

def update_critics_sac(q1, q2, tq1, tq2, q_opt,
                       actor1, actor2,
                       obs_b, act_b, r_b, next_b, done_b,
                       alpha: float, gamma: float = 0.99):
    """Double-Q loss + target bootstrap."""
    with torch.no_grad():
        v_next = sac_bootstrap(tq1, tq2, actor1, actor2, next_b, alpha)
        not_done = 1.0 - done_b.float()
        if not_done.ndim == 1:
            not_done = not_done.unsqueeze(1)
        y = r_b + not_done * gamma * v_next

    q1_pred = q1(obs_b, act_b)
    q2_pred = q2(obs_b, act_b)
    loss_q = F.mse_loss(q1_pred, y) + F.mse_loss(q2_pred, y)

    q_opt.zero_grad(set_to_none=True)
    loss_q.backward()
    q_opt.step()

    return loss_q.item(), y.mean().item(), (q1_pred.mean().item()+q2_pred.mean().item())/2.0

@torch.no_grad()
def soft_update(source_net, target_net, tau: float):
    for p, tp in zip(source_net.parameters(), target_net.parameters()):
        tp.data.mul_(1.0 - tau).add_(tau * p.data)
