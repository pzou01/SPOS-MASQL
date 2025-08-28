# Multi_Soft_ACTOR/Update/OMAPG_update.py
import torch

def compute_advantage(rewards, baseline='batch_mean', ema=None, ema_beta=0.9):
    """
    rewards: [N, 1]
    返回 A 和 (可更新的) ema baseline
    """
    if baseline == 'batch_mean':
        b = rewards.mean()
    elif baseline == 'ema':
        if ema is None:
            ema = rewards.mean().item()
        ema = ema_beta * ema + (1-ema_beta) * rewards.mean().item()
        b = torch.tensor([ema], device=rewards.device)
    else:
        b = torch.zeros(1, device=rewards.device)
    A = rewards - b
    return A, ema

def update_actors_omapg(actor1, actor2, opt1, opt2,
                        logp1_b, logp2_b, rewards_b,
                        ent_coef=0.0, baseline='batch_mean',
                        ema=None, ema_beta=0.9):
    """
    logp*_b: [N,1]  —— rollouts时保存的 log π_i
    rewards_b: [N,1]
    """
    A, ema = compute_advantage(rewards_b, baseline=baseline, ema=ema, ema_beta=ema_beta)
    A_pos = torch.clamp(A, min=0.0)  # OMAPG 的 optimistic clipping

    # 共同的 joint 优势 —— 两个 actor 都乘同一个 A_pos
    # 也可以各自乘同一个（论文里就是把负优势裁零）
    loss1 = -(A_pos.detach() * logp1_b).mean() - ent_coef * (-logp1_b).mean()  # -H = E[logπ]
    loss2 = -(A_pos.detach() * logp2_b).mean() - ent_coef * (-logp2_b).mean()

    opt1.zero_grad(); loss1.backward(); opt1.step()
    opt2.zero_grad(); loss2.backward(); opt2.step()
    return {
        "loss_pi1": float(loss1.item()),
        "loss_pi2": float(loss2.item()),
        "A_mean": float(A.mean().item()),
        "A_pos_frac": float((A_pos>0).float().mean().item()),
        "baseline": float((rewards_b - A).mean().item()),
        "ema": ema
    }
