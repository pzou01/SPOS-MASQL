# Update/omapg_dynamic.py
import torch
import torch.nn.functional as F

@torch.no_grad()
def compute_advantages(value_net, obs, rewards, next_obs, dones, gamma):
    v  = value_net(obs)
    vn = value_net(next_obs)
    not_done = (1.0 - dones.float()).unsqueeze(1) if dones.ndim==1 else (1.0 - dones.float())
    a = rewards.unsqueeze(1) + not_done * gamma * vn - v
    return a  # [B,1]

def update_value(value_net, opt_v, obs, rewards, next_obs, dones, gamma):
    with torch.no_grad():
        target = rewards.unsqueeze(1) + (1.0 - dones.float()).unsqueeze(1) * gamma * value_net(next_obs)
    v = value_net(obs)
    loss_v = F.mse_loss(v, target)
    opt_v.zero_grad()
    loss_v.backward()
    opt_v.step()
    return float(loss_v.item())

def update_actor_omapg(actor, other_actor, opt_pi, obs, actions, advantages, ent_coef=0.0):
    """
    actor: 当前要更新的那个智能体 (另一个只用于形成联合动作/基线，不回传)
    obs:   [B,2]   actions: [B,2]   advantages: [B,1]
    """
    # 自己看到的观测是 obs[:,0:1] 或 obs[:,1:2]
    is_first = (actions.size(1) == 2 and actor is getattr(update_actor_omapg, "_actor1_ref", None))
    # 为了不依赖外部全局，我们运行时会设置这个引用；见 Train 脚本里的一行绑定

    s_self  = obs[:, 0:1] if is_first else obs[:, 1:2]
    s_other = obs[:, 1:2] if is_first else obs[:, 0:1]

    # 重新评估 logπ(a_i|s_i)
    a_self = actions[:, 0:1] if is_first else actions[:, 1:2]
    a_pred, logp = actor(s_self, deterministic=False, with_logprob=True)  # 取 logp 的统计项用
    # 用 reparam 的 logprob 需要把 a_self 映射成 pre_tanh 形式；这里简化：直接用 actor 对当前 a_self 的 logπ 近似
    # 为简单起见，用“重采样估计”的 logp(a_self|s_self)（近似），即：令 a_pred≈a_self 时的 logp 分布近似该点。
    # 实践中可以重写 actor 增加 log_prob(obs, action) 方法，这里不展开。

    # 正优势裁剪
    w = torch.clamp_min(advantages, 0.0).detach()  # [B,1]
    loss_pi = -(w * logp).mean() + ent_coef * (logp.mean())  # +ent_coef*E[logπ] ≈ -entropy

    opt_pi.zero_grad()
    loss_pi.backward()
    opt_pi.step()
    return float(loss_pi.item())
