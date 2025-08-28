# plot_reward_vs_critic.py
# ---------------------------------------------------------
# 并排对比：左 = 真实 reward  | 右 = Critic Q 估值
# ---------------------------------------------------------
import numpy as np
import torch
import matplotlib.pyplot as plt

# ---------- 0. 载入 critic ----------
from Multi_soft_svgd_original.Networks.SoftQnetwork import SoftQNetwork   # ← 按你的包结构
critic = SoftQNetwork(obs_dim=2, act_dim=2)
critic.load_state_dict(torch.load("logs/critic_final.pt",
                                 map_location="cpu"))
critic.eval()

# ---------- 1. 构造动作网格 ----------
N = 201                              # 网格分辨率（调大更细）
a_vals = np.linspace(-10, 10, N)
A1, A2 = np.meshgrid(a_vals, a_vals) # 形状 (N,N)

# ---------- 2. 计算 critic Q ----------
with torch.no_grad():
    joint_a = torch.tensor(np.stack([A1, A2], axis=-1)
                           .reshape(-1, 2), dtype=torch.float32)
    state   = torch.tensor([[0., 1.]], dtype=torch.float32)
    s_rep   = state.expand(joint_a.size(0), -1)
    Q_pred  = critic(s_rep, joint_a).reshape(N, N).numpy()

# ---------- 3. 计算环境真 reward ----------
def true_reward(a1, a2):
    h1,h2 = 0.8,1.0
    x1,y1,x2,y2 = -5.,-5., 5.,5.
    s1,s2,c = 3.,1., 10.
    f1 = h1 * ( -((a1-x1)/s1)**2 - ((a2-y1)/s1)**2 )
    f2 = h2 * ( -((a1-x2)/s2)**2 - ((a2-y2)/s2)**2 ) + c
    return 0.1 * max(f1, f2)

reward_true = np.vectorize(true_reward)(A1, A2)

# ---------- 4. 画并排等高填色图 ----------
fig, axes = plt.subplots(1, 2, figsize=(10,4))

# 左：真实 reward
levels = np.linspace(reward_true.min(), reward_true.max(), 21)
c0 = axes[0].contourf(A1, A2, reward_true, levels=levels, cmap="RdBu_r")
axes[0].set_title("True reward f(s=[0,1], a1,a2)")
axes[0].set_xlabel("a1"); axes[0].set_ylabel("a2")
axes[0].grid(alpha=.3); plt.colorbar(c0, ax=axes[0])

# 右：Critic Q
levels_q = np.linspace(Q_pred.min(), Q_pred.max(), 21)
c1 = axes[1].contourf(A1, A2, Q_pred, levels=levels_q, cmap="RdBu_r")
axes[1].set_title("Critic Q(s=[0,1], a1,a2)")
axes[1].set_xlabel("a1"); axes[1].set_ylabel("a2")
axes[1].grid(alpha=.3); plt.colorbar(c1, ax=axes[1])

plt.tight_layout()
plt.savefig("reward_vs_Q.png", dpi=150)
plt.show()
print("✓ 图像已保存：reward_vs_Q.png")

# ------------------------------------------------------------------
# 5. 额外探测几个离散动作点，并打印 “Q 估值 vs. 真实 reward”
# ------------------------------------------------------------------
probe_actions = np.array([
    [  5.,   5.],
    [ -5.,  -5.],
    [ 10.,  10.],
    [-10.,  10.],
], dtype=np.float32)

with torch.no_grad():
    a_tensor = torch.tensor(probe_actions)
    s_tensor = torch.tensor([[0., 1.]]).expand(len(probe_actions), -1)  # 同一状态
    q_probe  = critic(s_tensor, a_tensor).squeeze().numpy()            # (4,)

# 计算真实 reward
true_probe = np.array([true_reward(a[0], a[1]) for a in probe_actions])

# 打印对比表
print("\n===== Critic Q 估值 vs. True Reward  (s = [0,1]) =====")
print("  a1      a2   |    Q(s,a)    |   r_true")
print("----------------------------------------------")
for (a1, a2), qv, rv in zip(probe_actions, q_probe, true_probe):
    print(f"{a1:6.1f} {a2:6.1f} | {qv:11.4f} | {rv:8.4f}")
print("==============================================")
