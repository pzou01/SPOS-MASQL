# train_withpolicySample.py — MASQL (faithful to original paper)
# -------------------------------------------------------------
#  * warm‑up  : 1 000 random env steps (只写 replay，不做任何梯度更新)
#  * thereafter: 每个环境步都按 Algorithm‑1 顺序
#      ① 用当前 N 个 actor + SVGD 粒子采样 joint‑action
#      ② 写入 replay
#      ③ 更新 central critic
#      ④ 依次更新 N 个 actor
#      ⑤ 软更新 target‑critic
#  * α 退火: epoch 100 → 115, 线性 1.0→0.001
#  * 其余超参与 2018 MASQL 论文保持一致
# -------------------------------------------------------------

import os, copy, random
import numpy as np
import torch

from Multi_Soft_SVGD_F.Environments.env import MaxOfTwoQuadraticsEnv
from Multi_Soft_SVGD_F.Networks.SVGDActor import MASQLPolicy
from Multi_Soft_SVGD_F.Networks.SoftQnetwork import SoftQNetwork
from Multi_Soft_SVGD_F.Update.Soft_Q_Critic import update_critic
from Multi_Soft_SVGD_F.Update.update_actor_svgd import update_actor_svgd
from Multi_Soft_SVGD_F.replay_buffers.replay_buffer import ReplayBuffer

# ---------- reproducibility ----------
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------- device ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- algorithm hyper‑params ----------
GAMMA          = 0.99
K_PARTICLES    = 100            # 粒子数 (paper 用 50, 32 足够)
BATCH_SIZE     = 64
WARMUP_STEPS   = 4_000         # 论文原始 warm‑up
EPOCHS         = 150
STEPS_PER_EP   = 100           # 总交互 15 000
POLYAK_TAU     = 0.001
NOISE_DIM      = 15           # latent noise dim

# α 退火 schedule (paper: 100 → 115 epoch)
ALPHA_START   = 1.0
ALPHA_END     = 0.001
ANNEAL_BEGIN  = 100            # epoch idx (1‑based)
ANNEAL_DUR    = 15

os.makedirs("logs", exist_ok=True)

# ---------- env & networks ----------
env           = MaxOfTwoQuadraticsEnv()
obs_dim, act_dim = 2, 2        # critic 输入 / 动作维度 (joint)

critic           = SoftQNetwork(obs_dim, act_dim).to(device)
critic_opt       = torch.optim.Adam(critic.parameters(), lr=3e-4)

target_critic    = copy.deepcopy(critic).eval().requires_grad_(False)

actor1 = MASQLPolicy(obs_dim=1, act_dim=1, noise_dim=NOISE_DIM).to(device)
actor2 = MASQLPolicy(obs_dim=1, act_dim=1, noise_dim=NOISE_DIM).to(device)

replay = ReplayBuffer(capacity=200_000)

# ---------- utilities ----------
def current_alpha(epoch:int)->float:
    if epoch < ANNEAL_BEGIN:
        return ALPHA_START
    if epoch >= ANNEAL_BEGIN + ANNEAL_DUR:
        return ALPHA_END
    frac = (epoch - ANNEAL_BEGIN) / ANNEAL_DUR
    return ALPHA_START + frac * (ALPHA_END - ALPHA_START)


# ---------- 0. warm-up with **uniform random joint-action** ----------
print("[warm-up] collecting 1000 uniform-random transitions …", flush=True)
state = env.reset()
warmup_actions = []

for _ in range(WARMUP_STEPS):
    # ① 直接 Uniform(-10,10) 采 a1,a2
    a1, a2 = np.random.uniform(-10., 10., 2)

    warmup_actions.append([a1, a2])

    # 与环境交互
    next_state, reward, done, _ = env.step([a1, a2])

    # 写入 replay
    replay.add(state, [a1, a2], reward, next_state, done)
    state = env.reset() if done else next_state

# ---------- 后处理 ----------
warmup_actions = np.array(warmup_actions)
print(f"✓ warm-up finished, replay size = {len(replay)}")
print("warm-up action stats → a1: (min={:.2f}, max={:.2f}), a2: (min={:.2f}, max={:.2f})"
      .format(warmup_actions[:,0].min(), warmup_actions[:,0].max(),
              warmup_actions[:,1].min(), warmup_actions[:,1].max()))

# 保存到 logs/
os.makedirs("logs", exist_ok=True)
np.save("logs/warmup_actions.npy", warmup_actions)
print("warm-up joint-actions saved to logs/warmup_actions.npy")


state = env.reset()  # restart for main training



# ---------- 1. main training ----------
step_counter, critic_log, y_log, q_log = 0, [], [], []
step_ctr = 0 # step_counter
epoch_rewards = []  # ← 记录每个 epoch 平均 reward

for epoch in range(1, EPOCHS + 1):
    alpha_now = current_alpha(epoch)
    ep_return = 0.0


    executed = []  # 保存本 epoch 交互动作 (N,2)
    svgd_samp = []  # 保存本 epoch 第一批 SVGD 粒子 (≤K*B,2)

    for _ in range(STEPS_PER_EP):
        # -------- actor sampling --------
        with torch.no_grad():
            s1 = torch.tensor([[state[0]]], device=device)
            s2 = torch.tensor([[state[1]]], device=device)
            z1 = torch.randn(1, NOISE_DIM, device=device) * 20
            z2 = torch.randn(1, NOISE_DIM, device=device) * 20
            # actor 内部已 tanh→[-10,10]
            a1 = actor1(s1, z1).item()
            a2 = actor2(s2, z2).item()

        executed.append([a1, a2])

        next_state, reward, done, _ = env.step([a1, a2])
        replay.add(state, [a1, a2], reward, next_state, done)
        state = env.reset() if done else next_state

        ep_return += reward
        step_counter += 1

        # -------- critic & actors update (Algorithm‑1 交替) --------
        if len(replay) >= BATCH_SIZE:
            obs_b, act_b, r_b, next_b, done_b = replay.sample(BATCH_SIZE)
            obs_b, act_b = obs_b.to(device), act_b.to(device)
            r_b, next_b, done_b = r_b.to(device), next_b.to(device), done_b.to(device)

            # critic update
            loss_val, y_mean, q_mean = update_critic(
                critic, target_critic,
                critic_opt,
                actor1, actor2,
                batch_obs=obs_b,
                batch_actions=act_b,
                batch_rewards=r_b,
                batch_next_obs=next_b,
                batch_dones=done_b,
                alpha=alpha_now,
                gamma=GAMMA,
                n_particles=K_PARTICLES)

            critic_log.append(loss_val); y_log.append(y_mean); q_log.append(q_mean)

            # actor1 update + collect its粒子 once per epoch
            noise1 = torch.randn(BATCH_SIZE * K_PARTICLES, NOISE_DIM, device=device) * 20
            #noise2 = torch.randn_like(noise1) * 10
            noise2 = torch.randn(BATCH_SIZE * K_PARTICLES, NOISE_DIM, device=device) * 20
            with torch.no_grad():
                # 记录粒子 (只记录第一批，避免爆内存)
                if len(svgd_samp) == 0:
                    obs_rep = obs_b.repeat_interleave(K_PARTICLES, 0)
                    a1_p = actor1(obs_rep[:, 0:1], noise1).cpu()
                    a2_p = actor2(obs_rep[:, 1:2], noise2).cpu()
                    svgd_samp = torch.cat([a1_p, a2_p], dim=1).numpy()



            # actor‑1 update
            noise1 = torch.randn(BATCH_SIZE * K_PARTICLES, NOISE_DIM, device=device)
            noise2 = torch.randn_like(noise1)
            update_actor_svgd(0, actor1, actor2, critic,
                              obs_b, noise1, noise2, K_PARTICLES,
                              alpha=alpha_now, lr=3e-4)
            # actor‑2 update
            update_actor_svgd(1, actor2, actor1, critic,
                              obs_b, noise2, noise1, K_PARTICLES,
                              alpha=alpha_now, lr=3e-4)

            # soft‑update target critic
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.data.mul_(1.0-POLYAK_TAU).add_(POLYAK_TAU*p.data)

    # ---------- epoch summary ----------
    loss_avg = float(np.mean(critic_log)) if critic_log else float('nan')
    y_avg    = float(np.mean(y_log))      if y_log      else float('nan')
    q_avg    = float(np.mean(q_log))      if q_log      else float('nan')

    exec_arr = np.array(executed)
    a1_mean, a2_mean = exec_arr.mean(0)
    a1_std, a2_std = exec_arr.std(0)
    avg_reward = ep_return / STEPS_PER_EP  # 每步平均 reward
    #print(f"Epoch {epoch:03d} | α {alpha_now:.3f} | steps {step_counter:05d} "
         # f"| EpRet {ep_return:+.3f} | Replay {len(replay):05d} "
         # f"| ȳ {y_avg:+.3f} | Q̄ {q_avg:+.3f} | Loss̄ {loss_avg:.4e} | a1={a1_mean:+.2f}±{a1_std:.2f} | a2={a2_mean:+.2f}±{a2_std:.2f} | AvgR {avg_reward:+.3f}")
    print(f"Epoch {epoch:03d} | α {alpha_now:.3f} | steps {step_counter:05d} "
          f"| Replay {len(replay):05d} "
          f"| ȳ {y_avg:+.3f} | Q̄ {q_avg:+.3f} | Loss̄ {loss_avg:.4e} | a1={a1_mean:+.2f}±{a1_std:.2f} | a2={a2_mean:+.2f}±{a2_std:.2f} | AvgR {avg_reward:+.3f}")


    critic_log.clear(); y_log.clear(); q_log.clear()
    epoch_rewards.append(
        avg_reward)  # 追加到列表f"Ep {epoch:03d} | α {alpha_now:.3f} | a1={a1_mean:+.2f}±{a1_std:.2f} | a2={a2_mean:+.2f}±{a2_std:.2f} | EpRet {ep_ret:+.3f}")

    # 保存数据以便离线画图 2-1 真实执行动作 (exec)
    np.save(f"logs/exec_actions_epoch{epoch:03d}.npy", exec_arr)
    print(f"  ↳ saved logs/exec_actions_epoch{epoch:03d}.npy (N={len(exec_arr)})")

    if len(svgd_samp): # 2-2 SVGD 粒子快照 (particles)
        np.save(f"logs/svgd_particles_epoch{epoch:03d}.npy", svgd_samp)
        print(f"  ↳ saved logs/svgd_particles_epoch{epoch:03d}.npy (N={len(svgd_samp)})")

# 保存 epoch 奖励曲线，便于后续画图 # 2-3 epoch 回报曲线
np.save("logs/epoch_rewards.npy", np.array(epoch_rewards))
print("saved per-epoch average rewards to logs/epoch_rewards.npy")


print("Training finished.")

os.makedirs("checkpoints", exist_ok=True)
torch.save(critic.state_dict(), "logs/critic_final.pt")
print("✓ critic weights saved to logs/critic_final.pt")
