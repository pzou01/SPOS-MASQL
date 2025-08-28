# -*- coding: utf-8 -*-
"""
train_sac_batch.py —— 批量跑 多智能体 SAC（Gaussian+tanh actor, 双Q）并导出 CSV
用法：
python -m Multi_Soft_ACTOR.Train.train_sac_batch \
       --n_runs 100 \
       --out data/sac_results.csv \
       --log_dir logs/sac
"""
import os, copy, argparse, random
import numpy as np
import pandas as pd
import torch

from Multi_Soft_ACTOR.Environments.env import MaxOfTwoQuadraticsEnv
from Multi_Soft_ACTOR.Networks.SoftQnetwork import SoftQNetwork
from Multi_Soft_ACTOR.Networks.Actor import GaussianTanhActor
from Multi_Soft_ACTOR.Update.Soft_Q_Critic import update_critics_sac, soft_update
from Multi_Soft_ACTOR.Update.Actor_update import update_actor_sac
from Multi_Soft_ACTOR.replay_buffers.replay_buffer import ReplayBuffer

# ──────────────────────────────────────────────────────────────
def run_experiment(seed: int, base_log_dir: str) -> float:
    """
    跑一次完整 SAC 训练，返回最后一个 epoch 的平均 reward。
    中间日志保存在 base_log_dir/seedXXX/
    """
    # reproducibility
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    log_dir = os.path.join(base_log_dir, f"seed{seed:03d}")
    os.makedirs(log_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 超参 —— 与 SVGD/MASQL 对齐
    GAMMA        = 0.99
    BATCH_SIZE   = 32
    WARMUP_STEPS = 1_000
    EPOCHS       = 150
    STEPS_PER_EP = 100
    POLYAK_TAU   = 0.001

    # α 温度退火：100→115 epoch，1.0→0.001
    ALPHA_START, ALPHA_END = 1.0, 0.001
    ANNEAL_BEGIN, ANNEAL_DUR = 100, 15
    def current_alpha(epoch: int) -> float:
        if epoch < ANNEAL_BEGIN: return ALPHA_START
        if epoch >= ANNEAL_BEGIN + ANNEAL_DUR: return ALPHA_END
        frac = (epoch - ANNEAL_BEGIN) / ANNEAL_DUR
        return ALPHA_START + frac * (ALPHA_END - ALPHA_START)

    # 环境 & 网络
    env = MaxOfTwoQuadraticsEnv()
    obs_dim, act_dim = 2, 2  # joint critic 输入

    # 双 Q + 目标网络
    q1 = SoftQNetwork(obs_dim, act_dim).to(device)
    q2 = SoftQNetwork(obs_dim, act_dim).to(device)
    tq1 = copy.deepcopy(q1).eval().requires_grad_(False)
    tq2 = copy.deepcopy(q2).eval().requires_grad_(False)
    q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)

    # 两个高斯 actor（各看各自的标量观测）
    actor1 = GaussianTanhActor(obs_dim=1, act_dim=1).to(device)
    actor2 = GaussianTanhActor(obs_dim=1, act_dim=1).to(device)
    opt_a1  = torch.optim.Adam(actor1.parameters(), lr=3e-4)
    opt_a2  = torch.optim.Adam(actor2.parameters(), lr=3e-4)

    replay = ReplayBuffer(capacity=200_000)

    # ── warm-up：用未训练的 Gaussian actors 收集 1000 步 ─────────────
    state = env.reset()
    warmup_actions = []
    for _ in range(WARMUP_STEPS):
        with torch.no_grad():
            s1 = torch.tensor([[state[0]]], device=device)
            s2 = torch.tensor([[state[1]]], device=device)
            a1, _ = actor1(s1, deterministic=False, with_logprob=False)
            a2, _ = actor2(s2, deterministic=False, with_logprob=False)
            a = [a1.item(), a2.item()]
        warmup_actions.append(a)
        nxt, r, d, _ = env.step(a)
        replay.add(state, a, r, nxt, d)
        state = env.reset() if d else nxt
    np.save(os.path.join(log_dir, "warmup_actions_sac.npy"), np.array(warmup_actions))

    # ── main training ──────────────────────────────────────────
    epoch_rewards = []
    state = env.reset()

    for epoch in range(1, EPOCHS + 1):
        alpha_now = current_alpha(epoch)
        ep_ret, executed = 0.0, []

        for _ in range(STEPS_PER_EP):
            # 执行动作
            with torch.no_grad():
                s1 = torch.tensor([[state[0]]], device=device)
                s2 = torch.tensor([[state[1]]], device=device)
                a1, _ = actor1(s1, deterministic=False, with_logprob=False)
                a2, _ = actor2(s2, deterministic=False, with_logprob=False)
                a = [a1.item(), a2.item()]
            executed.append(a)

            # 环境交互 + 写入回放
            nxt, r, done, _ = env.step(a)
            replay.add(state, a, r, nxt, done)
            state = env.reset() if done else nxt
            ep_ret += r

            # 梯度更新
            if len(replay) >= BATCH_SIZE:
                obs_b, act_b, r_b, next_b, done_b = replay.sample(BATCH_SIZE)
                obs_b, act_b = obs_b.to(device), act_b.to(device)
                r_b, next_b, done_b = r_b.to(device), next_b.to(device), done_b.to(device)

                # critics
                _ = update_critics_sac(q1, q2, tq1, tq2, q_opt,
                                       actor1, actor2,
                                       obs_b, act_b, r_b, next_b, done_b,
                                       alpha=alpha_now, gamma=GAMMA)
                # actors（交替）
                _ = update_actor_sac(0, actor1, actor2, q1, q2, opt_a1, obs_b, alpha=alpha_now)
                _ = update_actor_sac(1, actor2, actor1, q1, q2, opt_a2, obs_b, alpha=alpha_now)

                # 目标网络软更新
                soft_update(q1, tq1, POLYAK_TAU)
                soft_update(q2, tq2, POLYAK_TAU)

        # 记录 epoch 统计
        avg_r = ep_ret / STEPS_PER_EP
        epoch_rewards.append(avg_r)
        np.save(os.path.join(log_dir, f"exec_actions_sac_epoch{epoch:03d}.npy"),
                np.array(executed))

    # 返回最后一个 epoch 的平均奖励
    return float(epoch_rewards[-1])

# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_runs", type=int, default=1,
                        help="随机种子 0..n_runs-1")
    parser.add_argument("--out", default="data/sac_results.csv",
                        help="CSV 结果文件路径")
    parser.add_argument("--log_dir", default="logs/sac",
                        help="各 run 的日志根目录")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    records = []
    for seed in range(args.n_runs):
        print(f"===== [SAC] Seed {seed:03d} =====")
        final_avg = run_experiment(seed, args.log_dir)
        print(f"[Seed {seed:03d}] final avg_reward = {final_avg:.4f}")
        records.append({"seed": seed, "final_avg_reward": final_avg})

    pd.DataFrame(records).to_csv(args.out, index=False)
    print(f"\n✓ 已保存 {args.n_runs} 条结果 → {args.out}")
