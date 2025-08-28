# train_svgd_run.py
# 单次运行：SVGD + MASQL，支持 --warmup_path 复用共享 warm-up
# 训练过程不刷屏；仅在每个 seed 结束时打印一行最终结果。
# 仍然按 epoch 写 CSV（method, condition, seed, epoch, avg_reward, success）

import os, copy, random, argparse, pickle
import numpy as np
import pandas as pd
import torch

from Multi_Soft_SVGD.Environments.env import MaxOfTwoQuadraticsEnv
from Multi_Soft_SVGD.Networks.SVGDActor import MASQLPolicy
from Multi_Soft_SVGD.Networks.SoftQnetwork import SoftQNetwork
from Multi_Soft_SVGD.Update.Soft_Q_Critic import update_critic
from Multi_Soft_SVGD.Update.update_actor_svgd import update_actor_svgd
from Multi_Soft_SVGD.replay_buffers.replay_buffer import ReplayBuffer

def current_alpha(epoch, abegin, adur, astart, aend):
    if epoch < abegin: return astart
    if epoch >= abegin + adur: return aend
    frac = (epoch - abegin) / adur
    return astart + frac * (aend - astart)

def load_shared_warmup(replay: ReplayBuffer, path: str):
    with open(path, "rb") as f:
        buf = pickle.load(f)
    for (s, a, r, s2, d) in buf:
        replay.add(s, a, r, s2, d)
    return len(buf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup_path", type=str, default="", help="共享 warm-up 路径（pkl）。留空则随机 warm-up 1000 步")
    ap.add_argument("--out_csv", type=str, default="logs/curves.csv", help="按 epoch 记录的 CSV")
    ap.add_argument("--log_dir", type=str, default="logs", help="保存 npy/ckpt 的目录")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--steps_per_ep", type=int, default=60)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--k_particles", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--alpha_begin", type=int, default=100)
    ap.add_argument("--alpha_dur", type=int, default=15)
    ap.add_argument("--alpha_start", type=float, default=1.0)
    ap.add_argument("--alpha_end", type=float, default=0.001)
    ap.add_argument("--thresh", type=float, default=0.95, help="成功阈值")
    # 新增：静默控制
    ap.add_argument("--quiet", action="store_true",
                    help="静默模式：训练中不打印逐 epoch 日志，只在结束时打印最终结果")
    ap.add_argument("--log_every", type=int, default=0,
                    help="多少个 epoch 打印一次；0 表示仅在开始/结束打印（若未指定 --quiet）")
    args = ap.parse_args()

    # reproducibility
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # env & nets
    env = MaxOfTwoQuadraticsEnv()
    obs_dim, act_dim = 2, 2
    critic = SoftQNetwork(obs_dim, act_dim).to(device)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    target_critic = copy.deepcopy(critic).eval().requires_grad_(False)

    NOISE_DIM = 15
    actor1 = MASQLPolicy(obs_dim=1, act_dim=1, noise_dim=NOISE_DIM).to(device)
    actor2 = MASQLPolicy(obs_dim=1, act_dim=1, noise_dim=NOISE_DIM).to(device)
    replay = ReplayBuffer(capacity=200_000)

    def vlog_epoch(msg, epoch, total_epochs):
        if args.quiet:
            return
        if args.log_every <= 0:
            if epoch in (1, total_epochs):
                print(msg)
        else:
            if (epoch % args.log_every) == 0 or epoch in (1, total_epochs):
                print(msg)

    def vlog_misc(msg):
        if not args.quiet:
            print(msg)

    # ========== warm-up ==========
    if args.warmup_path:
        n = load_shared_warmup(replay, args.warmup_path)
        condition = "SHARED"
        vlog_misc(f"[warm-up] loaded shared buffer ({n}) from {args.warmup_path}")
    else:
        condition = "RND"
        vlog_misc(f"[warm-up] collecting {args.warmup_steps} transitions via untrained actors …")
        state = env.reset()
        for _ in range(args.warmup_steps):
            with torch.no_grad():
                s1 = torch.tensor([[state[0]]], device=device)
                s2 = torch.tensor([[state[1]]], device=device)
                z1 = torch.randn(1, NOISE_DIM, device=device) * 10
                z2 = torch.randn(1, NOISE_DIM, device=device) * 10
                a1 = actor1(s1, z1).item()
                a2 = actor2(s2, z2).item()
            next_state, reward, done, _ = env.step([a1, a2])
            replay.add(state, [a1, a2], reward, next_state, done)
            state = env.reset() if done else next_state
        vlog_misc(f"✓ warm-up finished, replay size = {len(replay)}")

    # ========== main training ==========
    epoch_rows = []
    step_counter = 0
    for epoch in range(1, args.epochs + 1):
        alpha_now = current_alpha(epoch, args.alpha_begin, args.alpha_dur, args.alpha_start, args.alpha_end)
        ep_return = 0.0
        state = env.reset()

        for _ in range(args.steps_per_ep):
            with torch.no_grad():
                s1 = torch.tensor([[state[0]]], device=device)
                s2 = torch.tensor([[state[1]]], device=device)
                z1 = torch.randn(1, NOISE_DIM, device=device)
                z2 = torch.randn(1, NOISE_DIM, device=device)
                a1 = actor1(s1, z1).item()
                a2 = actor2(s2, z2).item()
            next_state, r, done, _ = env.step([a1, a2])
            replay.add(state, [a1, a2], r, next_state, done)
            state = env.reset() if done else next_state
            ep_return += r
            step_counter += 1

            # updates
            if len(replay) >= args.batch_size:
                obs_b, act_b, r_b, next_b, done_b = replay.sample(args.batch_size)
                obs_b, act_b = obs_b.to(device), act_b.to(device)
                r_b, next_b, done_b = r_b.to(device), next_b.to(device), done_b.to(device)

                update_critic(
                    critic, target_critic, critic_opt,
                    actor1, actor2,
                    batch_obs=obs_b, batch_actions=act_b,
                    batch_rewards=r_b, batch_next_obs=next_b, batch_dones=done_b,
                    alpha=alpha_now, gamma=0.99, n_particles=args.k_particles)

                noise1 = torch.randn(args.batch_size * args.k_particles, NOISE_DIM, device=device) * 2
                noise2 = torch.randn(args.batch_size * args.k_particles, NOISE_DIM, device=device) * 2
                update_actor_svgd(0, actor1, actor2, critic,
                                  obs_b, noise1, noise2, args.k_particles,
                                  alpha=alpha_now, lr=3e-4)
                update_actor_svgd(1, actor2, actor1, critic,
                                  obs_b, noise2, noise1, args.k_particles,
                                  alpha=alpha_now, lr=3e-4)

                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - 0.001).add_(0.001 * p.data)

        avg_reward = ep_return / args.steps_per_ep
        epoch_rows.append({
            "method": "SVGD",
            "condition": condition,          # RND / SHARED
            "seed": args.seed,
            "epoch": epoch,
            "avg_reward": avg_reward,
            "success": int(avg_reward > args.thresh)
        })
        vlog_epoch(f"[seed {args.seed:03d}][{condition}] epoch {epoch:03d} | avgR {avg_reward:+.3f}",
                   epoch, args.epochs)

    # 保存 CSV
    df = pd.DataFrame(epoch_rows)
    df.to_csv(args.out_csv, index=False)

    # 结束时固定打印一行“最终结果”（不受 quiet 影响）
    final = epoch_rows[-1]
    print(f"[FINAL] seed={args.seed:03d} [{condition}] "
          f"last_epoch={final['epoch']} "
          f"avg_reward={final['avg_reward']:+.4f} "
          f"success={final['success']} -> {args.out_csv}")

if __name__ == "__main__":
    main()
