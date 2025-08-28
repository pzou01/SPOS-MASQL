# train_spos_run2.py
# 单次运行：SPOS + MASQL，支持 drift/noise 开关做消融
# 输出：每个 epoch 一行 CSV（method, variant, seed, epoch, avg_reward, success）

import os, copy, random, argparse, pickle
import numpy as np
import pandas as pd
import torch

from Multi_Soft_SPOS.Environments.env import MaxOfTwoQuadraticsEnv
from Multi_Soft_SPOS.Networks.SVGDActor import MASQLPolicy
from Multi_Soft_SPOS.Networks.SoftQnetwork import SoftQNetwork
from Multi_Soft_SPOS.Update.Soft_Q_Critic import update_critic
from Multi_Soft_SPOS.Update.update_actor_spos2 import update_actor_spos_batched2
from Multi_Soft_SPOS.replay_buffers.replay_buffer import ReplayBuffer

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
    # -------- args --------
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup_path", type=str, default="",
                        help="共享 warm-up pkl；留空则随机 warm-up")
    parser.add_argument("--out_csv", type=str, default="logs/curves.csv")
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--steps_per_ep", type=int, default=60)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--k_particles", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--alpha_begin", type=int, default=100)
    parser.add_argument("--alpha_dur", type=int, default=15)
    parser.add_argument("--alpha_start", type=float, default=1.0)
    parser.add_argument("--alpha_end", type=float, default=0.001)
    parser.add_argument("--thresh", type=float, default=0.95)
    # SPOS 相关
    parser.add_argument("--step_size", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--opt_lr", type=float, default=3e-5)
    # 消融开关（与 run_ablation.sh 对齐）
    parser.add_argument("--no_drift", action="store_true",
                        help="关闭 drift 项（做 Noise-only）")
    parser.add_argument("--no_noise", action="store_true",
                        help="关闭 Brownian 噪声（做 Drift-only）")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    # 设定 variant 标签，便于后续合并/画图
    if args.no_drift and not args.no_noise:
        variant = "NOISE_ONLY"
    elif args.no_noise and not args.no_drift:
        variant = "DRIFT_ONLY"
    elif not args.no_drift and not args.no_noise:
        variant = "SPOS_FULL"
    else:
        # 两个都关（不常用），仍然标注
        variant = "SPOS_CUSTOM"

    # reproducibility & io
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.log_dir, exist_ok=True)
    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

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
    actor1_opt = torch.optim.Adam(actor1.parameters(), lr=args.opt_lr)
    actor2_opt = torch.optim.Adam(actor2.parameters(), lr=args.opt_lr)
    replay = ReplayBuffer(capacity=200_000)

    # ========== warm-up ==========
    if args.warmup_path:
        n = load_shared_warmup(replay, args.warmup_path)
        condition = "SHARED"
        if not args.quiet:
            print(f"[warm-up] loaded shared buffer ({n}) from {args.warmup_path}")
    else:
        condition = "RND"
        if not args.quiet:
            print(f"[warm-up] collecting {args.warmup_steps} transitions via untrained actors …")
        state = env.reset()
        for _ in range(args.warmup_steps):
            with torch.no_grad():
                s1 = torch.tensor([[state[0]]], device=device)
                s2 = torch.tensor([[state[1]]], device=device)
                z1 = torch.randn(1, NOISE_DIM, device=device) * 10
                z2 = torch.randn(1, NOISE_DIM, device=device) * 10
                a1 = actor1(s1, z1).item()
                a2 = actor2(s2, z2).item()
            ns, r, done, _ = env.step([a1, a2])
            replay.add(state, [a1, a2], r, ns, done)
            state = env.reset() if done else ns
        if not args.quiet:
            print(f"✓ warm-up finished, replay size = {len(replay)}")

    # ========== main training ==========
    epoch_rows = []
    step_counter = 0

    for epoch in range(1, args.epochs + 1):
        alpha_now = current_alpha(epoch, args.alpha_begin, args.alpha_dur,
                                  args.alpha_start, args.alpha_end)
        ep_return = 0.0
        state = env.reset()

        for _ in range(args.steps_per_ep):
            # 与环境交互
            with torch.no_grad():
                s1 = torch.tensor([[state[0]]], device=device)
                s2 = torch.tensor([[state[1]]], device=device)
                z1 = torch.randn(1, NOISE_DIM, device=device)
                z2 = torch.randn(1, NOISE_DIM, device=device)
                a1 = actor1(s1, z1).item()
                a2 = actor2(s2, z2).item()
            ns, r, done, _ = env.step([a1, a2])
            replay.add(state, [a1, a2], r, ns, done)
            state = env.reset() if done else ns
            ep_return += r
            step_counter += 1

            # 更新
            if len(replay) >= args.batch_size:
                obs_b, act_b, r_b, next_b, done_b = replay.sample(args.batch_size)
                obs_b, act_b = obs_b.to(device), act_b.to(device)
                r_b, next_b, done_b = r_b.to(device), next_b.to(device), done_b.to(device)

                update_critic(
                    critic, target_critic, critic_opt,
                    actor1, actor2,
                    batch_obs=obs_b, batch_actions=act_b,
                    batch_rewards=r_b, batch_next_obs=next_b, batch_dones=done_b,
                    alpha=alpha_now, gamma=0.99, n_particles=args.k_particles
                )

                noise1 = torch.randn(args.batch_size * args.k_particles, NOISE_DIM, device=device) * 2
                noise2 = torch.randn(args.batch_size * args.k_particles, NOISE_DIM, device=device) * 2

                # actor1
                update_actor_spos_batched2(
                    agent_i=0, actor=actor1, other_actor=actor2, critic=critic,
                    obs_batch=obs_b, noise_i=noise1, noise_other=noise2, K=args.k_particles,
                    alpha=alpha_now, step_size=args.step_size, beta=args.beta,
                    optimizer=actor1_opt, epoch=epoch, max_epoch=args.epochs, step=step_counter,
                    drift_on=(not args.no_drift), noise_on=(not args.no_noise)
                )
                # actor2
                update_actor_spos_batched2(
                    agent_i=1, actor=actor2, other_actor=actor1, critic=critic,
                    obs_batch=obs_b, noise_i=noise2, noise_other=noise1, K=args.k_particles,
                    alpha=alpha_now, step_size=args.step_size, beta=args.beta,
                    optimizer=actor2_opt, epoch=epoch, max_epoch=args.epochs, step=step_counter,
                    drift_on=(not args.no_drift), noise_on=(not args.no_noise)
                )

                # soft update
                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(1.0 - 0.001).add_(0.001 * p.data)

        avg_reward = ep_return / args.steps_per_ep
        epoch_rows.append({
            "method": "SPOS",
            "variant": variant,          # SPOS_FULL / DRIFT_ONLY / NOISE_ONLY / SPOS_CUSTOM
            "condition": condition,      # 记录 warm-up 来源（RND/SHARED）
            "seed": args.seed,
            "epoch": epoch,
            "avg_reward": avg_reward,
            "success": int(avg_reward > args.thresh),
        })
        if not args.quiet:
            print(f"[seed {args.seed:03d}][{variant}] epoch {epoch:03d} | avgR {avg_reward:+.3f}")

    # 保存 CSV
    df = pd.DataFrame(epoch_rows)
    df.to_csv(args.out_csv, index=False)


    last_epoch = df["epoch"].max()
    last_avg = float(df.loc[df["epoch"] == last_epoch, "avg_reward"].mean())
    last_succ = int(last_avg > args.thresh)
    print(
        f"[SVGD][seed {args.seed:03d}] FINAL  epoch={last_epoch}  avgR={last_avg:+.3f}  success={last_succ}  -> {args.out_csv}")


if __name__ == "__main__":
    main()
