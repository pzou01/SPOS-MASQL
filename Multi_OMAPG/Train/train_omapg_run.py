# Multi_OMAPG/Train/train_omapg_run.py
# OMAPG (dynamic) — 兼容统一曲线输出 + 安静模式 + shared warm-up 标记
import os
import argparse
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from Multi_OMAPG.Environments.env import MTQDynamicEnv
from Multi_OMAPG.Networks.Actor import GaussianTanhActor
from Multi_OMAPG.Networks.ValueNet import ValueNet
from Multi_OMAPG.Update.omapg_dynamic import (
    update_value, compute_advantages, update_actor_omapg
)

# ---------------- args ----------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup_path", type=str, default=None, help="shared_warmup.pkl (仅用于标记条件)")
    p.add_argument("--out_csv", type=str, required=True)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()

# ---------------- utils ----------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

@torch.no_grad()
def eval_once(env, actor1, actor2, H, hit_thresh=0.9):
    """
    用确定性动作做一次评测。
    返回: ep_return, 命中最优脊的比例(0~1), 终点位置
    """
    s = env.reset()
    ep_ret, hits = 0.0, 0
    end_pos = (0.0, 0.0)
    for _ in range(H):
        s1 = torch.tensor([[s[0]]], dtype=torch.float32, device=actor1.mu.weight.device)
        s2 = torch.tensor([[s[1]]], dtype=torch.float32, device=actor2.mu.weight.device)
        a1, _ = actor1(s1, deterministic=True, with_logprob=False)
        a2, _ = actor2(s2, deterministic=True, with_logprob=False)
        a = np.array([a1.item(), a2.item()], dtype=np.float32)
        s, r, d, _ = env.step(a)
        ep_ret += float(r)
        if r > hit_thresh:
            hits += 1
        end_pos = (a[0], a[1])
        if d:
            break
    return ep_ret, hits / float(env.horizon), end_pos

def to_tensors(batch, device):
    obs      = torch.tensor(np.stack([b[0] for b in batch], axis=0), dtype=torch.float32, device=device)
    actions  = torch.tensor(np.stack([b[1] for b in batch], axis=0), dtype=torch.float32, device=device)
    rewards  = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
    next_obs = torch.tensor(np.stack([b[3] for b in batch], axis=0), dtype=torch.float32, device=device)
    dones    = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=device)
    return obs, actions, rewards, next_obs, dones

def collect_rollout(env, actor1, actor2, H):
    """随机（非确定性）动作收集一条 on-policy 轨迹"""
    device = next(actor1.parameters()).device
    s = env.reset()
    traj = []
    for _ in range(H):
        with torch.no_grad():
            s1 = torch.tensor([[s[0]]], device=device)
            s2 = torch.tensor([[s[1]]], device=device)
            a1, _ = actor1(s1, deterministic=False, with_logprob=False)
            a2, _ = actor2(s2, deterministic=False, with_logprob=False)
            a = np.array([a1.item(), a2.item()], dtype=np.float32)
        s_next, r, d, _ = env.step(a)
        traj.append((s.copy(), a.copy(), float(r), s_next.copy(), float(d)))
        s = s_next
        if d:
            break
    return traj

# ---------------- main ----------------
def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- hyper ----------------
    MAX_STEP = 0.2
    HORIZON  = 75
    GAMMA    = 0.99
    EPOCHS   = 150
    EPISODES_PER_EPOCH = 4
    BATCH_SIZE_UPDATE  = 256

    ENT_START, ENT_END = 0.01, 0.0
    ANNEAL_BEGIN, ANNEAL_DUR = 100, 15
    def current_entropy_coef(epoch: int) -> float:
        if epoch < ANNEAL_BEGIN: return ENT_START
        if epoch >= ANNEAL_BEGIN + ANNEAL_DUR: return ENT_END
        frac = (epoch - ANNEAL_BEGIN) / ANNEAL_DUR
        return ENT_START + frac * (ENT_END - ENT_START)

    # shared / rnd 条件标签（仅写进 CSV 便于后续分组）
    condition = "SHARED" if args.warmup_path else "RND"

    # ---------------- env / nets ----------------
    env = MTQDynamicEnv(max_abs=10.0, max_step=MAX_STEP, horizon=HORIZON,
                        reward_scale=0.1, seed=args.seed)

    actor1 = GaussianTanhActor(obs_dim=1, act_dim=1,
                               act_low=-MAX_STEP, act_high=+MAX_STEP).to(device)
    actor2 = GaussianTanhActor(obs_dim=1, act_dim=1,
                               act_low=-MAX_STEP, act_high=+MAX_STEP).to(device)
    value  = ValueNet(obs_dim=2, hidden_dim=100).to(device)

    opt_a1 = torch.optim.Adam(actor1.parameters(), lr=3e-4)
    opt_a2 = torch.optim.Adam(actor2.parameters(), lr=3e-4)
    opt_v  = torch.optim.Adam(value.parameters(),  lr=3e-4)

    # 训练曲线缓存（每个 epoch 1 行）
    rows = []

    # ---------------- training loop ----------------
    for epoch in range(1, EPOCHS + 1):
        ent_coef = current_entropy_coef(epoch)

        # 1) 收集 on-policy 数据
        memory, ep_rets = [], []
        for _ in range(EPISODES_PER_EPOCH):
            traj = collect_rollout(env, actor1, actor2, HORIZON)
            ep_rets.append(sum(x[2] for x in traj))
            memory.extend(traj)

        obs, actions, rewards, next_obs, dones = to_tensors(memory, device=device)

        # 2) 更新 value（多小批）
        ds_v = TensorDataset(obs, rewards, next_obs, dones)
        dl_v = DataLoader(ds_v, batch_size=min(BATCH_SIZE_UPDATE, len(ds_v)), shuffle=True)
        for _obs, _rew, _nobs, _dn in dl_v:
            update_value(value, opt_v, _obs, _rew, _nobs, _dn, gamma=GAMMA)

        # 3) 计算优势 A = r + γV(s') - V(s)
        with torch.no_grad():
            adv = compute_advantages(value, obs, rewards, next_obs, dones, gamma=GAMMA)   # [B,1]

        # 4) 只对“正优势”样本更新（注意把掩码压成一维！）
        pos = (adv.squeeze(-1) > 0)         # [B] 布尔
        if pos.any():
            w = adv[pos].squeeze(-1)        # [M] 权重（正优势）
            ds_a = TensorDataset(obs[pos], actions[pos], w)
            dl_a = DataLoader(ds_a, batch_size=min(BATCH_SIZE_UPDATE, len(ds_a)), shuffle=True)
            for _obs, _act, _w in dl_a:
                update_actor_omapg(actor1, actor2, opt_a1, _obs, _act, _w, ent_coef=ent_coef)
                update_actor_omapg(actor2, actor1, opt_a2, _obs, _act, _w, ent_coef=ent_coef)

        # 5) 评测（确定性动作）
        ep_ret = float(np.mean(ep_rets))
        eval_ret, hit_ratio, _end = eval_once(env, actor1, actor2, H=HORIZON, hit_thresh=0.9)
        # 定义“成功”：命中最优脊占比 > 0（可按需改为 >0.5 等）
        success = 1 if hit_ratio > 0.0 else 0

        # 记录一行
        rows.append({
            "method": "OMAPG",
            "condition": condition,
            "seed": args.seed,
            "epoch": epoch,
            "avg_reward": ep_ret,
            "success": success,
        })

        # 按需打印
        if not args.quiet:
            print(f"[OMAPG] Ep {epoch:03d} | ent {ent_coef:.4f} | AvgEpRet {ep_ret:+.3f} "
                  f"| eval_hit {hit_ratio*100:.1f}%")

    # ---------------- 保存 CSV ----------------
    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)

    # 最后一行安静模式汇总输出
    last = df.iloc[-1]
    print(f"[OMAPG][seed {args.seed:03d}] FINAL  epoch={int(last['epoch'])}  "
          f"avgR={last['avg_reward']:+.3f}  success={int(last['success'])}  -> {args.out_csv}")

if __name__ == "__main__":
    main()
