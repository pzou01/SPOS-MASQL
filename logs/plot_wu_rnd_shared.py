# plot_wu_rnd_shared.py
# 自动读取当前目录下的 wu_rnd/ 和 wu_shared/，生成并排大图

import os
import glob
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def read_many_csv(dirpath: str) -> pd.DataFrame:
    """读取某个条件目录下的所有 seed_*.csv 并合并。"""
    paths = sorted(glob.glob(os.path.join(dirpath, "seed_*.csv")))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in: {dirpath}")
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        needed = {"method", "condition", "seed", "epoch", "avg_reward", "success"}
        if not needed.issubset(df.columns):
            raise ValueError(f"{p} missing required columns. Need: {needed}")
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def mean_ci95(x: np.ndarray):
    """均值 ± 95% CI 半宽"""
    x = np.asarray(x, dtype=float)
    mu = float(np.mean(x))
    if len(x) <= 1:
        return mu, 0.0
    se = float(np.std(x, ddof=1)) / math.sqrt(len(x))
    return mu, 1.96 * se

def build_success_summary(df: pd.DataFrame) -> pd.DataFrame:
    """取每个 seed 的最后一个 epoch 的 success。"""
    last = df.sort_values("epoch").groupby("seed", as_index=False).tail(1)
    return last[["seed", "success"]]

def aggregate_reward(df: pd.DataFrame) -> pd.DataFrame:
    """按 epoch 聚合 avg_reward 为均值和 95% CI"""
    rows = []
    for ep, g in df.groupby("epoch"):
        mu, ci = mean_ci95(g["avg_reward"].values)
        rows.append({"epoch": int(ep), "mean": mu, "ci": ci})
    return pd.DataFrame(rows).sort_values("epoch")

def main():
    # 默认目录（当前目录下必须有 wu_rnd/ 和 wu_shared/）
    rnd_dir = "./wu_rnd"
    #shr_dir = "./wu_shared"
    shr_dir = "./compare_60_shared/svgd"
    outdir = "./figs"
    os.makedirs(outdir, exist_ok=True)

    # 读数据
    df_rnd = read_many_csv(rnd_dir)
    df_shr = read_many_csv(shr_dir)

    # -------- (a) 成功率 --------
    succ_rnd = build_success_summary(df_rnd)
    succ_shr = build_success_summary(df_shr)

    rnd_mu, rnd_ci = mean_ci95(succ_rnd["success"].values)
    shr_mu, shr_ci = mean_ci95(succ_shr["success"].values)

    bar_means = [rnd_mu, shr_mu]
    bar_errs  = [rnd_ci, shr_ci]
    labels = ["RND", "SHARED"]

    # -------- (b) 奖励曲线 --------
    reward_rnd = aggregate_reward(df_rnd)
    reward_shr = aggregate_reward(df_shr)

    # -------- 画图 --------

    plt.rcParams.update({
        "font.family": "serif",  # 改成衬线体，更像论文
        "font.size": 22,  # 基础字体大小
        "axes.titlesize": 26,  # 图标题 (a)(b)
        "axes.labelsize": 28,  # 坐标轴标题 (Success, Reward, Epoch)
        "xtick.labelsize": 20,  # x 轴刻度
        "ytick.labelsize": 20,  # y 轴刻度
        "legend.fontsize": 22,  # 图例 (RND, SHARED)
    })

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    # (a) Success bar
    ax = axs[0]
    x = np.arange(len(labels))
    ax.bar(x, bar_means, yerr=bar_errs, capsize=6, width=0.55,
           edgecolor="black", linewidth=1.2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Final Success Rate")
    ax.set_title("(a) SVGD: Success")
    ax.set_ylim(0, 1.05)
    for xi, mu, ci in zip(x, bar_means, bar_errs):
        ax.text(xi, mu + ci + 0.05, f"{mu:.2f}", ha="center", fontsize=13)

    # (b) Reward curve
    ax = axs[1]
    for name, tbl in [("RND", reward_rnd), ("SHARED", reward_shr)]:
        ax.plot(tbl["epoch"], tbl["mean"], label=name, linewidth=2.2)
        ax.fill_between(tbl["epoch"], tbl["mean"] - tbl["ci"], tbl["mean"] + tbl["ci"], alpha=0.25)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Reward")
    ax.set_title("(b) SVGD: Reward(mean ± CI)")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.legend(loc="lower right")

    fig.tight_layout(w_pad=2.5)

    # 保存
    out_png = os.path.join(outdir, "svgd_wu_combined.png")
    out_pdf = os.path.join(outdir, "svgd_wu_combined.pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    print(f"Saved:\n  {out_png}\n  {out_pdf}")

if __name__ == "__main__":
    main()
