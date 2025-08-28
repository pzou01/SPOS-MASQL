# plot_compare_four_shared.py
# 读取四个方法（SVGD / SPOS_FULL / SPOS_DRIFT_ONLY / SPOS_NOISE_ONLY）
# 的 seed_*.csv，画奖励曲线(均值±95%CI) + 最终成功率柱状图，并排导出。

import os, glob, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========== 1) 配置：目录 & 颜色 ==========
METHODS = {
    "SVGD": {
        "dir": "compare_60_shared/svgd",
        "color": "#1f77b4"  # 蓝
    },
    "SPOS_FULL": {
        "dir": "compare_60_shared/spos",
        "color": "#000000"  # 黑
    },
    "SPOS_DRIFT_ONLY": {
        "dir": "compare_60_shared_variants/drift_only",
        "color": "#2ca02c"  # 绿
    },
    "SPOS_NOISE_ONLY": {
        "dir": "compare_60_shared_variants/noise_only",
        "color": "#d62728"  # 红
    },
}

# 柱状图标签（换行显示）
# 柱状图标签（缩写）
DISPLAY = {
    "SVGD": "SVGD",
    "SPOS_FULL": "SPOS-F",
    "SPOS_DRIFT_ONLY": "SPOS-Dr",
    "SPOS_NOISE_ONLY": "SPOS-No",
}


OUTDIR = "figs"
OUT_PNG = os.path.join(OUTDIR, "compare_60_shared_four_combined.png")
OUT_PDF = os.path.join(OUTDIR, "compare_60_shared_four_combined.pdf")

# ========== 2) 工具函数 ==========
def read_many_csv(dirpath: str) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(dirpath, "seed_*.csv")))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in: {dirpath}")
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        need = {"method","condition","seed","epoch","avg_reward","success"}
        if not need.issubset(df.columns):
            raise ValueError(f"{p} missing columns; need {need}")
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def mean_ci95(x):
    x = np.asarray(x, dtype=float)
    mu = float(np.mean(x))
    if len(x) <= 1:
        return mu, 0.0
    se = float(np.std(x, ddof=1)) / math.sqrt(len(x))
    return mu, 1.96 * se

def final_success_per_seed(df: pd.DataFrame) -> pd.DataFrame:
    last = df.sort_values("epoch").groupby("seed", as_index=False).tail(1)
    return last[["seed","success"]]

def aggregate_reward(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ep, g in df.groupby("epoch"):
        mu, ci = mean_ci95(g["avg_reward"].values)
        rows.append({"epoch": int(ep), "mean": mu, "ci": ci})
    return pd.DataFrame(rows).sort_values("epoch")

# ========== 3) 主流程 ==========
def main():
    os.makedirs(OUTDIR, exist_ok=True)

    reward_curves = {}
    succ_stats = []

    for name, cfg in METHODS.items():
        df = read_many_csv(cfg["dir"])
        reward_curves[name] = aggregate_reward(df)

        succ_df = final_success_per_seed(df)
        mu, ci = mean_ci95(succ_df["success"].values)
        succ_stats.append({"name": name, "mean": mu, "ci": ci})

    # 样式
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 22,
        "axes.titlesize": 26,
        "axes.labelsize": 24,
        "legend.fontsize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
    })

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    # -------- (b) Reward（右） --------
    ax = axs[1]
    for name, cfg in METHODS.items():
        tbl = reward_curves[name]
        ax.plot(tbl["epoch"], tbl["mean"], label=name.replace("_", " "),
                linewidth=2.4, color=cfg["color"])
        ax.fill_between(tbl["epoch"], tbl["mean"]-tbl["ci"], tbl["mean"]+tbl["ci"],
                        alpha=0.22, color=cfg["color"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Reward")
    ax.set_title("(b) Reward(mean ± CI)")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=12)  # legend 缩小

    # -------- (a) Success（左） --------
    ax = axs[0]
    order = list(METHODS.keys())
    labels = [DISPLAY[n] for n in order]
    means = [next(s["mean"] for s in succ_stats if s["name"] == n) for n in order]
    cis = [next(s["ci"] for s in succ_stats if s["name"] == n) for n in order]
    colors = [METHODS[n]["color"] for n in order]

    x = np.arange(len(labels))
    ax.bar(x, means, yerr=cis, capsize=6, width=0.65,
           edgecolor="black", linewidth=1.2, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=18, rotation=0, ha="center")  # 改成水平缩写
    ax.set_ylabel("Final Success Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) Success")
    for xi, mu, ci in zip(x, means, cis):
        ax.text(xi, mu + ci + 0.03, f"{mu:.2f}", ha="center", va="bottom", fontsize=14)

    # 布局微调：整体稍向右、子图间距更宽
    fig.subplots_adjust(left=0.08, right=0.97, wspace=0.34,bottom=0.28)

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")

    fig.savefig(OUT_PDF)
    print(f"Saved:\n  {OUT_PNG}\n  {OUT_PDF}")

if __name__ == "__main__":
    main()
