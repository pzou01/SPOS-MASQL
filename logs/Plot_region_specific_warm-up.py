# plot_quadrant_curves.py
# 读取 logs/warmup_quadrants_curves.csv 并画更美观的大图（均值 ± 95% CI）

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="warmup_quadrants_curves.csv",
                    help="输入 CSV（包含列：epoch, avg_reward, warmup）")
    ap.add_argument("--outdir", default="figs",
                    help="输出目录")
    ap.add_argument("--title", default="SVGD with Region-specific Warm-up (mean ± 95% CI)",
                    help="图标题")
    ap.add_argument("--ymin", type=float, default=-1.0, help="y 轴最小值")
    ap.add_argument("--ymax", type=float, default=1.05, help="y 轴最大值")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 读数据
    df = pd.read_csv(args.csv)

    # 兼容列名
    assert {"epoch","avg_reward"}.issubset(df.columns), "CSV 需要列 epoch, avg_reward"
    if "warmup" not in df.columns:
        raise ValueError("CSV 需要 warmup 列（Q1/Q2/Q3/Q4/CENTER）")

    # 排序：Q1 Q2 Q3 Q4 CENTER
    order = ["Q1","Q2","Q3","Q4","CENTER"]
    df["warmup"] = pd.Categorical(df["warmup"], categories=order, ordered=True)

    # 画图风格（论文风）
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 18,
        "axes.titlesize": 24,
        "axes.labelsize": 22,
        "legend.fontsize": 18,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })
    sns.set_style("whitegrid")

    # 自定义调色（对比度好、避免太花）
    palette = {
        "Q1": "#1f77b4",     # 蓝
        "Q2": "#ff7f0e",     # 橙
        "Q3": "#2ca02c",     # 绿
        "Q4": "#d62728",     # 红
        "CENTER": "#9467bd", # 紫
    }

    fig = plt.figure(figsize=(14, 7.5))        # 更大画布
    ax = plt.gca()

    # 主曲线：均值 ± 95% CI
    sns.lineplot(
        data=df,
        x="epoch", y="avg_reward",
        hue="warmup",
        hue_order=order,
        estimator="mean",
        errorbar=("ci", 95),
        n_boot=1000,
        linewidth=3,
        ax=ax,
        palette=palette
    )

    # 细节打磨
    ax.set_title(args.title, pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average Reward")
    ax.set_ylim(args.ymin, args.ymax)
    ax.axhline(0.0, color="#666666", linewidth=1.2, alpha=0.6)  # y=0 辅助线
    ax.grid(True, axis="y", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.grid(False, axis="x")

    # 传奇（图例）放左上、白底、带边框
    #leg = ax.legend(title="Warm-up", loc="upper left", frameon=True)
    # 右下
    leg = ax.legend(title="Warm-up", loc="lower right", frameon=True)

    leg.get_frame().set_linewidth(1.0)
    leg.get_frame().set_edgecolor("#aaaaaa")
    leg.get_frame().set_alpha(0.95)

    fig.tight_layout()
    out_png = os.path.join(args.outdir, "quadrant_reward_ci_beauty.png")
    out_pdf = os.path.join(args.outdir, "quadrant_reward_ci_beauty.pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    print(f"✓ saved: {out_png}\n✓ saved: {out_pdf}")

if __name__ == "__main__":
    main()
