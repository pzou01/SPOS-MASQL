#!/usr/bin/env bash
set -euo pipefail

# 1) 项目根 & PYTHONPATH
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &>/dev/null && pwd )"
ROOT_DIR="$( dirname "$( dirname "$SCRIPT_DIR" )" )"
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

# 2) 生成一份“全局随机 1000 条” shared warm-up（两方法共用）
SHARED_PKL="Multi_Soft_SPOS/Train/data/shared_warmup.pkl"
python -m Multi_Soft_SPOS.Train.make_shared_warmup --out "$SHARED_PKL"
echo "[INFO] shared warm-up -> $SHARED_PKL"

# 3) 跑 60 个种子，SVGD & SPOS 都使用同一份 shared_warmup.pkl
OUT_DIR="logs/compare_60_shared"
mkdir -p "$OUT_DIR/svgd" "$OUT_DIR/spos"

for k in $(seq 0 59); do
  echo "== [SVGD | shared] seed $k =="
  python -m Multi_Soft_SVGD.Train.train_svgd_run \
    --seed "$k" \
    --warmup_path "$SHARED_PKL" \
    --out_csv "$OUT_DIR/svgd/seed_${k}.csv" \
    --quiet

  echo "== [SPOS | shared] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run3 \
    --seed "$k" \
    --warmup_path "$SHARED_PKL" \
    --out_csv "$OUT_DIR/spos/seed_${k}.csv" \
    --quiet
done

# 4) 合并 CSV
python - <<'PY'
import os, glob, pandas as pd
OUT_DIR = "logs/compare_60_shared"
def load_dir(d):
    fs = sorted(glob.glob(os.path.join(d,"seed_*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
svgd = load_dir(os.path.join(OUT_DIR,"svgd"))
spos = load_dir(os.path.join(OUT_DIR,"spos"))
df   = pd.concat([svgd, spos], ignore_index=True)
os.makedirs("logs", exist_ok=True)
df.to_csv("logs/svgd_spos_60_shared_curves.csv", index=False)
print("✓ saved -> logs/svgd_spos_60_shared_curves.csv rows:", len(df))
PY

# 5) 出图：均值±95%CI & 最终成功率±95%CI
python - <<'PY'
import os, numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
os.makedirs("figs", exist_ok=True)
df = pd.read_csv("logs/svgd_spos_60_shared_curves.csv")

sns.set_style("whitegrid"); sns.set_context("talk")

# (a) Reward vs Epoch
plt.figure(figsize=(12,6.5))
ax = sns.lineplot(
    data=df, x="epoch", y="avg_reward", hue="method",
    estimator="mean", errorbar=("ci",95), linewidth=2
)
ax.set_xlabel("Epoch"); ax.set_ylabel("Average Reward")
ax.set_title("SVGD vs SPOS (60 seeds, same shared warm-up)\nmean ± 95% CI")
ax.legend(title="Method", loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig("figs/svgd_spos_60_shared_reward_ci.png", dpi=300)

# (b) Final success rate (≥0.95)
last_ep = df["epoch"].max()
last = df[df["epoch"]==last_ep].copy()
stats = last.groupby("method")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"]) / stats["count"].clip(lower=1))

# ✅ 打印时保留成功率、总运行数、成功次数
print("\nFinal success summary (mean over 60 seeds):")
print(stats.rename(columns={
    "mean":"success_rate",
    "count":"n",
    "sum":"succ_n"   # 成功次数
}))

plt.figure(figsize=(8,5.2))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["method"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("SVGD vs SPOS — Final Success (shared warm-up, 60 seeds)")
plt.tight_layout()
plt.savefig("figs/svgd_spos_60_shared_final_success.png", dpi=300)
PY

echo "All done ✅  See figs/svgd_spos_60_shared_*.png and logs/svgd_spos_60_shared_curves.csv"
