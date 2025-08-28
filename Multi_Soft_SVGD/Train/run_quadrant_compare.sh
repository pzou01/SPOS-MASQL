#!/usr/bin/env bash
set -euo pipefail

# 1) 找到项目根目录并进入（保证 python -m 能导入包）
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"                 # .../Multi_Soft_SVGD
ROOT_DIR="$( dirname "$PKG_DIR" )"                   # 项目根
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

# 2) 生成 5 份 warm-up（如已存在会覆盖）
python -m Multi_Soft_SVGD.Train.make_quadrant_warmups   # 产生 data/warmup_Q*.pkl & warmup_CENTER.pkl

# 3) 跑 5 份 warm-up × 30 seeds
OUT_DIR="logs/wu_quadrants"
mkdir -p "$OUT_DIR"
REGS=("Q1" "Q2" "Q3" "Q4" "CENTER")

for REG in "${REGS[@]}"; do
  echo "== Warm-up ${REG} =="
  mkdir -p "${OUT_DIR}/${REG}"
  for k in $(seq 0 29); do
    python -m Multi_Soft_SVGD.Train.train_svgd_run \
      --seed "$k" \
      --warmup_path "Multi_Soft_SVGD/Train/data/warmup_${REG}.pkl" \
      --out_csv "${OUT_DIR}/${REG}/seed_${k}.csv" \
      --quiet
  done
done

# 4) 合并 CSV
python - <<'PY'
import pandas as pd, glob, os
rows=[]
for reg in ["Q1","Q2","Q3","Q4","CENTER"]:
    files = sorted(glob.glob(os.path.join("logs","wu_quadrants",reg,"seed_*.csv")))
    for f in files:
        df = pd.read_csv(f); df["warmup"]=reg; rows.append(df)
os.makedirs("logs", exist_ok=True)
pd.concat(rows, ignore_index=True).to_csv("logs/warmup_quadrants_curves.csv", index=False)
print("✓ saved -> logs/warmup_quadrants_curves.csv")
PY

# 5) 出两张图：均值曲线 ±95%CI、最终成功率 ±95%CI
python - <<'PY'
import os, pandas as pd, numpy as np, seaborn as sns, matplotlib.pyplot as plt
os.makedirs("figs", exist_ok=True)
df = pd.read_csv("logs/warmup_quadrants_curves.csv")

sns.set_style("whitegrid"); sns.set_context("talk")

# (a) Reward vs Epoch (mean ± 95% CI)
plt.figure(figsize=(10,6))
sns.lineplot(
    data=df, x="epoch", y="avg_reward",
    hue="warmup", estimator="mean", errorbar=("ci", 95), linewidth=2
)
plt.xlabel("Epoch"); plt.ylabel("Average Reward")
plt.title("SVGD with Region-specific Warm-up (mean ± 95% CI)")
plt.legend(title="Warm-up")
plt.tight_layout(); plt.savefig("figs/quadrant_reward_ci.png", dpi=300)

# (b) Final success rate (≥0.95) ±95% CI
last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last.groupby("warmup")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"])/stats["count"].clip(lower=1))
order = ["Q1","Q2","Q3","Q4","CENTER"]
stats["warmup"] = pd.Categorical(stats["warmup"], categories=order, ordered=True)
stats = stats.sort_values("warmup")

plt.figure(figsize=(8,5))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["warmup"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("SVGD: Final Success under Different Warm-up Regions")
plt.tight_layout(); plt.savefig("figs/quadrant_final_success.png", dpi=300)
print(stats)
print("✓ saved figs/quadrant_reward_ci.png & quadrant_final_success.png")
PY

echo "All done ✅  See: figs/quadrant_reward_ci.png  &  figs/quadrant_final_success.png"
