#!/usr/bin/env bash
set -euo pipefail

# === 0) 找到项目根并设置 PYTHONPATH（保证 python -m 能导包）===
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"               # .../Multi_Soft_SPOS
ROOT_DIR="$( dirname "$PKG_DIR" )"                 # 项目根
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

# 跑多少个种子（默认 30，改这里即可）
NUM_SEEDS=60

# === 1) 生成共享 warm-up（如已存在会覆盖）===
python -m Multi_Soft_SPOS.Train.make_shared_warmup \
  --out "Multi_Soft_SPOS/Train/data/shared_warmup.pkl"

# === 2) 跑两组：RND vs SHARED（SPOS）===
OUT_RND="logs/spos_wu_rnd"
OUT_SHD="logs/spos_wu_shared"
mkdir -p "$OUT_RND" "$OUT_SHD"

for k in $(seq 0 $((NUM_SEEDS-1))); do
  echo "== [SPOS RND] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --out_csv "$OUT_RND/seed_${k}.csv" \
    --quiet

  echo "== [SPOS SHARED] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --warmup_path "Multi_Soft_SPOS/Train/data/shared_warmup.pkl" \
    --out_csv "$OUT_SHD/seed_${k}.csv" \
    --quiet
done

# === 3) 合并 CSV 为一张总表 ===
python - <<'PY'
import os, glob, pandas as pd
def load_dir(d):
    files = sorted(glob.glob(os.path.join(d,"seed_*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()

rnd = load_dir("logs/spos_wu_rnd")
shd = load_dir("logs/spos_wu_shared")
for df, name in [(rnd,"RND"), (shd,"SHARED")]:
    if not df.empty:
        df["condition"] = name
        df["method"] = "SPOS"

df = pd.concat([rnd, shd], ignore_index=True)
os.makedirs("logs", exist_ok=True)
df.to_csv("logs/spos_warmup_compare_curves.csv", index=False)
print("✓ saved -> logs/spos_warmup_compare_curves.csv  rows:", len(df))
PY

# === 4) 画两张图：均值曲线 ±95%CI & 最终成功率 ===
python - <<'PY'
import os, pandas as pd, numpy as np, seaborn as sns, matplotlib.pyplot as plt
os.makedirs("figs", exist_ok=True)
df = pd.read_csv("logs/spos_warmup_compare_curves.csv")

sns.set_style("whitegrid"); sns.set_context("talk")

# (a) Reward vs Epoch（mean ± 95% CI）
plt.figure(figsize=(12,6.5))
sns.lineplot(
    data=df, x="epoch", y="avg_reward", hue="condition",
    estimator="mean", errorbar=("ci",95), linewidth=2
)
plt.xlabel("Epoch"); plt.ylabel("Average Reward")
plt.title("SPOS: Random vs Shared Warm-up (mean ± 95% CI)")
plt.legend(title="Warm-up")
plt.tight_layout()
plt.savefig("figs/spos_warmup_reward_ci.png", dpi=300)

# (b) Final success rate (≥0.95) ±95% CI
last_epoch = df["epoch"].max()
last = df[df["epoch"]==last_epoch].copy()
stats = last.groupby("condition")["success"].agg(["mean","count"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"]) / stats["count"].clip(lower=1))

plt.figure(figsize=(8.2,5.0))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["condition"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("SPOS: Final Success under Different Warm-up")
plt.tight_layout()
plt.savefig("figs/spos_warmup_final_success.png", dpi=300)
print(stats)
print("✓ saved figs/spos_warmup_reward_ci.png & spos_warmup_final_success.png")
PY

echo "All done ✅  See figs/spos_warmup_*.png and logs/spos_warmup_compare_curves.csv"
