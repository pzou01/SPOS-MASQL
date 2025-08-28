#!/usr/bin/env bash
set -euo pipefail

# ===== 0) 基本设置 =====
NUM_SEEDS=${NUM_SEEDS:-60}   # 想改种子数量就导出：NUM_SEEDS=30 bash ...
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &>/dev/null && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"                   # .../Multi_Soft_SPOS
ROOT_DIR="$( dirname "$PKG_DIR" )"                     # 项目根
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

SHARED_PKL="Multi_Soft_SPOS/Train/data/shared_warmup.pkl"
OUT_DIR="logs/spos_shared_only"
mkdir -p "$OUT_DIR"

# ===== 1) 生成/复用共享 warm-up =====
if [[ ! -f "$SHARED_PKL" ]]; then
  echo "[INFO] building shared warm-up -> $SHARED_PKL"
  python -m Multi_Soft_SPOS.Train.make_shared_warmup
else
  echo "[INFO] reusing $SHARED_PKL"
fi

# ===== 2) 跑 SPOS (full)：所有种子都用同一份共享 warm-up =====
for k in $(seq 0 $((NUM_SEEDS-1))); do
  echo "== [SPOS full | shared WU] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --warmup_path "$SHARED_PKL" \
    --out_csv "$OUT_DIR/seed_${k}.csv" \
    --quiet
done

# ===== 3) 合并 CSV =====
python - <<'PY'
import os, glob, pandas as pd
out_dir = "logs/spos_shared_only"
files = sorted(glob.glob(os.path.join(out_dir, "seed_*.csv")))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
df.to_csv(os.path.join(out_dir, "spos_shared_curves.csv"), index=False)
print("✓ saved ->", os.path.join(out_dir, "spos_shared_curves.csv"), "rows:", len(df))
PY

# ===== 4) 画图 =====
python - <<'PY'
import os, numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
sns.set_style("whitegrid"); sns.set_context("talk")

out_dir = "logs/spos_shared_only"
fig_dir = "figs"; os.makedirs(fig_dir, exist_ok=True)
df = pd.read_csv(os.path.join(out_dir, "spos_shared_curves.csv"))

# (a) Reward vs Epoch（mean ± 95% CI）
plt.figure(figsize=(11.5,6.2))
ax = sns.lineplot(
    data=df, x="epoch", y="avg_reward",
    estimator="mean", errorbar=("ci",95), linewidth=2, color="#9467bd", label="SPOS (shared WU)"
)
ax.set_xlabel("Epoch"); ax.set_ylabel("Average Reward")
ax.set_title("SPOS (full) with shared warm-up — mean ± 95% CI")
ax.legend(loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "spos_shared_reward_ci.png"), dpi=300)

# (b) Final success rate (≥0.95)
last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last["success"].agg(['mean','count','sum']).to_frame().T
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"])/stats["count"].clip(lower=1))

plt.figure(figsize=(6.8,4.8))
x = np.arange(1)
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6, color="#9467bd")
plt.xticks(x, ["SPOS (shared WU)"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("SPOS final success (shared warm-up)")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "spos_shared_final_success.png"), dpi=300)

print("\nFinal success summary:")
print(stats.rename(columns={'mean':'success_rate','count':'n','sum':'succ_n'}))
print("✓ saved figs/spos_shared_reward_ci.png & figs/spos_shared_final_success.png")
PY

echo "All done ✅  See: figs/spos_shared_*.png and $OUT_DIR/spos_shared_curves.csv"
