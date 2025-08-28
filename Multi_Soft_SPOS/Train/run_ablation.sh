#!/usr/bin/env bash
set -euo pipefail

# 1) 项目根 & PYTHONPATH
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &>/dev/null && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"
ROOT_DIR="$( dirname "$PKG_DIR" )"
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

OUTROOT="logs/compare_60_rnd"
mkdir -p "$OUTROOT/drift_only" "$OUTROOT/noise_only"

# 2) 跑 0..59 共 60 个种子（仅两组）
for k in $(seq 0 59); do
  echo "== [SPOS Drift-only] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --no_noise \
    --out_csv "$OUTROOT/drift_only/seed_${k}.csv" \
    --quiet

  echo "== [SPOS Noise-only] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --no_drift \
    --out_csv "$OUTROOT/noise_only/seed_${k}.csv" \
    --quiet
done

# 3) 合并两组 CSV
python - <<'PY'
import os, glob, pandas as pd
root = "logs/compare_60_rnd"

def load_dir(d, force_variant):
    files = sorted(glob.glob(os.path.join(root, d, "seed_*.csv")))
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["variant"] = force_variant
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

drft = load_dir("drift_only",  "DRIFT_ONLY")
nois = load_dir("noise_only",  "NOISE_ONLY")
df   = pd.concat([drft, nois], ignore_index=True)

os.makedirs(root, exist_ok=True)
df.to_csv(os.path.join(root, "two_variants_curves.csv"), index=False)
print("✓ merged ->", os.path.join(root, "two_variants_curves.csv"), "rows:", len(df))
PY

# 4) 先画两组对比图（可选）
python - <<'PY'
import os, numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
root = "logs/compare_60_rnd"
df = pd.read_csv(os.path.join(root, "two_variants_curves.csv"))

sns.set_style("whitegrid"); sns.set_context("talk")
os.makedirs("figs", exist_ok=True)

# 曲线 ±95% CI
plt.figure(figsize=(12,6.5))
sns.lineplot(data=df, x="epoch", y="avg_reward", hue="variant",
             estimator="mean", errorbar=("ci",95), linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Average Reward")
plt.title("SPOS Ablation: Drift-only vs Noise-only (mean ± 95% CI)")
plt.legend(title="Variant"); plt.tight_layout()
plt.savefig(os.path.join("figs", "two_variants_reward_ci.png"), dpi=300)

# 期末成功率
last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last.groupby("variant")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"])/stats["count"].clip(lower=1))

plt.figure(figsize=(7.5,5))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["variant"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("Final Success: Drift-only vs Noise-only")
plt.tight_layout()
plt.savefig(os.path.join("figs", "two_variants_final_success.png"), dpi=300)
print(stats)
PY

echo "Done ✅  CSV: $OUTROOT/two_variants_curves.csv  Figures in figs/"
