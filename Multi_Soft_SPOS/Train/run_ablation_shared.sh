#!/usr/bin/env bash
set -euo pipefail

# 1) 项目根 & PYTHONPATH
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &>/dev/null && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"
ROOT_DIR="$( dirname "$PKG_DIR" )"
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

# 2) 生成一份“全局随机 1000 条” shared warm-up（两个变体共用）
SHARED_PKL="Multi_Soft_SPOS/Train/data/shared_warmup.pkl"
python -m Multi_Soft_SPOS.Train.make_shared_warmup --out "$SHARED_PKL"
echo "[INFO] shared warm-up -> $SHARED_PKL"

# 3) 跑 0..59 共 60 个种子（仅两组），都使用同一份 shared_warmup.pkl
OUTROOT="logs/compare_60_shared_variants"
mkdir -p "$OUTROOT/drift_only" "$OUTROOT/noise_only"

for k in $(seq 0 59); do
  echo "== [SPOS Drift-only | shared] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --warmup_path "$SHARED_PKL" \
    --no_noise \
    --out_csv "$OUTROOT/drift_only/seed_${k}.csv" \
    --quiet

  echo "== [SPOS Noise-only | shared] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run2 \
    --seed "$k" \
    --warmup_path "$SHARED_PKL" \
    --no_drift \
    --out_csv "$OUTROOT/noise_only/seed_${k}.csv" \
    --quiet
done

# 4) 合并两组 CSV（保持原有汇总 + 额外打印成功次数）
python - <<'PY'
import os, glob, pandas as pd, numpy as np

root = "logs/compare_60_shared_variants"

def load_dir(d, force_variant):
    files = sorted(glob.glob(os.path.join(root, d, "seed_*.csv")))
    dfs = []
    for f in files:
        df = pd.read_csv(f)
        df["variant"] = force_variant
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

drft = load_dir("drift_only", "DRIFT_ONLY")
nois = load_dir("noise_only", "NOISE_ONLY")
df   = pd.concat([drft, nois], ignore_index=True)

os.makedirs(root, exist_ok=True)
out_csv = os.path.join(root, "two_variants_curves_shared.csv")
df.to_csv(out_csv, index=False)
print(f"✓ merged -> {out_csv} rows:", len(df))

# 额外打印：每组的最终成功率统计 & 成功次数
last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last.groupby("variant")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"]) / stats["count"].clip(lower=1))
print("\nFinal success summary (shared warm-up, 60 seeds):")
print(stats.rename(columns={"mean":"success_rate","count":"n","sum":"succ_n"}))
PY

# 5) 画两张图：曲线 ±95%CI；期末成功率 ±95%CI
python - <<'PY'
import os, numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
root = "logs/compare_60_shared_variants"
df = pd.read_csv(os.path.join(root, "two_variants_curves_shared.csv"))

sns.set_style("whitegrid"); sns.set_context("talk")
os.makedirs("figs", exist_ok=True)

# (a) Reward vs Epoch
plt.figure(figsize=(12,6.5))
sns.lineplot(
    data=df, x="epoch", y="avg_reward", hue="variant",
    estimator="mean", errorbar=("ci",95), linewidth=2
)
plt.xlabel("Epoch"); plt.ylabel("Average Reward")
plt.title("SPOS Ablation (shared warm-up): Drift-only vs Noise-only (mean ± 95% CI)")
plt.legend(title="Variant"); plt.tight_layout()
plt.savefig(os.path.join("figs", "two_variants_shared_reward_ci.png"), dpi=300)

# (b) Final success
last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last.groupby("variant")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"])/stats["count"].clip(lower=1))

plt.figure(figsize=(7.8,5.2))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["variant"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("Final Success (shared warm-up): Drift-only vs Noise-only")
plt.tight_layout()
plt.savefig(os.path.join("figs", "two_variants_shared_final_success.png"), dpi=300)
PY

echo "Done ✅  CSV: $OUTROOT/two_variants_curves_shared.csv  Figures in figs/"
