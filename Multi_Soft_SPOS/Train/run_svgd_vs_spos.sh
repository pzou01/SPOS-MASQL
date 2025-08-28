#!/usr/bin/env bash
set -euo pipefail

# ── 1) 找到项目根并让 python 能导包 ──
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
ROOT_DIR="$( dirname "$( dirname "$SCRIPT_DIR" )" )"     # 项目根（包含 Multi_Soft_SVGD/ 与 Multi_Soft_SPOS/）
echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

# ── 2) 输出目录 ──
OUT_DIR="logs/compare_60_rnd"
mkdir -p "$OUT_DIR/svgd" "$OUT_DIR/spos"

# ── 3) 60 个种子（0..59），都用各自随机 warm-up（不传 --warmup_path） ──
for k in $(seq 0 59); do
  echo "== [SVGD] seed $k =="
  python -m Multi_Soft_SVGD.Train.train_svgd_run \
    --seed "$k" \
    --out_csv "$OUT_DIR/svgd/seed_${k}.csv" \
    --quiet

  echo "== [SPOS] seed $k =="
  python -m Multi_Soft_SPOS.Train.train_spos_run \
    --seed "$k" \
    --out_csv "$OUT_DIR/spos/seed_${k}.csv" \
    --quiet
done

# ── 4) 合并 CSV ──
python - <<'PY'
import os, glob, pandas as pd
OUT_DIR = "logs/compare_60_rnd"
def load_dir(d):
    files = sorted(glob.glob(os.path.join(d,"*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
svgd = load_dir(os.path.join(OUT_DIR,"svgd"))
spos = load_dir(os.path.join(OUT_DIR,"spos"))
df   = pd.concat([svgd, spos], ignore_index=True)
os.makedirs("logs", exist_ok=True)
df.to_csv("logs/svgd_spos_60_curves.csv", index=False)
print("✓ saved -> logs/svgd_spos_60_curves.csv  rows:", len(df))
PY

# ── 5) 出图（均值±95%CI & 最终成功率±95%CI） ──
python - <<'PY'
import os, numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
os.makedirs("figs", exist_ok=True)
df = pd.read_csv("logs/svgd_spos_60_curves.csv")

sns.set_style("whitegrid"); sns.set_context("talk")

# (a) Reward vs Epoch（mean ± 95% CI）
plt.figure(figsize=(11.5,6.2))
ax = sns.lineplot(
    data=df, x="epoch", y="avg_reward",
    hue="method", estimator="mean", errorbar=("ci",95), linewidth=2
)
ax.set_xlabel("Epoch"); ax.set_ylabel("Average Reward")
ax.set_title("SVGD vs SPOS (60 seeds, per-seed random warm-up)\nmean ± 95% CI")
ax.legend(title="Method", loc="lower right", frameon=True)
plt.tight_layout(); plt.savefig("figs/svgd_spos_60_reward_ci.png", dpi=300)

# (b) Final success rate (≥0.95) ±95% CI
last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last.groupby("method")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"])/stats["count"].clip(lower=1))

plt.figure(figsize=(7.2,5.2))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["method"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("SVGD vs SPOS — Final Success (60 seeds)")
plt.tight_layout(); plt.savefig("figs/svgd_spos_60_final_success.png", dpi=300)

print("\nFinal success summary (mean over seeds):")
print(stats.rename(columns={"mean":"success_rate","count":"n","sum":"succ_n"}))
PY

echo "All done ✅  See figs/svgd_spos_60_reward_ci.png & figs/svgd_spos_60_final_success.png"
