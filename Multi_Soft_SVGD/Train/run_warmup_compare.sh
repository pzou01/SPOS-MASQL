#!/usr/bin/env bash
set -euo pipefail

# ── 1) 解析路径：找到项目根（包含 Multi_Soft_SVGD/ 的那一层） ──
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"                 # .../Multi_Soft_SVGD
ROOT_DIR="$( dirname "$PKG_DIR" )"                   # 项目根：.../multi_agent_master_finly

echo "[INFO] project root = $ROOT_DIR"
cd "$ROOT_DIR"

# 让 python 能找到包（更保险）
export PYTHONPATH="$ROOT_DIR"

# ── 2) 生成共享 warm-up（一次） ──
python -m Multi_Soft_SVGD.Train.make_shared_warmup   # 产生 data/shared_warmup.pkl

# ── 3) 跑两组：RND vs SHARED（先小样本试跑 0..1，之后改 0..29/49） ──
mkdir -p logs/wu_rnd logs/wu_shared

for k in $(seq 0 59); do
  echo "== RND seed $k =="
  python -m Multi_Soft_SVGD.Train.train_svgd_run \
    --seed "$k" \
    --out_csv "logs/wu_rnd/seed_${k}.csv"

  echo "== SHARED seed $k =="
  python -m Multi_Soft_SVGD.Train.train_svgd_run \
    --seed "$k" \
    --warmup_path "Multi_Soft_SVGD/Train/data/shared_warmup.pkl" \
    --out_csv "logs/wu_shared/seed_${k}.csv"
done

# ── 4) 合并 CSV ──
python - <<'PY'
import pandas as pd, glob, os
def load_dir(d):
    files = sorted(glob.glob(os.path.join(d,"*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
rnd = load_dir("logs/wu_rnd")
shd = load_dir("logs/wu_shared")
df  = pd.concat([rnd, shd], ignore_index=True)
os.makedirs("logs", exist_ok=True)
df.to_csv("logs/warmup_compare_curves.csv", index=False)
print("saved -> logs/warmup_compare_curves.csv  rows:", len(df))
PY

# ── 5) 出图 ──
python - <<'PY'
import pandas as pd, numpy as np, seaborn as sns, matplotlib.pyplot as plt, os
df = pd.read_csv("logs/warmup_compare_curves.csv")
os.makedirs("figs", exist_ok=True)
sns.set_style("whitegrid"); sns.set_context("talk")

plt.figure(figsize=(10,6))
sns.lineplot(data=df, x="epoch", y="avg_reward", hue="condition",
             estimator="mean", errorbar=("ci",95), linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Average Reward")
plt.title("SVGD: Random vs Shared Warm-up (mean ± 95% CI)")
plt.legend(title="Warm-up"); plt.tight_layout()
plt.savefig("figs/warmup_reward_ci.png", dpi=300)

last = df[df["epoch"]==df["epoch"].max()].copy()
stats = last.groupby("condition")["success"].agg(["mean","count","sum"]).reset_index()
stats["se"] = np.sqrt(stats["mean"]*(1-stats["mean"])/stats["count"].clip(lower=1))
plt.figure(figsize=(6,5))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96*stats["se"], capsize=6)
plt.xticks(x, stats["condition"]); plt.ylim(0,1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("SVGD: Final Success under Different Warm-up")
plt.tight_layout(); plt.savefig("figs/warmup_final_success.png", dpi=300)
print(stats)
PY

echo "All done. See figs/warmup_reward_ci.png and figs/warmup_final_success.png"
