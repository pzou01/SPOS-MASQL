# plot_ablation.py
import os, glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# === 修改这里为你的结果根目录 ===
ROOT = "logs/compare_60_rnd"
DIR_SVGD = os.path.join(ROOT, "svgd")
DIR_SPOS = os.path.join(ROOT, "spos")
DIR_DRIFT = os.path.join(ROOT, "drift_only")
DIR_NOISE = os.path.join(ROOT, "noise_only")

def load_dir(dir_path, method_label, is_variant=False, variant_label=None):
    """
    把目录下 seed_*.csv 读出来并“对齐列”：
    统一返回列：['method','seed','epoch','avg_reward','success']
    - SPOS/SVGD：原表没有 variant
    - 变体：method 固定用 'SPOS'，variant 拼到方法名里
    """
    want_cols = ["method", "seed", "epoch", "avg_reward", "success"]
    files = sorted(glob.glob(os.path.join(dir_path, "seed_*.csv")))
    print(f"[DEBUG] scan {dir_path}: files={len(files)}")

    dfs = []
    for f in files:
        df = pd.read_csv(f)
        # 兼容两种表头
        if "method" not in df.columns:
            df["method"] = method_label
        # 变体：把 method+variant 合成一个名字
        if is_variant:
            # 原表 method=SPOS, variant=DRIFT_ONLY/NOISE_ONLY
            v = variant_label if variant_label is not None else df.get("variant", "VAR").iloc[0]
            df["method"] = f"SPOS_{v}"
        else:
            # SPOS full：重命名为 SPOS_FULL（便于统一）
            if method_label == "SPOS":
                df["method"] = "SPOS_FULL"
            else:
                df["method"] = method_label

        # 只取需要的列（其余列即便存在也不影响）
        keep = ["method", "seed", "epoch", "avg_reward", "success"]
        missing = [c for c in keep if c not in df.columns]
        if missing:
            print(f"[WARN] {f} missing cols: {missing}  -> skipped")
            continue
        df = df[keep].copy()
        dfs.append(df)

    if not dfs:
        print(f"[WARN] no usable CSV in {dir_path}")
        return pd.DataFrame(columns=want_cols)

    out = pd.concat(dfs, ignore_index=True)
    # 强制类型，避免后续 sqrt 报类型错误
    out["seed"] = pd.to_numeric(out["seed"], errors="coerce").astype("Int64")
    out["epoch"] = pd.to_numeric(out["epoch"], errors="coerce")
    out["avg_reward"] = pd.to_numeric(out["avg_reward"], errors="coerce")
    out["success"] = pd.to_numeric(out["success"], errors="coerce").fillna(0).astype(int)
    print(f"[DEBUG] loaded {dir_path}: rows={len(out)}")
    return out

# 读取四组
df_svgd  = load_dir(DIR_SVGD,  "SVGD",      is_variant=False)
df_spos  = load_dir(DIR_SPOS,  "SPOS",      is_variant=False)           # => SPOS_FULL
df_drift = load_dir(DIR_DRIFT, "SPOS",      is_variant=True,  variant_label="DRIFT_ONLY")
df_noise = load_dir(DIR_NOISE, "SPOS",      is_variant=True,  variant_label="NOISE_ONLY")

df = pd.concat([df_svgd, df_spos, df_drift, df_noise], ignore_index=True)
print(f"[INFO] total rows merged: {len(df)}")

if df.empty:
    raise SystemExit("[ERROR] No data loaded. 请检查 ROOT 路径和四个子目录是否存在 CSV。")

# 设定方法顺序
order = ["SVGD", "SPOS_FULL", "SPOS_DRIFT_ONLY", "SPOS_NOISE_ONLY"]
df["method"] = pd.Categorical(df["method"], categories=order, ordered=True)

# 画图样式
sns.set_style("whitegrid")
sns.set_context("talk")

os.makedirs("figs", exist_ok=True)

# (1) Reward vs Epoch（mean ± 95% CI）
plt.figure(figsize=(12, 6.5))
palette = {
    "SVGD": "#1f77b4",             # 蓝
    "SPOS_FULL": "#000000",        # 黑
    "SPOS_DRIFT_ONLY": "#2ca02c",  # 绿
    "SPOS_NOISE_ONLY": "#d62728"   # 红
}
ax = sns.lineplot(
    data=df, x="epoch", y="avg_reward", hue="method",
    estimator="mean", errorbar=("ci", 95), linewidth=2,
    palette=palette
)
ax.set_xlabel("Epoch"); ax.set_ylabel("Average Reward")
ax.set_title("SVGD vs SPOS variants (mean ± 95% CI)")
ax.legend(title="Method", loc="lower right", frameon=True)
plt.tight_layout()
plt.savefig("figs/ablation_reward_ci.png", dpi=300)

# (2) Final success (≥0.95) ±95% CI
# 关键：各方法取各自最后一个 epoch
last_epoch_per_method = df.groupby("method")["epoch"].max().rename("last_ep")
last = df.merge(last_epoch_per_method, on="method")
last = last[last["epoch"] == last["last_ep"]].copy()

stats = last.groupby("method", observed=False)["success"].agg(["mean","count"]).reset_index()
stats["se"] = np.sqrt(stats["mean"] * (1 - stats["mean"]) / stats["count"].clip(lower=1))

plt.figure(figsize=(8.8, 5.2))
x = np.arange(len(stats))
plt.bar(x, stats["mean"], yerr=1.96 * stats["se"], capsize=6)
plt.xticks(x, stats["method"]); plt.ylim(0, 1.0)
plt.ylabel("Final Success Rate (≥0.95)")
plt.title("Final Success: SVGD vs SPOS variants")
plt.tight_layout()
plt.savefig("figs/ablation_final_success.png", dpi=300)

print("✓ saved figs/ablation_reward_ci.png and figs/ablation_final_success.png")
