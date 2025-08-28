#!/usr/bin/env python
# ------------------------------------------------------------
#   可视化  logs/exec_actions_epochXXX.npy   +   svgd_particles_epochXXX.npy
#
#   用法：
#     python viz_logs.py 75          # 画第 75 个 epoch 的分布
#     python viz_logs.py --all       # 所有 epoch 叠加在一张图
#     python viz_logs.py 10 20 30    # 同时画 10,20,30 这三个 epoch
#
#   生成：
#     logs/action_scatter_<ep or all>.png
# ------------------------------------------------------------
import argparse, glob, os, re, numpy as np
import matplotlib.pyplot as plt

# ---------- CLI ----------
parser = argparse.ArgumentParser()
parser.add_argument("epochs", nargs="*", help="要看的 epoch 编号（不填时需加 --all）")
parser.add_argument("--all", action="store_true",
                    help="把所有 epoch 叠加绘制")
args = parser.parse_args()

# 将字符串列表转 int
epochs_requested = [int(e) for e in args.epochs]

if not args.all and not epochs_requested:
    parser.error("请指定 epoch 编号，或使用 --all")

# ---------- 收集所有文件 ----------
exec_files = sorted(glob.glob("logs/exec_actions_epoch*.npy"))
part_files = sorted(glob.glob("logs/svgd_particles_epoch*.npy"))

if not exec_files:
    raise FileNotFoundError("在 logs/ 里找不到 exec_actions_epoch*.npy，先跑 train_withpolicySample.py")

def epoch_from_name(fname: str) -> int:
    """logs/exec_actions_epoch123.npy  →  123"""
    return int(re.search(r"epoch(\d+)", fname).group(1))

def load_arrays(file_list, wanted):
    arrs = [np.load(f) for f in file_list
            if (args.all or epoch_from_name(f) in wanted)]
    return np.concatenate(arrs) if arrs else None

exec_arr = load_arrays(exec_files, epochs_requested)
part_arr = load_arrays(part_files, epochs_requested)

title = ("All epochs" if args.all else
         ("Epoch " + ",".join(map(str, epochs_requested))))

# ---------- 绘图 ----------
plt.figure(figsize=(6,6))

if exec_arr is not None:
    plt.scatter(exec_arr[:,0], exec_arr[:,1],
                s=10, alpha=.45, label="executed")
if part_arr is not None:
    plt.scatter(part_arr[:,0], part_arr[:,1],
                s=8,  alpha=.45, marker="x", label="svgd particles")

plt.xlim(-10,10); plt.ylim(-10,10)
plt.gca().set_aspect("equal","box")
plt.grid(alpha=.3)
plt.xlabel("a1"); plt.ylabel("a2")
plt.title(f"Joint-action coverage — {title}")
plt.legend()

# ---------- 保存 ----------
os.makedirs("logs", exist_ok=True)
fname = ("logs/action_scatter_all.png" if args.all
         else f"logs/action_scatter_{'_'.join(map(str, epochs_requested))}.png")
plt.tight_layout()
plt.savefig(fname, dpi=150)
plt.show()
print("✓ saved", fname)

