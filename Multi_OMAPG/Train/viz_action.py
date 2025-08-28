# viz_actions.py  ——  可视化每个 epoch 的动作分布
# -------------------------------------------------
# 用法
#   python viz_actions.py 50        # 画第 50 个 epoch
#   python viz_actions.py --all     # 把所有 epoch 叠在一张图
# -------------------------------------------------
import argparse, glob, os, re, numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
g = parser.add_mutually_exclusive_group(required=True)
g.add_argument("epoch", nargs="?", type=int,
               help="要可视化的 epoch 编号（从 1 开始）")
g.add_argument("--all", action="store_true",
               help="把所有 epoch 的动作叠加绘制")
args = parser.parse_args()

# ---------- 收集文件 ----------
exec_files = sorted(glob.glob("logs/exec_actions_epoch*.npy"))
svgd_files = sorted(glob.glob("logs/svgd_particles_epoch*.npy"))

if not exec_files:
    raise FileNotFoundError("在 logs/ 里找不到 exec_actions_epoch*.npy，先跑 train_withpolicySample.py")

def epoch_from_name(fname):
    return int(re.search(r"epoch(\\d+)", fname).group(1))

def load_pairs(select_fn):
    exec_arr, svgd_arr = [], []
    for ef in exec_files:
        ep = epoch_from_name(ef)
        if select_fn(ep):
            exec_arr.append(np.load(ef))
    for sf in svgd_files:
        ep = epoch_from_name(sf)
        if select_fn(ep):
            svgd_arr.append(np.load(sf))
    return (np.concatenate(exec_arr) if exec_arr else None,
            np.concatenate(svgd_arr) if svgd_arr else None)

if args.all:
    title = "All epochs"
    exec_pts, svgd_pts = load_pairs(lambda ep: True)
else:
    title = f"Epoch {args.epoch}"
    exec_pts, svgd_pts = load_pairs(lambda ep: ep == args.epoch)
    if exec_pts is None:
        raise ValueError(f"指定的 epoch {args.epoch} 不存在对应的 .npy 文件")

# ---------- 画图 ----------
plt.figure(figsize=(6,6))
if exec_pts is not None:
    plt.scatter(exec_pts[:,0], exec_pts[:,1], s=10, alpha=.5,
                label="executed")
if svgd_pts is not None:
    plt.scatter(svgd_pts[:,0], svgd_pts[:,1], s=8, alpha=.5,
                marker="x", label="svgd particles")
plt.xlim(-10,10); plt.ylim(-10,10)
plt.gca().set_aspect("equal","box")
plt.grid(alpha=.3)
plt.title(f"Joint-action coverage — {title}")
plt.xlabel("a1"); plt.ylabel("a2")
plt.legend()

os.makedirs("logs", exist_ok=True)
fname = f"logs/action_scatter_{'all' if args.all else args.epoch}.png"
plt.savefig(fname, dpi=150)
plt.show()
print(f"✓ saved to {fname}")
