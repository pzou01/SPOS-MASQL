import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ========== 定义环境函数 ==========
def landscape(a1, a2):
    # 窄而高的全局最优
    peak1 = np.exp(-((a1+2)**2 + a2**2) / 2) * 1.2
    # 宽而低的次优解
    peak2 = np.exp(-((a1-3)**2 + (a2)**2) / 8) * 0.6
    return peak1 + peak2

# ========== 网格 ==========
a1 = np.linspace(-8, 8, 200)
a2 = np.linspace(-8, 8, 200)
A1, A2 = np.meshgrid(a1, a2)
Z = landscape(A1, A2)

# ========== 图1: 3D Surface ==========
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(A1, A2, Z, cmap="plasma", edgecolor="none", alpha=0.9)

# 标记点
ax.scatter(-2, 0, landscape(-2,0), color="k", s=80, marker="x")
ax.text(-2.5, 0, 0.9, "Narrow global optimum", fontsize=13, color="black", weight="bold", zdir="x")

ax.scatter(3, 0, landscape(3,0), color="k", s=80, marker="x")
ax.text(2, 0.5, 0.3, "Wide suboptimal ridge", fontsize=13, color="black", weight="bold", zdir="x")

# 标签字体加大
ax.set_xlabel("a1", fontsize=14, labelpad=10)
ax.set_ylabel("a2", fontsize=14, labelpad=10)
ax.set_zlabel("Reward", fontsize=14, labelpad=10)

ax.tick_params(axis="both", labelsize=12)

plt.title("3D surface: global vs suboptimal ridge", fontsize=15, weight="bold")
plt.tight_layout()
plt.savefig("landscape_3D.png", dpi=300, bbox_inches="tight")
plt.close()


# ========== 图2: Top-down Contour ==========
fig, ax = plt.subplots(figsize=(7,6))

# 设置白色背景
ax.set_facecolor("white")

# 填充等高线（换成亮色 colormap）
contourf = ax.contourf(A1, A2, Z, cmap="plasma", levels=40)

# 额外叠加清晰的等高线边界
contour_lines = ax.contour(A1, A2, Z, levels=15, colors="black", linewidths=0.8)
ax.clabel(contour_lines, inline=True, fontsize=8, fmt="%.2f")  # 在等高线上加数值标签（可选）

# 标记点
ax.scatter(-2, 0, color="k", s=60, marker="x")
ax.text(-4, -3.5, "narrow & high", fontsize=14, color="white", weight="bold")

ax.scatter(3, 0, color="k", s=60, marker="x")
ax.text(3.5, 0.8, "wide & low", fontsize=14, color="white", weight="bold")

# 坐标轴 & 标签
ax.set_xlabel("a1", fontsize=14)
ax.set_ylabel("a2", fontsize=14)
ax.tick_params(axis="both", labelsize=12)

plt.title("Top-down contour of the landscape", fontsize=16, weight="bold")
plt.colorbar(contourf, ax=ax, shrink=0.8, label="Reward")
plt.tight_layout()

# 保存为PNG
plt.savefig("landscape_contour_white.png", dpi=300, facecolor="white")
plt.show()
