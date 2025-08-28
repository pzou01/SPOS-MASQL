# warmup_scatter.py  ——  可视化 warm-up 期间的联合动作分布
import numpy as np
import matplotlib.pyplot as plt

# 1. 载入 warm-up 记录
# 没有约束的 情况
acts = np.load("logs/warmup_actions.npy")      # 如果脚本不在同一目录，给绝对/相对路径

# policy sample
#acts = np.load("logs/warmup_actions_lower_right.npy")
#acts = np.load("logs/warmup_actions_right_upper.npy")

# Uniform
#acts = np.load("logs/warmup_actions_lower_left_uniform.npy")
#acts = np.load("logs/warmup_actions_lower_right_uniform.npy")
#acts = np.load("logs/warmup_actions_upper_right_uniform.npy")
#acts = np.load("logs/warmup_actions_upper_left_uniform.npy")
acts = np.load("logs/warmup_actions.npy")
#acts = np.load("logs/warmup_actions_upper_right_uniform.npy")
# 2. 画散点
plt.figure(figsize=(5, 5))
plt.scatter(acts[:, 0], acts[:, 1], s=12, alpha=0.6)
plt.xlim(-10, 10);  plt.ylim(-10, 10)
plt.gca().set_aspect("equal", "box")
plt.grid(alpha=.3)
plt.xlabel("a1"); plt.ylabel("a2")
plt.title("Warm-up joint-action samples (s = [0,1])")

# 3. 保存并展示
plt.tight_layout()
plt.savefig("warmup_scatter.png", dpi=150)
plt.show()
print("✓ saved as warmup_scatter.png")
