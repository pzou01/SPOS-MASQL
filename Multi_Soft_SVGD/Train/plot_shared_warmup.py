# plot_shared_warmup.py
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

with open("data/warmup_Q4.pkl", "rb") as f:
    buf = pickle.load(f)

if len(buf) > 0 and isinstance(buf[0], (list, tuple)) and len(buf[0]) >= 2:
    actions = np.array([np.array(x[1], dtype=float) for x in buf])
else:
    actions = np.array(buf, dtype=float)

print("actions shape:", actions.shape)

# ---- 样式调整 ----
plt.figure(figsize=(5.8, 5.8))   # 稍微放大
plt.scatter(actions[:,0], actions[:,1], s=10, alpha=0.7)

plt.title("Warm-up joint-action samples", fontsize=20, fontweight="bold")
plt.xlabel("a1", fontsize=15)
plt.ylabel("a2", fontsize=15)

# 只保留 -10, 0, 10 三个刻度
plt.xticks([-10, 0, 10], fontsize=18)
plt.yticks([-10, 0, 10], fontsize=18)

plt.xlim(-10, 10)
plt.ylim(-10, 10)
plt.grid(True, alpha=0.3)

os.makedirs("logs", exist_ok=True)
plt.tight_layout()
plt.savefig("logs/warmup_Q4.png", dpi=300)
plt.show()
print("✓ saved figure -> logs/warmup_Q4.png")
