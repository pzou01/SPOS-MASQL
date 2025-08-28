# plot_shared_warmup.py
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

#with open("data/shared_warmup.pkl", "rb") as f:
#with open("data/warmup_CENTER.pkl", "rb") as f:
with open("data/shared_warmup.pkl", "rb") as f:
    buf = pickle.load(f)

# 既支持五元组 (s, a, r, s2, d)，也支持仅存动作的情况
if len(buf) > 0 and isinstance(buf[0], (list, tuple)) and len(buf[0]) >= 2:
    # 五元组 -> 取第 2 个元素 a=[a1,a2]
    actions = np.array([np.array(x[1], dtype=float) for x in buf])
else:
    # 已经是动作列表/数组
    actions = np.array(buf, dtype=float)

print("actions shape:", actions.shape)
print("a1 range:", actions[:,0].min(), actions[:,0].max())
print("a2 range:", actions[:,1].min(), actions[:,1].max())

plt.figure(figsize=(5.2,5.2))
plt.scatter(actions[:,0], actions[:,1], s=8, alpha=0.7)
plt.title("Shared warm-up joint-action samples")
plt.xlabel("a1"); plt.ylabel("a2")
plt.xlim(-10, 10); plt.ylim(-10, 10)
plt.grid(True, alpha=0.3)

os.makedirs("logs", exist_ok=True)
plt.savefig("logs/shared_warmup_scatter.png", dpi=300)
plt.show()
print("✓ saved figure -> logs/shared_warmup_scatter.png")
