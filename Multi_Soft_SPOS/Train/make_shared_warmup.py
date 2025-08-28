# make_shared_warmup.py
# 生成一份“共享 warm-up”数据（1000 条），均匀覆盖动作空间，避免象限偏置

import numpy as np, pickle, os
from Multi_Soft_SPOS.Environments.env import MaxOfTwoQuadraticsEnv

def generate_uniform_warmup(n=1000, path="data/shared_warmup.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env = MaxOfTwoQuadraticsEnv()
    buf = []
    for _ in range(n):
        s = env.reset()
        a1 = np.random.uniform(-10, 10)
        a2 = np.random.uniform(-10, 10)
        s2, r, d, _ = env.step([a1, a2])
        buf.append((s, [a1, a2], r, s2, d))
    with open(path, "wb") as f:
        pickle.dump(buf, f)
    print(f"✓ saved {len(buf)} transitions -> {path}")

if __name__ == "__main__":
    generate_uniform_warmup()
