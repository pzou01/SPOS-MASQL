# make_quadrant_warmups.py
# 生成 5 份 warm-up 缓冲（list of tuples: (s, a, r, s2, done)）
#   Q1(+,+), Q2(+,-), Q3(-,+), Q4(-,-), CENTER(覆盖较均匀)
import os, pickle, numpy as np
from tqdm import trange
from Multi_Soft_SVGD.Environments.env import MaxOfTwoQuadraticsEnv

#OUT_DIR = "Multi_Soft_SVGD/Train/data"
OUT_DIR = "data"
N_TRANS = 1000              # 与原设一致
SIGMA    = 2.5              # 采样扩散（越小越集中）
CENTER_R = 6             # 中心均匀半径（0~10 内）

def sample_actions(region, n):
    """region: 'Q1','Q2','Q3','Q4','CENTER'"""
    if region == "CENTER":
        # 在圆盘内均匀采样（近似均匀覆盖中心）
        u = np.random.rand(n)
        r = CENTER_R * np.sqrt(u)
        theta = 2*np.pi*np.random.rand(n)
        a1 = r*np.cos(theta); a2 = r*np.sin(theta)
        return np.stack([a1, a2], axis=1)
    # 其余象限：以 (+/- μ, +/- μ) 为均值的高斯
    MU = 6.0
    if   region == "Q1": mu = np.array([+MU, +MU])
    elif region == "Q2": mu = np.array([+MU, -MU])
    elif region == "Q3": mu = np.array([-MU, +MU])
    elif region == "Q4": mu = np.array([-MU, -MU])
    else: raise ValueError(region)
    A = np.random.normal(loc=mu, scale=SIGMA, size=(n,2))
    # 截断到 [-10,10]
    return np.clip(A, -10.0, 10.0)

def make_buffer(region, n=N_TRANS):
    env = MaxOfTwoQuadraticsEnv()
    buf = []
    # 状态基本固定，直接从 env.reset() 取（或设为 [0,1]）
    s = env.reset()
    A = sample_actions(region, n)
    for k in range(n):
        a = A[k].astype(np.float32).tolist()
        s2, r, d, _ = env.step(a)
        buf.append((s, a, float(r), s2, bool(d)))
        s = env.reset() if d else s2
    return buf

def save(path, buf):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(buf, f)

def main():
    regions = ["Q1","Q2","Q3","Q4","CENTER"]
    for reg in regions:
        path = os.path.join(OUT_DIR, f"warmup_{reg}.pkl")
        print(f"→ building {reg} warm-up to {path}")
        buf = make_buffer(reg, N_TRANS)
        save(path, buf)
    print("✓ done.")

if __name__ == "__main__":
    np.random.seed(0)
    main()
