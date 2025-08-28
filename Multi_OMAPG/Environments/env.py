# Environments/mtq_dynamic.py
import numpy as np

class MTQDynamicEnv:
    """
    连续二维场景；状态是当前坐标 s_t = [x_t, y_t]
    两个 agent 各输出一个位移 Δx, Δy ∈ [-max_step, max_step]
    环境更新到 s_{t+1} 并给出 r_{t+1} = MTQ(s_{t+1}) * reward_scale
    """
    def __init__(self, max_abs=10.0, max_step=1.0, horizon=50, reward_scale=0.1, seed=None):
        self.max_abs = float(max_abs)
        self.max_step = float(max_step)
        self.horizon = int(horizon)
        self.reward_scale = float(reward_scale)
        self.rng = np.random.RandomState(seed)
        self.t = 0
        self.s = None

        # MTQ 参数（与你论文一致）
        self.h1, self.h2 = 0.8, 1.0
        self.s1, self.s2 = 3.0, 1.0
        self.x1, self.y1 = -5.0, -5.0
        self.x2, self.y2 =  5.0,  5.0
        self.c = 10.0

    def _mtq_reward(self, x, y):
        f1 = self.h1 * ( - (x - self.x1)**2 / self.s1 - (y - self.y1)**2 / self.s1 )
        f2 = self.h2 * ( - (x - self.x2)**2 / self.s2 - (y - self.y2)**2 / self.s2 ) + self.c
        return max(f1, f2) * 0.1

    def reset(self):
        self.t = 0
        self.s = self.rng.uniform(-self.max_abs, self.max_abs, size=(2,)).astype(np.float32)
        return self.s.copy()

    def step(self, a_pair):
        # a_pair = [Δx, Δy] 已经在 [-max_step, max_step]
        ax = np.clip(float(a_pair[0]), -self.max_step, self.max_step)
        ay = np.clip(float(a_pair[1]), -self.max_step, self.max_step)
        self.s[0] = np.clip(self.s[0] + ax, -self.max_abs, self.max_abs)
        self.s[1] = np.clip(self.s[1] + ay, -self.max_abs, self.max_abs)

        r = self._mtq_reward(self.s[0], self.s[1]) * self.reward_scale
        self.t += 1
        done = (self.t >= self.horizon)
        info = {}
        return self.s.copy(), float(r), done, info
