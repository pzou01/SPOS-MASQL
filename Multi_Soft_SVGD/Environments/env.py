import numpy as np # NumPy：主要用来做数值计算、数组存储。
import gym # 这是 OpenAI Gym 库，提供了 Env 基类和各种工具。
from gym import spaces # Gym 里定义动作／观测空间的模块，方便描述连续（Box）或离散（Discrete）空间。

class MaxOfTwoQuadraticsEnv(gym.Env): # 继承 gym.Env：表示我们这是一个符合 Gym 规范的环境。
    # Gym 要求自定义环境至少实现 __init__, reset, step 这三个方法。
    """
    Multi-agent environment: Max of Two Quadratics game.
    Two agents, continuous actions a1, a2. Single state.
    Observation for agent1 is always 0, for agent2 always 1.
    Reward = max(f1, f2) with:
        f1 = h1 * (-(a1 - x1)**2 - (a2 - y1)**2)
        f2 = h2 * (-(a1 - x2)**2 - (a2 - y2)**2) + c
    """
    metadata = {"render.modes": []} # metadata：告诉 Gym 这个环境支持哪些渲染模式，这里留空（本例不做可视化）。

    def __init__(self): # 环境构造器，一次性把所有参数／空间都初始化好：
        super().__init__()
        # parameters
        self.h1, self.h2 = 0.8, 1.0
        self.x1, self.y1 = -5.0, -5.0
        self.x2, self.y2 = 5.0, 5.0
        self.s1, self.s2 = 3.0, 1.0
        self.c = 10.0
        # trivial single state
        # define agents' observations as 0 or 1
        # action spaces for two agents
        self.action_space = spaces.Box(low=-10.0, high=10.0, shape=(2,), dtype=np.float32)
        # observation space: each agent sees a scalar, but central critic can see both
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(2,), dtype=np.float32)
        #  状态 设计成 一个 长度 2 的向量 [0,1] critic 看这个， 各智能体 在实际观测的时候 step 和 reset 截取[0] [1]

    def reset(self): # 用途：每当环境开始新一集（episode）时，调用 reset()，返回初始观测。
        # state is constant [0,1]
        self.state = np.array([0.0, 1.0], dtype=np.float32)
        #self.state = np.array([0.0, 1.0], dtype=np.float32) + np.random.uniform(-0.01, 0.01, size=(2,))
        # return per-agent observation
        return self._get_obs()

    def _get_obs(self): #  这里暂时把“真实状态”直接当作观测返回。
        # 如果要让每个 agent 只见一维，就在算法里自己拆：obs1 = full_obs[0]，obs2 = full_obs[1]。
        # agent1 sees 0, agent2 sees 1
        # return full state for simplicity
        return self.state.copy()

    def step(self, action): # 用途：执行一步环境交互。传进来动作 action，给出下一个观测、奖励、是否结束、额外信息。
        # action: array-like [a1, a2]
        a1, a2 = float(action[0]), float(action[1]) # 拆分动作向量，第一个给 agent1，第二个给 agent2。
        # compute two quadratics
        f1 = self.h1 * (- ((a1 - self.x1) / self.s1) ** 2 - ((a2 - self.y1) / self.s1) ** 2)
        f2 = self.h2 * (- ((a1 - self.x2) / self.s2) ** 2 - ((a2 - self.y2) / self.s2) ** 2) + self.c

        reward = float(max(f1, f2)) * 0.1
        #reward = float(max(f1, f2))
        # environment is single-step / episodic
        done = True # 因为这是单步就结束的 episodic 环境，执行一次动作就 done=True，下一步算法会自动 reset()。
        info = {} #  Gym 规范要求返回 info dict，通常留空或塞 diagnostic 信息
        obs = self._get_obs() # 最后统一返回 (next_obs, reward, done, info)。
        assert self.action_space.contains(np.array([a1, a2],dtype=np.float32)), f"Action out of bounds: {[a1, a2]}"

        return obs, reward, done, info

    def render(self, mode='human'): # Gym 规范还允许定义 render() 来可视化、close() 来清理，但这个例子里不需要，就写成 pass。
        pass

    def close(self):
        pass
