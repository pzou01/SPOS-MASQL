import torch
import torch.nn as nn

class MASQLPolicy(nn.Module):
    """
    MASQL 策略网络: 实现 a = f(xi, state)
    - 输入: 状态 s 和噪音 xi
    - 输出: 连续动作 a
    """

    def __init__(self, obs_dim, act_dim, noise_dim, hidden_dim=100):
        super().__init__()
        self.noise_dim = noise_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim + noise_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh()  # 输出在 [-1, 1]
        )

    def forward(self, obs, noise):
        """
        obs: [B, obs_dim] 状态
        noise: [B, noise_dim] 噪音向量
        return: [B, act_dim] 连续动作（范围在 [-10, 10]）
        """
        x = torch.cat([obs, noise], dim=-1)
        return self.net(x) * 10.0  # 放大到 [-10, 10]




# ✅ 示例用法：训练和推理两种
if __name__ == "__main__":

    # 初始化策略网络
    actor = MASQLPolicy(obs_dim=1, act_dim=1, noise_dim=2)

    # 例子 1：agent1，状态 0，噪音 1 维
    obs1 = torch.tensor([[0.0]])  # [1, 1]
    noise1 = torch.randn(1, actor.noise_dim)  # [1, 1] (1, 1)	输出张量的 shape，是一个 1 行 1 列的二维 tensor
    a1 = actor(obs1, noise1)  # [1, 1]
    print("\n示例 1：状态 = 0.0")
    print("噪音:", noise1.squeeze().tolist())  # 输出 [x1, x2]
    print("动作:", a1.item())

    # 例子 2：agent2，状态 1，噪音 1 维
    obs2 = torch.tensor([[1.0]])  # [1, 1]
    noise2 = torch.randn(1, actor.noise_dim)  # [1, 1]
    a2 = actor(obs2, noise2)  # [1, 1]
    print("\n示例 2：状态 = 1.0")
    print("噪音:", noise2.squeeze().tolist())  # 输出 [x1, x2]

    print("动作:", a2.item())

    # 例子 3：状态为 0，采样 10 个 noise（粒子）
    n_particles = 10
    obs3 = torch.tensor([[0.0]]).repeat(n_particles, 1)  # [10, 1]
    noise3 = torch.randn(n_particles, actor.noise_dim)  # [10, 1]
    a3 = actor(obs3, noise3)  # [10, 1]
    print("\n示例 3：状态 = 0.0，采样 10 个粒子")
    for i in range(n_particles):
        print(f"粒子 {i + 1}: noise = {noise3[i].tolist()}, action = {a3[i].item():+.4f}")
