import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftQNetwork(nn.Module):
    """
    SoftQNetwork:
    用于多智能体 Soft Q-Learning 的 centralized Q(s, a_1, a_2) 估计器。
    接收完整状态和所有 agent 的联合动作作为输入，输出对应 Q 值。
    """
    """
    输入维度： [B, obs_dim] 和 [B, act_dim]

        输出： [B, 1]，每个样本一个 Q 值

        ✅ 所以它同时支持：

        单步更新（B=1）

        批量更新（B=batch_size）
  
    """

    def __init__(self, obs_dim, act_dim, hidden_dim=100):
        """
        参数：
        - obs_dim: 状态空间维度（例如你的 env 中是 2）
        - act_dim: 所有 agent 的动作拼接后的维度（例如两个 agent 每个 1 维，则是 2）
        - hidden_dim: 隐藏层宽度，默认100，与 MASQL 论文一致
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # 输出单个 Q(s, a₁, a₂) 值
        )
        #  初始化输出层为小权重  将输出层的权重 W  bias初始化为 从 -0.001 0.001 均匀采样 一次性操作 第一次 后面训练完全接管了参数的演化。
        #nn.init.uniform_(self.out.weight, -1e-3, 1e-3)
        #nn.init.uniform_(self.out.bias, -1e-3, 1e-3)

    def forward(self, obs, action):
        """
        输入：
        - obs: 张量，形状 [B, obs_dim]，表示批量状态
        - action: 张量，形状 [B, act_dim]，表示对应批量的联合动作

        输出：
        - Q 值：张量，形状 [B, 1]
        """
        x = torch.cat([obs, action], dim=-1)  # 拼接 s 和 (a1,a2)
        return self.net(x)  # 输出 Q(s, a1, a2)


if __name__ == "__main__":
    obs_dim, act_dim = 2, 2  # 状态和动作都是两个数
    q_net = SoftQNetwork(obs_dim, act_dim)

    obs = torch.tensor([[0.0, 1.0]], dtype=torch.float32)     # shape: [1, 2]
    action = torch.tensor([[5.0, 5.0]], dtype=torch.float32)  # shape: [1, 2]

    q_val = q_net(obs, action)  # output: [1, 1]
    print("Q value:", q_val.item())

