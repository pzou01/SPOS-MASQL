import random
import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity  # 最大存储数量（比如 1e6）
        self.buffer = []  # 存储数据的列表
        self.position = 0  # 当前写入的位置（循环覆盖）

    def add(self, obs, action, reward, next_obs, done):
        data = (obs, action, reward, next_obs, done)
        if len(self.buffer) < self.capacity: # 如果还没存满：直接 append()
            self.buffer.append(data)
        else:
            self.buffer[self.position] = data # 存满了：用 self.position 的位置覆盖旧数据
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size): # 随机采样一个 batch（无放回），返回的是一个 list of tuples：
        # 从一个 list 中随机选择 batch_size 个元素，返回一个新列表（copy），不会改变原列表。
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = map(np.array, zip(*batch))

        # 转为 PyTorch 张量
        obs = torch.FloatTensor(obs)  # [B, obs_dim]
        actions = torch.FloatTensor(actions)  # [B, act_dim]
        rewards = torch.FloatTensor(rewards).unsqueeze(1)  # [B, 1]
        next_obs = torch.FloatTensor(next_obs)  # [B, obs_dim]
        dones = torch.FloatTensor(dones).unsqueeze(1)  # [B, 1]

        return obs, actions, rewards, next_obs, dones

    def __len__(self):
        return len(self.buffer)
