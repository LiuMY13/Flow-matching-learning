import torch
import torch.nn as nn

class FlowModel(nn.Module):
    """
    学习时间相关速度场f(x, t)的神经网络
    """
    def __init__(self, input_dim=2, time_embed_dim=64):
        super().__init__()

        # 小型MLP将时间标量t嵌入到更高维空间
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.SiLU(),  # 激活函数：Sigmoid线性单元
            nn.Linear(time_embed_dim, time_embed_dim)
        )

        # 主网络预测速度，给定(x, 嵌入的t)
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, 128),  # 输入：连接的x和t嵌入
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, input_dim)  # 输出：预测速度(与x相同维度)
        )

    def forward(self, x, t):
        # 将时间t(形状：[batch_size, 1])嵌入到更高维向量
        t_embed = self.time_embed(t)

        # 沿最后一个维度连接位置x和时间嵌入
        xt = torch.cat([x, t_embed], dim=-1)

        # 通过网络预测在(x, t)处的速度
        return self.net(xt)