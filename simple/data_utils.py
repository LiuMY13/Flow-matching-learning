import torch

def sample_source(batch_size):
    """
    从2D标准高斯分布(均值=0，标准差=1)采样
    """
    return torch.randn(batch_size, 2)

def sample_target(batch_size):
    """
    从2D棋盘数据集采样
    """
    # 在范围[-2, 2)内均匀采样x坐标
    x1 = torch.rand(batch_size) * 4 - 2

    # 采样y坐标的步骤：
    # 步骤1：从均匀分布[0, 1)抽取
    # 步骤2：随机减去0或2(通过torch.randint)
    # 结果：大致以-2或-1为中心的值
    x2_ = torch.rand(batch_size) - torch.randint(high=2, size=(batch_size, )) * 2

    # 根据x1 bin是偶数还是奇数添加垂直偏移
    # 这创建了棋盘的交替行偏移
    x2 = x2_ + (torch.floor(x1) % 2)

    # 将x1和x2堆叠成(batch_size, 2)向量，并缩放整个网格
    data = 1.0 * torch.cat([x1[:, None], x2[:, None]], dim=1) / 0.45

    return torch.tensor(data, dtype=torch.float32)