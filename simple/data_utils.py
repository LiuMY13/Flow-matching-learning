import torch

def sample_source(batch_size):
    """
    从2D标准高斯分布(均值=0，标准差=1)采样
    这是 Flow Matching 的初始分布 p₀ = N(0, I)
    
    Args:
        batch_size: 采样数量
        
    Returns:
        torch.Tensor: shape [batch_size, 2]
    """
    # torch.randn 生成标准正态分布 N(0,1) 的随机数
    # 返回形状: [batch_size, 2]，每行是一个2维样本点
    return torch.randn(batch_size, 2)

def sample_target(batch_size):
    """
    从2D棋盘数据集采样（目标分布 p₁）
    
    棋盘图案生成逻辑：
    - x1 ∈ [-2, 2) 均匀分布
    - x2 根据 x1 的整数部分奇偶性产生交替偏移，形成棋盘格
    
    Args:
        batch_size: 采样数量
        
    Returns:
        torch.Tensor: shape [batch_size, 2]，缩放后的棋盘分布样本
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