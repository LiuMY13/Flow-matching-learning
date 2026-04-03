def flow_matching_loss(model, x0, x1, t):
    """
    Flow Matching 损失函数：最小化预测速度场与真实速度场的差异
    
    理论背景：
    - Flow Matching 学习一个速度场 v(x,t)，使得 ODE: dx/dt = v(x,t)
      能将 p₀ 的样本 x₀ 沿轨迹推到 p₁ 的样本 x₁
    - 对于线性插值轨迹: x(t) = (1-t)x₀ + t·x₁
    - 真实速度恒为: v_target = x₁ - x₀（与t无关）
    
    Args:
        model: 神经网络，输入 (x, t) → 输出预测速度 v_pred
        x0: 源分布样本，shape [batch_size, dim]
        x1: 目标分布样本，shape [batch_size, dim]
        t: 随机时间戳，shape [batch_size, 1]，值域 [0,1]
        
    Returns:
        float: 批次平均的 MSE 损失
    """
    # 步骤1: 计算轨迹上的插值点 x(t)
    # 线性插值公式: x(t) = (1-t)·x₀ + t·x₁
    # 广播机制: t shape [B,1] 自动扩展到 [B,dim] 与 x0/x1 运算
    xt = (1 - t) * x0 + t * x1

    # 步骤2: 计算真实速度向量（恒定，与t无关）
    # 因为轨迹是直线，速度 = 终点 - 起点
    v_target = x1 - x0

    # 步骤3: 模型预测当前 (x(t), t) 处的速度
    v_pred = model(xt, t)

    # 计算每个样本预测和真实速度之间的平方误差
    # 然后在整个批次上平均
    return ((v_pred - v_target) ** 2).mean()