def flow_matching_loss(model, x0, x1, t):
    """
    Flow Matching 损失函数
    """
    # 计算每个t时刻轨迹上的插值点
    xt = (1 - t) * x0 + t * x1

    # 计算真实速度向量(在轨迹上恒定)
    v_target = x1 - x0

    # 使用模型预测点(x(t), t)处的速度
    v_pred = model(xt, t)

    # 计算每个样本预测和真实速度之间的平方误差
    # 然后在整个批次上平均
    return ((v_pred - v_target) ** 2).mean()