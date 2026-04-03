import torch
from scipy.integrate import solve_ivp

# --- 导入必要的函数 ---
from data_utils import sample_source

def sample_flow(model, x0, t_span=(0, 1)):
    """
    单样本采样：通过求解 ODE 将噪声 x₀ 演化到目标分布
    
    ODE 公式: dx/dt = v_θ(x, t),  x(0)=x₀ ~ p₀
    求解后得到 x(1) ~ p₁ (目标分布)
    
    Args:
        model: 训练好的 FlowModel，预测速度场
        x0: 初始噪声，shape [dim] 或 [1, dim]
        t_span: 积分区间，默认 (0,1)
        
    Returns:
        torch.Tensor: 生成的样本，shape [dim]，设备与模型一致
    """
    # 获取模型所在的设备
    # next(model.parameters()).device 会返回模型第一个参数所在的设备
    model_device = next(model.parameters()).device

    def ode_func(t_val, x_numpy):
        """
        scipy 调用的 ODE 函数: 给定 (t, x) → 返回 dx/dt
        
        Args:
            t_val: 标量时间 (float)
            x_numpy: 当前状态，numpy 1D 数组，shape (dim,)
            
        Returns:
            numpy 1D 数组: 速度向量，shape (dim,)
        """
        x_tensor = torch.tensor(x_numpy, dtype=torch.float32).unsqueeze(0).to(model_device) # 变成 (1, 2)
        t_tensor = torch.tensor([[t_val]], dtype=torch.float32).to(model_device) # 变成 (1, 1)

        # 预测速度而不跟踪梯度
        with torch.no_grad():
            v = model(x_tensor, t_tensor)

        # 返回速度作为NumPy数组(形状：[2]) - scipy 要求输出也是一维
        return v.squeeze(0).cpu().numpy() # 确保返回 (2,) 形状的 numpy 数组

    # 确保 x0 也是一个 numpy 一维数组
    initial_state_np = x0.cpu().numpy().flatten() # flatten() 确保是 1D
    
    # ── 调用 scipy 求解器 ──
    # method='RK45': 自适应步长 Runge-Kutta 法，精度/效率平衡
    # t_eval=[t_span[1]]: 只返回终点 t=1 的结果，节省内存
    # rtol/atol: 相对/绝对误差容限，控制求解精度
    sol = solve_ivp(
        ode_func,
        t_span, 
        initial_state_np, 
        t_eval=[t_span[1]], 
        rtol=1e-5, 
        atol=1e-7
    ) # 可选：增加精度

    if not sol.success:
        print(f"ODE solver failed: {sol.message}")
        # 返回初始点或 NaN 作为错误指示
        return torch.tensor(initial_state_np, dtype=torch.float32).to(model_device) 
        # 或者 raise RuntimeError(f"ODE solver failed: {sol.message}")

    # 返回t=1时的最终状态(即预测的x1) - sol.y 是一个列表，每个元素对应 t_eval 中的一个时间点
    # sol.y[:, -1] 取最后一个时间点的状态，组
    final_state_np = sol.y[:, -1]
    return torch.tensor(final_state_np, dtype=torch.float32).to(model_device)

# --- 可选：辅助函数 ---
def sample_multiple(model, num_samples, device, dim=2):
    """
    批量生成样本：循环调用 sample_flow
    
    Args:
        model: 训练好的 FlowModel
        num_samples: 生成样本数量
        device: 计算设备 ('cuda' 或 'cpu')
        dim: 数据维度（2D任务设为2）
        
    Returns:
        torch.Tensor: shape [num_samples, dim]，所有生成样本
    """
    model.eval()  # ✅ 评估模式，正确操作
    samples = []
    
    with torch.no_grad():  # 关闭梯度，节省显存并加速
        for _ in range(num_samples):
            # Flow Matching 初始分布为标准正态分布 N(0, I)
            x0 = torch.randn(dim, device=device)
            x1 = sample_flow(model, x0)
            samples.append(x1.cpu())  # 及时移至 CPU 防显存溢出
            
    # 🚨 核心修复：必须返回 Tensor，否则就是 None
    return torch.stack(samples)  # 形状: [num_samples, dim]