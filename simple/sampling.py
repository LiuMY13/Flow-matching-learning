import torch
from scipy.integrate import solve_ivp

# --- 导入必要的函数 ---
from data_utils import sample_source

def sample_flow(model, x0, t_span=(0, 1)):
    """
    通过学习的流演化x0以产生来自p1的样本。
    """
    # 获取模型所在的设备
    # next(model.parameters()).device 会返回模型第一个参数所在的设备
    model_device = next(model.parameters()).device

    def ode_func(t_val, x_numpy):
        # 确保 x_numpy 是一维数组 (scipy 要求)
        # 将输入x和时间t转换为适当的torch张量
        # 注意：x_numpy 是 scipy 传入的一维 numpy 数组，形状如 (2,)
        # 使用上面获取的 model_device
        x_tensor = torch.tensor(x_numpy, dtype=torch.float32).unsqueeze(0).to(model_device) # 变成 (1, 2)
        t_tensor = torch.tensor([[t_val]], dtype=torch.float32).to(model_device) # 变成 (1, 1)

        # 预测速度而不跟踪梯度
        with torch.no_grad():
            v = model(x_tensor, t_tensor)

        # 返回速度作为NumPy数组(形状：[2]) - scipy 要求输出也是一维
        return v.squeeze(0).cpu().numpy() # 确保返回 (2,) 形状的 numpy 数组

    # 确保 x0 也是一个 numpy 一维数组
    initial_state_np = x0.cpu().numpy().flatten() # flatten() 确保是 1D
    
    # 使用学习的速度场从t=0到t=1求解ODE
    # 注意：t_eval=[t_span[1]] 指定只返回终点 t=1 的值
    sol = solve_ivp(ode_func, t_span, initial_state_np, t_eval=[t_span[1]], rtol=1e-5, atol=1e-7) # 可选：增加精度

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
def sample_multiple(model, num_samples, device):
    """
    生成多个样本
    """
    samples = []
    model.eval() # 设置