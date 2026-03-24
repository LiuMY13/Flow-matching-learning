import torch
from tqdm import tqdm
import matplotlib.pyplot as plt # 可选，用于绘图

from data_utils import sample_source, sample_target
from model import FlowModel
from loss import flow_matching_loss
from sampling import sample_multiple # 导入采样辅助函数

# --- 配置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_steps = 10000
batch_size = 512
log_interval = 100
sample_interval = 1000 # 每隔多少步采样一次看看效果
num_test_samples = 500 # 用于测试生成效果的样本数

# --- 初始化模型和优化器 ---
model = FlowModel().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

losses = []

print(f"Starting training on {device}...")
for step in tqdm(range(num_steps), desc="Training"):
    # 采样
    x0 = sample_source(batch_size).to(device)
    x1 = sample_target(batch_size).to(device)
    t = torch.rand(batch_size, 1).to(device)  # 随机插值时间 ∈ [0, 1]

    # 计算损失
    loss = flow_matching_loss(model, x0, x1, t)

    # 反向传播和优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    # 记录
    if step % log_interval == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

    # 可选：定期生成样本并可视化
    if step > 0 and step % sample_interval == 0:
        print(f"Generating samples at step {step}...")
        test_samples = sample_multiple(model, num_test_samples, device)
        
        # 可视化生成样本和目标样本
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 目标样本
        target_samps = sample_target(num_test_samples).cpu().numpy()
        ax1.scatter(target_samps[:, 0], target_samps[:, 1], alpha=0.6)
        ax1.set_title("Target Distribution Samples")
        ax1.set_xlim(-4, 4)
        ax1.set_ylim(-4, 4)
        ax1.grid(True)

        # 生成样本
        gen_samps = test_samples.cpu().numpy()
        ax2.scatter(gen_samps[:, 0], gen_samps[:, 1], alpha=0.6, c='red')
        ax2.set_title("Generated Samples (via Flow)")
        ax2.set_xlim(-4, 4)
        ax2.set_ylim(-4, 4)
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(f"samples_step_{step}.png") # 保存图片
        plt.show()

print("Training finished!")

# --- 最终采样并可视化 ---
# --- 最终采样并可视化 ---
print("Generating final samples...")
final_samples = sample_multiple(model, num_test_samples, device)

# 修正：正确接收 fig 和 (ax1, ax2)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5)) 

# 目标样本
target_final = sample_target(num_test_samples).cpu().numpy()
ax1.scatter(target_final[:, 0], target_final[:, 1], alpha=0.6)
ax1.set_title("Final Target Distribution Samples")
ax1.set_xlim(-4, 4)
ax1.set_ylim(-4, 4)
ax1.grid(True)

# 最终生成样本
gen_final = final_samples.cpu().numpy()
ax2.scatter(gen_final[:, 0], gen_final[:, 1], alpha=0.6, c='red') # 使用修正后的 ax2
ax2.set_title("Final Generated Samples (via Flow)")
ax2.set_xlim(-4, 4)
ax2.set_ylim(-4, 4)
ax2.grid(True)

plt.tight_layout()
plt.savefig("final_samples.png") # 保存最终图片
plt.show() # 显示最终图片