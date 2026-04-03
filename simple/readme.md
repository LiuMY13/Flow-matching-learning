# 📘 Flow Matching 2D 项目实现全记录

> **文档说明**：
本文档完整记录了基于 Flow Matching 理论实现从 2D 标准高斯分布到复杂棋盘分布生成的全过程。
包含完整代码、数学原理、训练可视化实录及复现指南，可直接作为项目文档或实验报告。

---

## 📁 1. 项目结构
```text
simple/
├── data_utils.py    # 数据采样：源分布(N(0,I)) → 目标分布(棋盘)
├── model.py         # 速度场网络：7层 MLP + 时间编码
├── loss.py          # Flow Matching 损失函数
├── sampling.py      # ODE 求解器 (scipy) + 批量采样
├── train.py         # 主训练循环 + 可视化保存
├── outputs/         # 自动生成的可视化图片目录
│   ├── samples_step_1000.png
│   ├── samples_step_2000.png
│   ├── samples_step_3000.png
│   ├── ...
│   ├── final_samples.png
└── README.md        # 本文档
---
```

## 训练10000step，每1000采样效果
## 📸 训练过程可视化 (10,000 Steps, 每1,000步采样)
![Step 1000 采样效果](samples_step_1000.png)
![Step 2000 采样效果](samples_step_2000.png)
![Step 3000 采样效果](samples_step_3000.png)
![Step 4000 采样效果](samples_step_4000.png)
![Step 5000 采样效果](samples_step_5000.png)
![Step 6000 采样效果](samples_step_6000.png)
![Step 7000 采样效果](samples_step_7000.png)
![Step 8000 采样效果](samples_step_8000.png)
![Step 9000 采样效果](samples_step_9000.png)
![Step 10000 采样效果](final_samples.png)
