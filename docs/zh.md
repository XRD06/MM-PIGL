<img src="../assets/header.svg" width="100%" alt="MM-PIGL 光学与 SAR 旋转目标检测">

# 弱对齐光学与 SAR 影像中的旋转目标检测

[English](../README.md) · [下载权重](https://github.com/cool6boy/MM-PIGL/releases/tag/v1.0.0) · [模型结构](../configs/mm-pigl.yaml) · [训练说明](training.md)

光学图像和 SAR 图像里的同一座桥，位置可能相差几个像素。MM-PIGL 以光学特征为查询，在邻近的 SAR 特征中保留多个候选位置，用它们的分布引导融合。检测头在光学坐标系下预测旋转框。

![双流骨干、跨模态交互与多尺度融合](../assets/architecture.png)

## 直接复测

在独立的 Python 3.11–3.13 环境中执行以下命令。完整 GPU 测试建议先按[安装说明](training.md#cuda-setup)配置 CUDA 扫描算子。

```bash
git clone https://github.com/cool6boy/MM-PIGL.git
cd MM-PIGL
python -m pip install -r requirements.txt
python download_weights.py
```

脚本会下载并校验唯一发布的权重 `weights/mm-pigl.safetensors`。它来自第 271 轮之后的 29 轮精修，按验证集选择最佳 EMA，仅含模型参数及缓冲区。

从 [M4-SAR 项目](https://github.com/wchao0601/M4-SAR) 获取数据。将 `--data` 指向同时包含 `optical` 和 `sar` 的根目录。复测只需要对应划分的文件。

```text
M4-SAR/
├── optical/images/test/0001.jpg
├── optical/labels/test/0001.txt
└── sar/images/test/0001.jpg
```

图像尺寸为 512 × 512。两种模态按同名文件配对。光学标注每行写 `类别 x1 y1 x2 y2 x3 y3 x4 y4`，四个顶点沿边界排列，坐标已归一化。类别编号 0 到 5 依次为桥梁、港口、油罐、运动场、机场和风力发电机。无目标图像保留空标注文件。

```bash
# 先在 CPU 上检查一对图像
python evaluate.py --data /path/to/M4-SAR --device cpu --limit 1

# 复测整个 Test 划分
python evaluate.py --data /path/to/M4-SAR --device cuda:0 --split test --batch 1
```

程序同步过滤标注异常的图像对，按原验证流程将输入补边到 544 × 544。使用 FP32 推理，置信度阈值为 0.001，旋转 NMS 阈值为 0.7，每张图最多保留 300 个框。评估采用 ProbIoU 匹配，指标只在本地终端输出。

## 读懂模型

![PMHA 相位引导的多假设聚合](../assets/pmha.png)

[PMHA](../pigl/pmha.py) 在 P3、P4、P5 三个尺度工作。相位来自中间特征的局部 Radon 投影和一维傅里叶变换，无需读取原始雷达复数相位。[匹配模块](../pigl/matching.py) 估计候选偏移分布，生成八通道相位统计量。经过门控后，它们与内容特征和空间提示共同生成融合残差。两个模态的主体特征保留原位置。

![主阶段的两种回归监督机制](../assets/supervision.png)

- [TFLM](../pigl/loss.py) 根据当前批次和前五个批次的质量统计量调节回归损失。
- [GARR](../pigl/geometry.py) 用高斯分布描述旋转框，在目标框归一化的坐标系中约束中心与形状误差。
- [训练配置](../configs/training.yaml) 保留两阶段设置。主阶段按 300 轮学习率计划运行到第 271 轮。随后从该轮 EMA 初始化，重启优化器并精修 29 轮。精修保留 PMHA，关闭 TFLM、GARR 和 Mosaic，框回归使用 ProbIoU。

从头训练的命令见[复现指南](training.md)。已检查 CPU 推理、样本配对和两阶段的小规模前向与反向传播，整理版尚未完整重跑多卡训练。
