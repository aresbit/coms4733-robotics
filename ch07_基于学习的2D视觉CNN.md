# 第七章: 基于学习的2D视觉CNN (Learning-based 2D Vision: CNN)
> 原课程: COMS 4733 Computational Aspects of Robotics, Columbia University, Spring 2023
> 主讲: Shuran Song
> 本章基于 Lecture 5: Learning-based 2D Vision (CNN)

## 一、本章概要 (Overview)

### 1.1 本章定位

本章介绍卷积神经网络 (Convolutional Neural Network, CNN) 在机器人2D视觉中的应用。在第六章中，我们学习了基于手工特征 (hand-crafted features) 的图像处理管道——Harris角点、SIFT描述子、Canny边缘检测等。这些方法依赖人类专家精心设计的数学规则来提取图像中的结构化信息。然而，手工特征在面对光照变化、视角变化、遮挡和复杂场景时往往表现不稳定。

**CNN 的核心思想**是让网络从数据中自动学习最优的特征表示，而不是依赖人工设计的规则。这一范式的转变使得视觉系统能够:
- 自动学习层次化的特征表示 (从边缘到纹理到部件到物体)
- 端到端 (end-to-end) 优化，直接从像素映射到任务输出
- 通过大规模数据获得强大的泛化能力

在机器人学中，CNN 广泛用于:
- **目标检测 (Object Detection)**: 识别并定位场景中的物体
- **语义分割 (Semantic Segmentation)**: 为每个像素分配类别标签
- **实例分割 (Instance Segmentation)**: 区分同一类别的不同实例
- **位姿估计**: 直接从图像回归物体位姿
- **抓取检测**: 预测可行的抓取位置和方向

### 1.2 学习目标

1. 理解从手工特征到学习特征的范式转变及其动机
2. 掌握卷积层、池化层、激活函数的工作原理和数学定义
3. 理解 CNN 中反向传播 (backpropagation) 的完整数学推导，特别是通过卷积层的梯度传播
4. 掌握经典 CNN 架构 (LeNet, AlexNet, VGG, ResNet) 的设计思想
5. 理解批归一化 (Batch Normalization) 的推导和为什么有效
6. 掌握数据增强 (data augmentation) 策略及其在机器人学中的应用
7. 理解迁移学习 (transfer learning) 和微调 (fine-tuning) 的实践方法
8. 掌握目标检测算法族: R-CNN, Fast R-CNN, Faster R-CNN, Mask R-CNN
9. 理解 YOLO 等单阶段检测器的设计原理
10. 掌握语义分割架构: FCN, U-Net, DeepLab
11. 能够用 PyTorch 实现本章的核心算法

### 1.3 章节结构

| 小节 | 内容 | 重点 |
|------|------|------|
| 二 | 核心概念与数学基础 | 卷积、反向传播、批归一化、ResNet、检测/分割架构 |
| 三 | 算法与代码实现 | 8 个可运行的 PyTorch 实现 |
| 四 | 核心 Takeaway 与延伸阅读 | 关键洞察与文献推荐 |
| 五 | 练习与思考 | 理论与实践练习 |

---

## 二、核心概念与数学基础 (Core Concepts & Math)

### 2.1 从手工特征到学习特征

#### 2.1.1 手工特征的局限性

在深度学习之前，计算机视觉系统由以下管道组成:

```
输入图像 → 手工特征提取 → 特征编码 → 分类器 → 输出
```

以 SIFT 为例，其设计包含多个精心设计的步骤: 尺度空间极值检测、关键点定位、方向分配、局部描述子计算。这些步骤基于对人类视觉系统的启发式理解，但存在根本性局限:

1. **表示能力有限**: 手工特征只能捕获预先定义的统计模式，无法适应数据中的复杂变化
2. **泛化困难**: 在一个数据集上表现良好的特征，在另一个领域可能完全失效
3. **无法端到端优化**: 特征提取和任务求解是分离的，特征无法根据任务目标进行优化
4. **设计成本高**: 需要大量领域专家知识来设计有效的特征

#### 2.1.2 学习特征的动机

CNN 的端到端学习范式改变了这一局面:

```
输入图像 → CNN (特征学习 + 任务求解) → 输出
```

核心优势:
- **层次化表示 (Hierarchical Representation)**: 浅层学习边缘和纹理，深层学习语义部件和物体
- **平移等变性 (Translation Equivariance)**: 卷积操作天然保证平移等变性
- **数据驱动**: 特征从数据中自动涌现，不需要人工设计

### 2.2 卷积神经网络基础

#### 2.2.1 卷积层 (Convolution Layer)

**定义**: 2D 离散卷积操作定义为:

$$(I * K)(i, j) = \sum_{m=0}^{k_h-1} \sum_{n=0}^{k_w-1} I(i+m, j+n) \cdot K(m, n)$$

其中 $$I \in \mathbb{R}^{H \times W}$$ 是输入图像，$$K \in \mathbb{R}^{k_h \times k_w}$$ 是卷积核 (kernel/filter)，$$*$$ 表示卷积操作。

对于多通道输入 (如 RGB 图像)，卷积操作推广为:

$$(I * K)(i, j, c_{out}) = \sum_{c_{in}=0}^{C_{in}-1} \sum_{m=0}^{k_h-1} \sum_{n=0}^{k_w-1} I(i+m, j+n, c_{in}) \cdot K(m, n, c_{in}, c_{out}) + b(c_{out})$$

其中 $$C_{in}$$ 是输入通道数，$$c_{out}$$ 是输出通道索引，$$b(c_{out})$$ 是偏置项。

**输出尺寸公式**:

$$H_{out} = \left\lfloor \frac{H_{in} + 2P - k_h}{S} \right\rfloor + 1$$

$$W_{out} = \left\lfloor \frac{W_{in} + 2P - k_w}{S} \right\rfloor + 1$$

其中 $$P$$ 是填充 (padding)，$$S$$ 是步长 (stride)。

**参数量**: 对于卷积层 $$(C_{in}, C_{out}, k_h, k_w)$$，参数量为:

$$params = C_{in} \times C_{out} \times k_h \times k_w + C_{out}$$

**计算量 (FLOPs)**:

$$FLOPs = 2 \times C_{in} \times C_{out} \times k_h \times k_w \times H_{out} \times W_{out}$$

#### 2.2.2 感受野 (Receptive Field)

**感受野**定义为输出特征图上一个像素所能"看到"的输入图像区域大小。对于 $$L$$ 层网络，第 $$l$$ 层的感受野 $$RF_l$$ 可以通过递推公式计算:

$$RF_l = RF_{l-1} + (k_l - 1) \times \prod_{i=1}^{l-1} S_i$$

其中 $$RF_0 = 1$$ (输入像素)，$$k_l$$ 是第 $$l$$ 层的卷积核大小，$$S_i$$ 是第 $$i$$ 层的步长。

**有效感受野 (Effective Receptive Field, ERF)** 比理论感受野小，因为卷积核中心的权重通常比边缘权重对输出的影响更大。ERF 近似服从高斯分布。

#### 2.2.3 池化层 (Pooling Layer)

池化层通过下采样降低特征图的空间分辨率，提供局部平移不变性。

**最大池化 (Max Pooling)**:

$$\text{MaxPool}(I)(i, j) = \max_{m \in [0, k-1], n \in [0, k-1]} I(i \cdot S + m, j \cdot S + n)$$

**平均池化 (Average Pooling)**:

$$\text{AvgPool}(I)(i, j) = \frac{1}{k^2} \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} I(i \cdot S + m, j \cdot S + n)$$

池化层**没有可学习参数**，但:
- 减小特征图尺寸，降低计算量
- 提供局部平移不变性
- 扩大感受野

#### 2.2.4 激活函数 (Activation Function)

激活函数为网络引入非线性，使 CNN 能够学习复杂映射。

**ReLU (Rectified Linear Unit)**:

$$\text{ReLU}(x) = \max(0, x)$$

**优点**: 计算简单、缓解梯度消失 (正半轴梯度恒为1)、稀疏激活
**缺点**: "死亡ReLU" 问题 (负半轴梯度为0，神经元可能永久失活)

**Leaky ReLU**:

$$\text{LeakyReLU}(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \le 0 \end{cases}$$

其中 $$\alpha \ll 1$$ (通常取 0.01)，解决死亡ReLU 问题。

**GELU (Gaussian Error Linear Unit)** (用于现代架构如 ViT):

$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

近似形式: $$\text{GELU}(x) \approx 0.5x\left(1 + \tanh\left[\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right]\right)$$

**Sigmoid**:

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

可用于门控机制和注意力机制，但不推荐作为中间层的激活函数 (梯度饱和问题)。

### 2.3 通过卷积层的反向传播

反向传播是 CNN 训练的核心。本节给出卷积层反向传播的完整数学推导。

#### 2.3.1 问题设定

设卷积层的前向传播为:

$$Y = X * W + b$$

其中 $$X \in \mathbb{R}^{C_{in} \times H_{in} \times W_{in}}$$, $$W \in \mathbb{R}^{C_{out} \times C_{in} \times k_h \times k_w}$$, $$b \in \mathbb{R}^{C_{out}}$$, $$Y \in \mathbb{R}^{C_{out} \times H_{out} \times W_{out}}$$。

给定损失函数 $$\mathcal{L}$$ 对输出 $$Y$$ 的梯度 $$\frac{\partial \mathcal{L}}{\partial Y}$$，我们需要计算:
1. $$\frac{\partial \mathcal{L}}{\partial X}$$ (传递给前一层)
2. $$\frac{\partial \mathcal{L}}{\partial W}$$ (用于更新卷积核权重)
3. $$\frac{\partial \mathcal{L}}{\partial b}$$ (用于更新偏置)

#### 2.3.2 展开形式

将卷积操作展开为逐元素形式 (假设 single channel, 无 padding, stride=1):

$$Y(i, j) = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} X(i+m, j+n) \cdot W(m, n) + b$$

#### 2.3.3 对输入 X 的梯度

由链式法则:

$$\frac{\partial \mathcal{L}}{\partial X(i, j)} = \sum_{i', j'} \frac{\partial \mathcal{L}}{\partial Y(i', j')} \cdot \frac{\partial Y(i', j')}{\partial X(i, j)}$$

其中 $$Y(i', j')$$ 依赖于 $$X(i, j)$$ 当且仅当 $$i' = i - m$$ 且 $$j' = j - n$$ 对于某些 $$m, n \in [0, k-1]$$。

因此:

$$\frac{\partial \mathcal{L}}{\partial X(i, j)} = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} \frac{\partial \mathcal{L}}{\partial Y(i-m, j-n)} \cdot W(m, n)$$

这等价于 **$$\frac{\partial \mathcal{L}}{\partial Y}$$ 与翻转卷积核的卷积**:

$$\frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} * \text{rot180}(W)$$

其中 $$\text{rot180}(W)(m, n) = W(k-1-m, k-1-n)$$。

#### 2.3.4 对卷积核 W 的梯度

$$\frac{\partial \mathcal{L}}{\partial W(m, n)} = \sum_{i, j} \frac{\partial \mathcal{L}}{\partial Y(i, j)} \cdot \frac{\partial Y(i, j)}{\partial W(m, n)}$$

由于 $$\frac{\partial Y(i, j)}{\partial W(m, n)} = X(i+m, j+n)$$:

$$\frac{\partial \mathcal{L}}{\partial W(m, n)} = \sum_{i, j} \frac{\partial \mathcal{L}}{\partial Y(i, j)} \cdot X(i+m, j+n)$$

这等价于 **输入 X 与输出梯度 $$\frac{\partial \mathcal{L}}{\partial Y}$$ 的互相关 (cross-correlation)**:

$$\frac{\partial \mathcal{L}}{\partial W} = X \star \frac{\partial \mathcal{L}}{\partial Y}$$

其中 $$\star$$ 表示互相关操作。

#### 2.3.5 对偏置 b 的梯度

$$\frac{\partial \mathcal{L}}{\partial b(c)} = \sum_{i, j} \frac{\partial \mathcal{L}}{\partial Y(i, j, c)}$$

即对输出梯度的所有空间位置求和。

#### 2.3.6 多通道情况

对于多通道卷积，上述推导自然地推广。设 $$X$$ 有 $$C_{in}$$ 个通道，$$W$$ 有 $$C_{out}$$ 个输出通道:

$$\frac{\partial \mathcal{L}}{\partial X(c_{in}, i, j)} = \sum_{c_{out}=0}^{C_{out}-1} \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} \frac{\partial \mathcal{L}}{\partial Y(c_{out}, i-m, j-n)} \cdot W(c_{out}, c_{in}, m, n)$$

$$\frac{\partial \mathcal{L}}{\partial W(c_{out}, c_{in}, m, n)} = \sum_{i, j} \frac{\partial \mathcal{L}}{\partial Y(c_{out}, i, j)} \cdot X(c_{in}, i+m, j+n)$$

### 2.4 经典 CNN 架构

#### 2.4.1 LeNet-5 (1998)

LeNet-5 是 Yann LeCun 等人提出的开创性 CNN 架构，用于手写数字识别 (MNIST)。其结构为:

```
Input(32x32) → Conv(5x5, 6) → AvgPool(2x2) → Conv(5x5, 16) → AvgPool(2x2) →
FC(120) → FC(84) → FC(10) → Softmax
```

LeNet 确立了 CNN 的基本范式: 卷积-池化-全连接层的堆叠结构。

#### 2.4.2 AlexNet (2012)

AlexNet 在 ImageNet 2012 竞赛中以巨大优势夺冠，标志着深度学习时代的开始。关键创新:

1. **ReLU 激活函数**: 替代 Sigmoid/Tanh，大幅加速训练
2. **Dropout 正则化**: 在全连接层使用 Dropout 防止过拟合
3. **数据增强**: 随机裁剪、水平翻转等
4. **GPU 并行训练**: 将模型分布在两个 GPU 上

结构:

```
Input(227x227x3) → Conv(11x11, 96, S=4) → MaxPool(3x3, S=2) →
Conv(5x5, 256) → MaxPool(3x3, S=2) → Conv(3x3, 384) → Conv(3x3, 384) →
Conv(3x3, 256) → MaxPool(3x3, S=2) → FC(4096) → FC(4096) → FC(1000) → Softmax
```

#### 2.4.3 VGG (2014)

VGG 的核心设计哲学是**简洁统一**: 全部使用 3x3 卷积核，通过堆叠小卷积核获得大感受野。

**两个 3x3 卷积的感受野等价于一个 5x5 卷积**: 经过第一个 3x3 卷积后，每个输出像素看到 3x3 区域；第二个 3x3 卷积在此基础上操作，最终感受野为 5x5。

**三个 3x3 卷积的感受野等价于一个 7x7 卷积**。

**为什么使用小卷积核?**
- 参数更少: 3 个 3x3 卷积 ($$3 \times 3 \times 3 = 27$$ 个参数) vs 1 个 7x7 卷积 ($$49$$ 个参数)，假设 $$C_{in}=C_{out}=1$$
- 更多非线性: 每个卷积层后都有 ReLU，增加了网络的表达能力
- 实际中: $$3 \times C \times 3 \times 3 \times C = 27C^2$$ vs $$C \times 7 \times 7 \times C = 49C^2$$

VGG-16 结构:

```
Input(224x224x3) → [Conv3-64]x2 → MaxPool → [Conv3-128]x2 → MaxPool →
[Conv3-256]x3 → MaxPool → [Conv3-512]x3 → MaxPool → [Conv3-512]x3 → MaxPool →
FC(4096) → FC(4096) → FC(1000) → Softmax
```

#### 2.4.4 ResNet (2015) — 残差连接

**核心问题**: 当网络深度增加时，训练误差不降反升 (**退化问题**，degradation problem)，这不是过拟合，而是优化困难。

**核心思想**: 引入**残差连接 (residual connection)**，让网络学习残差映射 $$H(x) - x$$ 而非直接学习 $$H(x)$$:

$$\text{ResidualBlock}(x) = \mathcal{F}(x, \{W_i\}) + x$$

其中 $$\mathcal{F}(x, \{W_i\})$$ 是残差函数 (通常为两个 3x3 卷积层)。

**梯度流动分析**: 设残差块的输出为 $$y = \mathcal{F}(x, \{W_i\}) + x$$，则损失对输入的梯度为:

$$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial y}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \left(\frac{\partial \mathcal{F}}{\partial x} + 1\right) = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial \mathcal{F}}{\partial x} + \frac{\partial \mathcal{L}}{\partial y}$$

**关键洞察**: 梯度 $$\frac{\partial \mathcal{L}}{\partial y}$$ 通过恒等映射 (identity mapping) 直接传递到 $$x$$，即使 $$\frac{\partial \mathcal{F}}{\partial x}$$ 非常小，梯度也不会消失。这解决了深层网络的梯度消失问题。

**瓶颈残差块 (Bottleneck Block)** (用于 ResNet-50/101/152):

$$\text{Bottleneck}(x) = \text{Conv}_{1\times1}^{C/4}(\text{ReLU}(\text{Conv}_{3\times3}^{C/4}(\text{ReLU}(\text{Conv}_{1\times1}^{C}(x))))) + x$$

其中 1x1 卷积用于先降维再升维，减少计算量。

**ResNet 变体结构对比**:

| 层数 | 每个阶段的块数 | 块类型 |
|------|---------------|--------|
| ResNet-18 | [2, 2, 2, 2] | BasicBlock |
| ResNet-34 | [3, 4, 6, 3] | BasicBlock |
| ResNet-50 | [3, 4, 6, 3] | Bottleneck |
| ResNet-101 | [3, 4, 23, 3] | Bottleneck |
| ResNet-152 | [3, 8, 36, 3] | Bottleneck |

### 2.5 批归一化 (Batch Normalization)

#### 2.5.1 内部协变量偏移 (Internal Covariate Shift)

在训练过程中，由于前面层的参数更新，每一层输入数据的分布会不断变化。这种现象被称为**内部协变量偏移**，它导致:
- 需要更小的学习率 (learning rate)
- 对参数初始化敏感
- 训练速度慢

#### 2.5.2 批归一化的数学定义

对于一个 mini-batch $$\mathcal{B} = \{x_1, x_2, \ldots, x_m\}$$，批归一化执行以下变换:

**步骤 1: 计算 mini-batch 均值**

$$\mu_{\mathcal{B}} = \frac{1}{m} \sum_{i=1}^{m} x_i$$

**步骤 2: 计算 mini-batch 方差**

$$\sigma_{\mathcal{B}}^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_{\mathcal{B}})^2$$

**步骤 3: 归一化**

$$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}$$

其中 $$\epsilon > 0$$ 是一个小常数，防止除零。

**步骤 4: 缩放和平移 (可学习参数)**

$$y_i = \gamma \hat{x}_i + \beta \equiv \text{BN}_{\gamma, \beta}(x_i)$$

其中 $$\gamma$$ (scale) 和 $$\beta$$ (shift) 是可学习的仿射变换参数，恢复了网络的表达能力 (如果归一化后的分布是最优的，网络可以学习 $$\gamma = \sqrt{\sigma_{\mathcal{B}}^2}$$ 和 $$\beta = \mu_{\mathcal{B}}$$)。

#### 2.5.3 批归一化的反向传播

批归一化的梯度计算是链式法则的经典应用:

$$\frac{\partial \mathcal{L}}{\partial \hat{x}_i} = \frac{\partial \mathcal{L}}{\partial y_i} \cdot \gamma$$

$$\frac{\partial \mathcal{L}}{\partial \sigma_{\mathcal{B}}^2} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial \hat{x}_i} \cdot (x_i - \mu_{\mathcal{B}}) \cdot \left(-\frac{1}{2}\right) \cdot (\sigma_{\mathcal{B}}^2 + \epsilon)^{-3/2}$$

$$\frac{\partial \mathcal{L}}{\partial \mu_{\mathcal{B}}} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial \hat{x}_i} \cdot \frac{-1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \frac{\partial \mathcal{L}}{\partial \sigma_{\mathcal{B}}^2} \cdot \frac{\sum_{i=1}^{m} -2(x_i - \mu_{\mathcal{B}})}{m}$$

$$\frac{\partial \mathcal{L}}{\partial x_i} = \frac{\partial \mathcal{L}}{\partial \hat{x}_i} \cdot \frac{1}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \frac{\partial \mathcal{L}}{\partial \sigma_{\mathcal{B}}^2} \cdot \frac{2(x_i - \mu_{\mathcal{B}})}{m} + \frac{\partial \mathcal{L}}{\partial \mu_{\mathcal{B}}} \cdot \frac{1}{m}$$

$$\frac{\partial \mathcal{L}}{\partial \gamma} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial y_i} \cdot \hat{x}_i$$

$$\frac{\partial \mathcal{L}}{\partial \beta} = \sum_{i=1}^{m} \frac{\partial \mathcal{L}}{\partial y_i}$$

#### 2.5.4 为什么批归一化有效？

1. **减少内部协变量偏移**: 稳定每层输入的分布
2. **平滑优化景观**: 批归一化使损失函数的地形更加平滑，梯度更可预测，允许更大的学习率
3. **正则化效果**: mini-batch 统计量的噪声起到轻微的正则化作用，类似于 Dropout
4. **减少对初始化的敏感性**: 即使初始化不理想，批归一化也能帮助网络收敛

#### 2.5.5 训练与推理时的差异

在推理 (inference) 时，使用训练集上计算的**运行均值 (running mean)** 和**运行方差 (running variance)**，而非当前 mini-batch 的统计量:

$$y = \gamma \cdot \frac{x - \mathbb{E}[x]}{\sqrt{\text{Var}[x] + \epsilon}} + \beta$$

其中 $$\mathbb{E}[x]$$ 和 $$\text{Var}[x]$$ 通常通过指数移动平均 (exponential moving average) 在训练过程中维护:

$$\mathbb{E}[x]^{(t)} = \alpha \cdot \mathbb{E}[x]^{(t-1)} + (1 - \alpha) \cdot \mu_{\mathcal{B}}^{(t)}$$

$$\text{Var}[x]^{(t)} = \alpha \cdot \text{Var}[x]^{(t-1)} + (1 - \alpha) \cdot \sigma_{\mathcal{B}}^{2(t)}$$

标准动量值 $$\alpha = 0.9$$ 或 $$0.99$$。

### 2.6 数据增强 (Data Augmentation) 策略

数据增强是提高 CNN 泛化能力的关键技术，在机器人学中尤为重要，因为真实世界的视觉条件变化极大。

#### 2.6.1 几何变换

- **随机裁剪 (Random Crop)** 和 **随机缩放 (Random Resized Crop)**: 模拟目标在不同距离和部分遮挡下的外观
- **随机水平翻转 (Random Horizontal Flip)**: 模拟左右镜像场景
- **随机旋转 (Random Rotation)** ($$\pm \theta$$ 度): 模拟相机或物体的倾斜
- **随机仿射变换 (Random Affine)** 和 **随机透视变换 (Random Perspective)**

#### 2.6.2 光度变换

- **亮度/对比度/饱和度/色相调整 (Color Jitter)**: 模拟不同的光照条件
- **高斯噪声 (Gaussian Noise)**: 模拟传感器噪声
- **高斯模糊 (Gaussian Blur)**: 模拟运动模糊或失焦
- **随机灰度化 (Random Grayscale)**: 使网络不过度依赖颜色信息

#### 2.6.3 机器人学特有的增强策略

- **域随机化 (Domain Randomization)**: 在仿真中随机化纹理、光照、背景等，使模型在仿真中训练后在真实世界也能泛化
- **遮挡增强 (Cutout / Random Erasing)**: 随机遮挡图像的一部分，模拟部分遮挡
- **混合增强 (MixUp / CutMix)**: 将两张图像及其标签按比例混合，增强模型对分布外样本的鲁棒性

#### 2.6.4 MixUp 的数学定义

$$\tilde{x} = \lambda x_i + (1 - \lambda) x_j$$
$$\tilde{y} = \lambda y_i + (1 - \lambda) y_j$$

其中 $$\lambda \sim \text{Beta}(\alpha, \alpha)$$，$$\alpha$$ 是混合强度超参数 (通常 $$\alpha = 0.2$$)。

#### 2.6.5 CutMix 的数学定义

从图像 $$x_i$$ 中裁剪一个矩形区域，用图像 $$x_j$$ 的对应区域替换:

$$\tilde{x} = M \odot x_i + (1 - M) \odot x_j$$
$$\tilde{y} = \lambda y_i + (1 - \lambda) y_j$$

其中 $$M \in \{0, 1\}^{H \times W}$$ 是二进制掩码，$$\lambda = \frac{\text{area of cropped region}}{H \times W}$$。

### 2.7 迁移学习与微调

#### 2.7.1 迁移学习的基本概念

**迁移学习 (Transfer Learning)** 是指将在一个任务 (源域) 上训练的模型知识迁移到另一个相关任务 (目标域) 上。在视觉中，通常使用 ImageNet 预训练的 CNN 作为特征提取器或初始化点。

**为什么有效?**
- CNN 的低层特征 (边缘、纹理) 是通用的，跨任务共享
- 高层特征逐渐变得任务特定
- 预训练模型已经学习了丰富的视觉表示

#### 2.7.2 微调策略

**策略 1: 作为固定特征提取器**
- 冻结所有卷积层
- 仅替换并训练最后的全连接层
- 适用于目标数据集很小且与 ImageNet 相似的情况

**策略 2: 微调部分层**
- 冻结早期层，仅微调后期层
- 适用于目标数据集中等大小、与 ImageNet 有一定差异的情况

**策略 3: 全网络微调**
- 使用预训练权重初始化，然后微调整个网络
- 使用较小的学习率 (通常为原始学习率的 1/10)
- 适用于目标数据集较大、与 ImageNet 差异较大的情况

**机器人学中的典型应用**:
- ImageNet 预训练 → 机器人抓取检测
- ImageNet 预训练 → 物体位姿估计
- 仿真域预训练 → 真实域微调 (Sim-to-Real Transfer)

### 2.8 目标检测: R-CNN 家族

目标检测需要同时回答两个问题: "在哪里?" (定位) 和 "是什么?" (分类)。

#### 2.8.1 R-CNN (2014)

**R-CNN 管道**:

```
输入图像 → 选择性搜索(Selective Search) → ~2000 候选区域 →
每个区域: 裁剪+缩放 → CNN → 特征向量 → SVM分类器 + 边界框回归
```

**问题**:
- 每个候选区域独立通过 CNN，计算量巨大 (~2000 次 CNN 前向传播)
- 训练是多阶段的 (CNN 微调 → SVM 训练 → 边界框回归器训练)
- 选择性搜索是固定的，无法学习

#### 2.8.2 Fast R-CNN (2015)

**核心改进**: 共享卷积计算。

```
输入图像 → CNN → 共享特征图 → RoI Pooling → FC → 分类 + 边界框回归
```

**RoI Pooling (Region of Interest Pooling)**:
- 将任意大小的候选区域映射到固定大小的特征图 (如 7x7)
- 将 RoI 划分为 $$H \times W$$ 个网格，每个网格内做最大池化

**多任务损失**:

$$\mathcal{L} = \mathcal{L}_{cls}(p, u) + \lambda \cdot [u \ge 1] \cdot \mathcal{L}_{loc}(t^u, v)$$

其中 $$\mathcal{L}_{cls}$$ 是分类损失 (交叉熵)，$$\mathcal{L}_{loc}$$ 是边界框回归损失 (平滑 L1 损失):

$$\text{smooth}_{L1}(x) = \begin{cases} 0.5x^2 & \text{if } \lvert x \rvert < 1 \\ \lvert x \rvert - 0.5 & \text{otherwise} \end{cases}$$

#### 2.8.3 Faster R-CNN (2015)

**核心创新**: 引入**区域提议网络 (Region Proposal Network, RPN)**，实现端到端的提议生成。

**RPN 工作原理**:
在每个特征图位置，定义 $$k$$ 个**锚框 (anchor boxes)**，具有不同的尺度和长宽比。RPN 对每个锚框预测:
1. 目标性分数 (objectness score): 2 个值 (前景/背景)
2. 边界框回归偏移量: 4 个值

**锚框参数化**: 设锚框为 $$(x_a, y_a, w_a, h_a)$$，真实边界框为 $$(x, y, w, h)$$，回归目标为:

$$t_x = \frac{x - x_a}{w_a}, \quad t_y = \frac{y - y_a}{h_a}$$

$$t_w = \log\frac{w}{w_a}, \quad t_h = \log\frac{h}{h_a}$$

**RPN 损失**:

$$\mathcal{L}_{RPN} = \frac{1}{N_{cls}} \sum_i \mathcal{L}_{cls}(p_i, p_i^*) + \lambda \frac{1}{N_{reg}} \sum_i p_i^* \cdot \mathcal{L}_{reg}(t_i, t_i^*)$$

其中 $$p_i^*$$ 是锚框的标签 (1 表示与真实框的 IoU > 0.7，0 表示 IoU < 0.3)。

**Faster R-CNN 是第一个真正端到端的深度学习目标检测器**，RPN 和检测网络共享卷积特征。

#### 2.8.4 Mask R-CNN (2017)

**Mask R-CNN** 在 Faster R-CNN 的基础上增加了一个分割分支，同时进行目标检测和实例分割。

**关键改进**: **RoIAlign** 替代 RoIPooling

RoIPooling 的量化操作导致特征与输入图像之间的**不对齐 (misalignment)**。RoIAlign 使用双线性插值 (bilinear interpolation) 来避免量化:

$$\text{RoIAlign}(x, y) = \sum_{i,j} f(i,j) \cdot \max(0, 1 - \lvert x - i \rvert) \cdot \max(0, 1 - \lvert y - j \rvert)$$

**多任务损失**:

$$\mathcal{L} = \mathcal{L}_{cls} + \mathcal{L}_{box} + \mathcal{L}_{mask}$$

其中 $$\mathcal{L}_{mask}$$ 是对每个 RoI 的 $$K$$ 个类别 ($$K$$ 是类别数) 分别预测 $$m \times m$$ 的二值掩码，使用逐像素 sigmoid 和二值交叉熵损失。对于真实类别 $$k$$，仅使用第 $$k$$ 个掩码计算损失 (解耦分类和分割)。

### 2.9 单阶段检测器: YOLO

#### 2.9.1 YOLO 的核心思想

**You Only Look Once (YOLO)** 将目标检测视为一个回归问题，直接从图像像素预测边界框和类别概率。

**YOLO 的工作流程**:
1. 将输入图像划分为 $$S \times S$$ 的网格
2. 每个网格预测 $$B$$ 个边界框和置信度分数
3. 每个网格预测 $$C$$ 个类别条件概率
4. 使用非极大值抑制 (Non-Maximum Suppression, NMS) 去除重复检测

**置信度分数**:

$$\text{Confidence} = \text{Pr}(\text{Object}) \times \text{IoU}_{\text{pred}}^{\text{truth}}$$

**类别特定置信度**:

$$\text{Pr}(\text{Class}_i \mid \text{Object}) \times \text{Pr}(\text{Object}) \times \text{IoU}_{\text{pred}}^{\text{truth}} = \text{Pr}(\text{Class}_i) \times \text{IoU}_{\text{pred}}^{\text{truth}}$$

**YOLO 损失函数**:

$$\begin{aligned}
\mathcal{L} &= \lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[(x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2\right] \\
&+ \lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[\left(\sqrt{w_i} - \sqrt{\hat{w}_i}\right)^2 + \left(\sqrt{h_i} - \sqrt{\hat{h}_i}\right)^2\right] \\
&+ \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} (C_i - \hat{C}_i)^2 \\
&+ \lambda_{\text{noobj}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{noobj}} (C_i - \hat{C}_i)^2 \\
&+ \sum_{i=0}^{S^2} \mathbb{1}_{i}^{\text{obj}} \sum_{c \in \text{classes}} (p_i(c) - \hat{p}_i(c))^2
\end{aligned}$$

其中 $$\lambda_{\text{coord}} = 5$$, $$\lambda_{\text{noobj}} = 0.5$$，对宽高使用平方根以减小大框和小框之间损失的不平衡。

#### 2.9.2 两阶段 vs 单阶段检测器

| 特性 | 两阶段 (Faster R-CNN) | 单阶段 (YOLO/SSD) |
|------|----------------------|-------------------|
| 速度 | 慢 (5-10 FPS) | 快 (30-100+ FPS) |
| 精度 | 高 | 略低 (差距在缩小) |
| 小目标检测 | 好 | 较差 |
| 适合机器人任务 | 离线感知 | 实时感知 |

**在机器人学中**: YOLO 适合需要实时响应的任务 (导航、避障)，Faster/Mask R-CNN 适合需要高精度的任务 (精细操作)。

### 2.10 语义分割 (Semantic Segmentation)

语义分割为图像中的每个像素分配一个类别标签，但不区分同一类别的不同实例。

#### 2.10.1 全卷积网络 (Fully Convolutional Network, FCN)

**核心思想**: 将分类网络 (如 VGG) 的全连接层替换为 1x1 卷积层，然后通过上采样恢复空间分辨率。

**FCN 将分类网络改造为分割网络**:
1. 将 FC 层替换为 1x1 卷积层: 输出不再是类别向量，而是空间特征图
2. 使用转置卷积 (transposed convolution) 或双线性插值进行上采样
3. 引入跳跃连接 (skip connections) 融合不同尺度的特征

**跳跃连接**: 直接对深层低分辨率特征进行上采样缺乏细节信息。FCN 通过跳跃连接将浅层的高分辨率特征与深层的语义特征融合:

```
Pool5 → 32x 上采样 → FCN-32s (粗糙)
Pool5 → 2x 上采样 + Pool4 → 16x 上采样 → FCN-16s (中等)
Pool5 → 2x 上采样 + Pool4 → 2x 上采样 + Pool3 → 8x 上采样 → FCN-8s (精细)
```

#### 2.10.2 U-Net (2015)

U-Net 是 FCN 的对称扩展，专为生物医学图像分割设计，现已成为分割任务的标准基线。

**U-Net 架构**:
- **编码器 (Encoder/Contracting Path)**: 标准 CNN，重复应用两个 3x3 卷积 + ReLU + 2x2 最大池化
- **解码器 (Decoder/Expanding Path)**: 上采样 + 2x2 转置卷积 + 与编码器对应层的跳跃连接 + 两个 3x3 卷积 + ReLU
- **跳跃连接**: 将编码器特征图直接拼接到解码器对应层，保留空间细节信息

**U-Net 的优势**:
- 对称的编码器-解码器结构
- 丰富的跳跃连接保留空间信息
- 适用于小样本数据集 (医学图像、机器人感知)

#### 2.10.3 DeepLab

**DeepLab 系列**引入了两个关键创新:

**空洞卷积 (Atrous/Dilated Convolution)**:
在标准卷积核的元素之间插入空洞 (零值)，在不增加参数的情况下扩大感受野:

$$(I *_{\text{dilated}} K)(i, j) = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} I(i + r \cdot m, j + r \cdot n) \cdot K(m, n)$$

其中 $$r$$ 是空洞率 (dilation rate)。有效感受野为 $$(r \cdot (k-1) + 1) \times (r \cdot (k-1) + 1)$$。

**空洞空间金字塔池化 (Atrous Spatial Pyramid Pooling, ASPP)**:
在多个空洞率下并行应用空洞卷积，捕获多尺度上下文信息:

$$\text{ASPP}(x) = \text{Concat}[\text{Conv}_{1\times1}(x), \text{Conv}_{3\times3, r=6}(x), \text{Conv}_{3\times3, r=12}(x), \text{Conv}_{3\times3, r=18}(x), \text{GlobalAvgPool}(x)]$$

**DeepLab 的三个版本**:
- DeepLabv1: 空洞卷积 + 全连接 CRF 后处理
- DeepLabv2: ASPP 模块
- DeepLabv3: 改进的 ASPP (添加批归一化 + 全局平均池化分支)

### 2.11 实例分割与全景分割

#### 2.11.1 实例分割 (Instance Segmentation)

实例分割需要同时 (a) 检测每个物体实例，(b) 为每个实例生成像素级掩码。主要方法:

- **检测-分割 (Detect-then-Segment)**: Mask R-CNN 是代表
- **聚类 (Clustering)**: 学习每个像素的嵌入向量，然后聚类
- **Transformer-based**: 如 DETR + 分割头

#### 2.11.2 全景分割 (Panoptic Segmentation)

全景分割统一了语义分割 (对"stuff"如天空、道路) 和实例分割 (对"things"如人、车)。每个像素同时被分配一个语义标签和一个实例 ID。

---

## 三、算法与代码实现 (Algorithms & Code)

### 3.1 环境准备

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
import math
from collections import OrderedDict

# 检查设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
```

### 3.2 从零实现 CNN 基础组件

以下代码仅使用 PyTorch 张量操作，不依赖 `torch.nn` 中的高级 API，展示 CNN 各层的内部工作原理。

```python
class Conv2dFromScratch:
    """
    从零实现 2D 卷积层.
    
    数学定义:
        Y(c_out, i, j) = sum_{c_in, m, n} X(c_in, i+m, j+n) * W(c_out, c_in, m, n) + b(c_out)
    
    实现策略: 使用 im2col 将卷积转换为矩阵乘法
        (1) 将输入展开为列矩阵 (im2col)
        (2) 将卷积核展开为行矩阵
        (3) 矩阵乘法 + 偏置
        (4) 重新排列为输出形状
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride
        self.padding = padding
        
        # He (Kaiming) 初始化
        fan_in = in_channels * self.kernel_size[0] * self.kernel_size[1]
        std = math.sqrt(2.0 / fan_in)
        self.W = torch.randn(out_channels, in_channels, *self.kernel_size) * std
        self.b = torch.zeros(out_channels)
        
        # 梯度存储
        self.dW = torch.zeros_like(self.W)
        self.db = torch.zeros_like(self.b)
        
    def im2col(self, x):
        """将输入张量转换为列矩阵，用于高效的卷积计算."""
        N, C, H, W = x.shape
        k_h, k_w = self.kernel_size
        p = self.padding
        s = self.stride
        
        H_out = (H + 2 * p - k_h) // s + 1
        W_out = (W + 2 * p - k_w) // s + 1
        
        # 添加 padding
        if p > 0:
            x_padded = F.pad(x, (p, p, p, p))
        else:
            x_padded = x
        
        # 提取所有滑动窗口
        cols = torch.zeros(N, C, k_h, k_w, H_out, W_out)
        for i in range(k_h):
            for j in range(k_w):
                cols[:, :, i, j, :, :] = x_padded[:, :, i:i+H_out*s:s, j:j+W_out*s:s]
        
        # 重新排列为 (N * H_out * W_out, C * k_h * k_w)
        cols = cols.permute(0, 4, 5, 1, 2, 3).contiguous()
        cols = cols.view(N * H_out * W_out, -1)
        return cols, (N, H_out, W_out, x_padded)
    
    def forward(self, x):
        """
        前向传播.
        
        Args:
            x: 输入张量 (N, C_in, H, W)
        Returns:
            out: 输出张量 (N, C_out, H_out, W_out)
        """
        N, C, H, W = x.shape
        k_h, k_w = self.kernel_size
        
        self.x_shape = (N, C, H, W)
        
        cols, (N, H_out, W_out, x_padded) = self.im2col(x)
        self.x_cols = cols
        self.x_padded = x_padded
        
        # 将卷积核展开为 (C_out, C_in * k_h * k_w)
        W_col = self.W.view(self.out_channels, -1)
        
        # 矩阵乘法: (N * H_out * W_out, C_in * k_h * k_w) @ (C_in * k_h * k_w, C_out)
        out = cols @ W_col.T + self.b
        
        # 重新排列为 (N, H_out, W_out, C_out) → (N, C_out, H_out, W_out)
        out = out.view(N, H_out, W_out, self.out_channels)
        out = out.permute(0, 3, 1, 2).contiguous()
        
        return out
    
    def backward(self, dout):
        """
        反向传播: 计算 dL/dX, dL/dW, dL/db.
        
        Args:
            dout: 损失对输出的梯度 (N, C_out, H_out, W_out)
        Returns:
            dx: 损失对输入的梯度 (N, C_in, H, W)
        """
        N, C_out, H_out, W_out = dout.shape
        _, C_in, H, W = self.x_shape
        k_h, k_w = self.kernel_size
        s = self.stride
        p = self.padding
        
        # 将 dout 展开为 (N * H_out * W_out, C_out)
        dout_reshaped = dout.permute(0, 2, 3, 1).contiguous().view(-1, C_out)
        
        # dL/dW: (C_out, C_in * k_h * k_w) = dout_reshaped.T @ x_cols
        self.dW = (dout_reshaped.T @ self.x_cols).view(self.W.shape)
        
        # dL/db: (C_out,)
        self.db = dout_reshaped.sum(dim=0)
        
        # dL/dX: 通过 col2im 转换
        W_col = self.W.view(C_out, -1)
        dcols = dout_reshaped @ W_col  # (N * H_out * W_out, C_in * k_h * k_w)
        
        # col2im
        dx_padded = torch.zeros_like(self.x_padded)
        dcols = dcols.view(N, H_out, W_out, C_in, k_h, k_w)
        
        for i in range(k_h):
            for j in range(k_w):
                dx_padded[:, :, i:i+H_out*s:s, j:j+W_out*s:s] += dcols[:, :, :, :, i, j].permute(0, 3, 1, 2)
        
        # 去除 padding
        if p > 0:
            dx = dx_padded[:, :, p:-p, p:-p]
        else:
            dx = dx_padded
        
        return dx


class BatchNormFromScratch:
    """
    从零实现批归一化层.
    
    训练时: y = gamma * (x - mu) / sqrt(var + eps) + beta
    推理时: 使用运行均值/方差
    """
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        
        # 可学习参数
        self.gamma = torch.ones(num_features)
        self.beta = torch.zeros(num_features)
        
        # 运行统计量 (用于推理)
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)
        
        # 梯度存储
        self.dgamma = torch.zeros_like(self.gamma)
        self.dbeta = torch.zeros_like(self.beta)
        
    def forward(self, x, training=True):
        """
        前向传播.
        
        Args:
            x: (N, C, H, W) 或 (N, D)
            training: 是否在训练模式
        """
        self.training = training
        self.x_shape = x.shape
        
        if x.dim() == 4:
            # 卷积层输出: (N, C, H, W) → 在 (N, H, W) 上计算统计量
            N, C, H, W = x.shape
            x_reshaped = x.permute(0, 2, 3, 1).contiguous().view(-1, C)
        else:
            # 全连接层输出: (N, D)
            x_reshaped = x
        
        if training:
            self.mu = x_reshaped.mean(dim=0)
            self.var = x_reshaped.var(dim=0, unbiased=False)
            
            # 更新运行统计量
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * self.mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * self.var
            
            self.x_centered = x_reshaped - self.mu
            self.std_inv = 1.0 / torch.sqrt(self.var + self.eps)
            self.x_hat = self.x_centered * self.std_inv
            
            out_reshaped = self.gamma * self.x_hat + self.beta
        else:
            x_hat = (x_reshaped - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            out_reshaped = self.gamma * x_hat + self.beta
        
        if x.dim() == 4:
            out = out_reshaped.view(N, H, W, C).permute(0, 3, 1, 2).contiguous()
        else:
            out = out_reshaped
        
        return out
    
    def backward(self, dout):
        """反向传播 (完整推导)."""
        if dout.dim() == 4:
            N, C, H, W = dout.shape
            dout = dout.permute(0, 2, 3, 1).contiguous().view(-1, C)
        
        m = dout.shape[0]  # N * H * W
        
        # dL/dgamma, dL/dbeta
        self.dgamma = (dout * self.x_hat).sum(dim=0)
        self.dbeta = dout.sum(dim=0)
        
        # dL/dx_hat
        dx_hat = dout * self.gamma
        
        # dL/dvar
        dvar = (dx_hat * self.x_centered * (-0.5) * (self.var + self.eps) ** (-1.5)).sum(dim=0)
        
        # dL/dmu
        dmu = (dx_hat * (-self.std_inv)).sum(dim=0) + dvar * (-2.0 / m) * self.x_centered.sum(dim=0)
        
        # dL/dx
        dx = dx_hat * self.std_inv + dvar * (2.0 / m) * self.x_centered + dmu / m
        
        if self.x_shape is not None and len(self.x_shape) == 4:
            N, C, H, W = self.x_shape
            dx = dx.view(N, H, W, C).permute(0, 3, 1, 2).contiguous()
        
        return dx


class ReLUFromScratch:
    """ReLU 激活函数: f(x) = max(0, x)."""
    def forward(self, x):
        self.mask = (x > 0)
        return x * self.mask
    
    def backward(self, dout):
        return dout * self.mask


class MaxPool2dFromScratch:
    """从零实现 2D 最大池化."""
    def __init__(self, kernel_size, stride=None):
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride if stride is not None else self.kernel_size[0]
    
    def forward(self, x):
        N, C, H, W = x.shape
        k_h, k_w = self.kernel_size
        s = self.stride
        
        H_out = (H - k_h) // s + 1
        W_out = (W - k_w) // s + 1
        
        out = torch.zeros(N, C, H_out, W_out)
        self.argmax_indices = torch.zeros(N, C, H_out, W_out, dtype=torch.long)
        
        for i in range(H_out):
            for j in range(W_out):
                patch = x[:, :, i*s:i*s+k_h, j*s:j*s+k_w]
                patch_flat = patch.view(N, C, -1)
                vals, idx = patch_flat.max(dim=-1)
                out[:, :, i, j] = vals
                self.argmax_indices[:, :, i, j] = idx
        
        self.x_shape = x.shape
        return out
    
    def backward(self, dout):
        N, C, H, W = self.x_shape
        k_h, k_w = self.kernel_size
        s = self.stride
        
        H_out, W_out = dout.shape[2], dout.shape[3]
        dx = torch.zeros_like(torch.zeros(N, C, H, W))
        
        for i in range(H_out):
            for j in range(W_out):
                idx = self.argmax_indices[:, :, i, j]
                patch_dx = torch.zeros(N, C, k_h * k_w)
                for n in range(N):
                    for c in range(C):
                        patch_dx[n, c, idx[n, c]] = dout[n, c, i, j]
                dx[:, :, i*s:i*s+k_h, j*s:j*s+k_w] += patch_dx.view(N, C, k_h, k_w)
        
        return dx
```

### 3.3 ResNet 实现

```python
class BasicBlock(nn.Module):
    """
    ResNet 基本残差块 (用于 ResNet-18/34).
    
    结构: Conv3x3 → BN → ReLU → Conv3x3 → BN → + shortcut → ReLU
    """
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity  # 残差连接: F(x) + x
        out = F.relu(out)
        
        return out


class Bottleneck(nn.Module):
    """
    瓶颈残差块 (用于 ResNet-50/101/152).
    
    结构: Conv1x1 → BN → ReLU → Conv3x3 → BN → ReLU → Conv1x1 → BN → + shortcut → ReLU
    1x1 卷积先降维再升维, 减少计算量.
    """
    expansion = 4
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        mid_channels = out_channels
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = F.relu(out)
        
        return out


class ResNet(nn.Module):
    """
    ResNet 主干网络.
    
    支持 ResNet-18, 34, 50, 101, 152.
    
    架构:
        - conv1: 7x7 卷积, stride=2
        - maxpool: 3x3, stride=2
        - layer1-4: 残差块堆叠
        - avgpool: 自适应平均池化
        - fc: 全连接分类层
    """
    def __init__(self, block, layers, num_classes=1000):
        super(ResNet, self).__init__()
        self.in_channels = 64
        
        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 四个残差阶段
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        # 初始化权重
        self._initialize_weights()
    
    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


def resnet18(num_classes=1000):
    """构造 ResNet-18."""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)


def resnet34(num_classes=1000):
    """构造 ResNet-34."""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)


def resnet50(num_classes=1000):
    """构造 ResNet-50."""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes)
```

### 3.4 U-Net 语义分割

```python
class DoubleConv(nn.Module):
    """U-Net 的基本卷积块: (Conv → BN → ReLU) × 2."""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """U-Net 编码器下采样块: MaxPool → DoubleConv."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """U-Net 解码器上采样块: UpSample → Concat(skip) → DoubleConv."""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        """
        Args:
            x1: 解码器当前特征图 (上采样后的)
            x2: 编码器对应层的跳跃连接特征图
        """
        x1 = self.up(x1)
        
        # 处理尺寸不匹配 (padding)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)  # 跳跃连接拼接
        return self.conv(x)


class OutConv(nn.Module):
    """U-Net 输出卷积: 1x1 卷积将特征图映射到类别数."""
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net 语义分割网络.
    
    架构:
        编码器: 4 层下采样, 每层通道数翻倍 (64 → 128 → 256 → 512 → 1024)
        解码器: 4 层上采样, 每层通道数减半, 与编码器对应层跳跃连接
        输出: 1x1 卷积 → n_classes 通道
    
    总参数量: ~31M (对于 base=64)
    """
    def __init__(self, n_channels=3, n_classes=1, bilinear=True, base_channels=64):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        
        # 编码器
        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down(base_channels * 8, base_channels * 16 // factor)
        
        # 解码器
        self.up1 = Up(base_channels * 16, base_channels * 8 // factor, bilinear)
        self.up2 = Up(base_channels * 8, base_channels * 4 // factor, bilinear)
        self.up3 = Up(base_channels * 4, base_channels * 2 // factor, bilinear)
        self.up4 = Up(base_channels * 2, base_channels, bilinear)
        
        self.outc = OutConv(base_channels, n_classes)
    
    def forward(self, x):
        # 编码器路径
        x1 = self.inc(x)       # 64 channels
        x2 = self.down1(x1)    # 128 channels
        x3 = self.down2(x2)    # 256 channels
        x4 = self.down3(x3)    # 512 channels
        x5 = self.down4(x4)    # 1024 channels
        
        # 解码器路径 (带跳跃连接)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        logits = self.outc(x)
        return logits
```

### 3.5 简化版 Faster R-CNN 风格目标检测器

```python
class RegionProposalNetwork(nn.Module):
    """
    区域提议网络 (RPN).
    
    在每个特征图位置上预测 k 个锚框的目标性和边界框偏移.
    """
    def __init__(self, in_channels, num_anchors=9):
        super().__init__()
        self.num_anchors = num_anchors
        
        # 共享卷积
        self.conv = nn.Conv2d(in_channels, 512, kernel_size=3, padding=1)
        
        # 分类头: 预测每个锚框是否是目标 (2 * num_anchors)
        self.cls_logits = nn.Conv2d(512, num_anchors * 2, kernel_size=1)
        
        # 回归头: 预测边界框偏移 (4 * num_anchors)
        self.bbox_pred = nn.Conv2d(512, num_anchors * 4, kernel_size=1)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, features):
        """
        Args:
            features: 特征图 (N, C, H, W)
        Returns:
            objectness: (N, num_anchors*2, H, W)
            bbox_deltas: (N, num_anchors*4, H, W)
        """
        t = F.relu(self.conv(features))
        objectness = self.cls_logits(t)
        bbox_deltas = self.bbox_pred(t)
        return objectness, bbox_deltas


def generate_anchors(base_size=16, ratios=[0.5, 1.0, 2.0], scales=[8, 16, 32]):
    """
    生成锚框.
    
    Args:
        base_size: 基础大小
        ratios: 长宽比列表
        scales: 尺度列表
    Returns:
        anchors: (num_anchors, 4) [x1, y1, x2, y2] 格式
    """
    anchors = []
    for ratio in ratios:
        w = base_size * math.sqrt(ratio)
        h = base_size / math.sqrt(ratio)
        for scale in scales:
            anchors.append([-scale * w / 2, -scale * h / 2, scale * w / 2, scale * h / 2])
    return torch.tensor(anchors)


def compute_iou(box1, box2):
    """
    计算两个边界框之间的 IoU (Intersection over Union).
    
    IoU = Area(Intersection) / Area(Union)
    
    Args:
        box1: (N, 4) [x1, y1, x2, y2]
        box2: (M, 4) [x1, y1, x2, y2]
    Returns:
        iou: (N, M)
    """
    N, M = box1.shape[0], box2.shape[0]
    
    # 计算交集
    lt = torch.max(box1[:, None, :2], box2[:, :2])  # (N, M, 2)
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])  # (N, M, 2)
    wh = (rb - lt).clamp(min=0)  # (N, M, 2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N, M)
    
    # 计算并集
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])  # (N,)
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])  # (M,)
    union = area1[:, None] + area2 - inter
    
    return inter / (union + 1e-6)


def nms(boxes, scores, iou_threshold=0.5):
    """
    非极大值抑制 (Non-Maximum Suppression).
    
    Args:
        boxes: (N, 4) [x1, y1, x2, y2]
        scores: (N,)
        iou_threshold: IoU 阈值
    Returns:
        keep: 保留的索引列表
    """
    if boxes.shape[0] == 0:
        return []
    
    # 按分数降序排序
    _, order = scores.sort(descending=True)
    
    keep = []
    while order.numel() > 0:
        if order.numel() == 1:
            keep.append(order.item())
            break
        
        i = order[0].item()
        keep.append(i)
        
        # 计算当前最高分框与其余框的 IoU
        ious = compute_iou(boxes[order[0:1]], boxes[order[1:]])[0]
        
        # 保留 IoU 低于阈值的框
        mask = ious <= iou_threshold
        order = order[1:][mask]
    
    return keep


class SimpleFasterRCNN(nn.Module):
    """
    简化版 Faster R-CNN 检测器.
    
    结构:
        Backbone (ResNet) → RPN → RoI Pooling → 分类 + 边界框回归
    """
    def __init__(self, num_classes, backbone='resnet50'):
        super().__init__()
        
        # 使用 ResNet-50 作为骨干网络 (去掉最后的全连接层)
        if backbone == 'resnet50':
            resnet = models.resnet50(pretrained=True)
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            backbone_out_channels = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # RPN
        self.rpn = RegionProposalNetwork(backbone_out_channels, num_anchors=9)
        
        # RoI 分类 + 回归头
        self.roi_pool = nn.AdaptiveMaxPool2d((7, 7))
        self.fc = nn.Sequential(
            nn.Linear(backbone_out_channels * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.cls_score = nn.Linear(4096, num_classes + 1)  # +1 for background
        self.bbox_pred = nn.Linear(4096, (num_classes + 1) * 4)
    
    def forward(self, images, gt_boxes=None, gt_labels=None):
        """
        Args:
            images: (N, 3, H, W)
            gt_boxes: list of (M_i, 4) 真实边界框 (训练时)
            gt_labels: list of (M_i,) 真实标签 (训练时)
        Returns:
            dict with losses (training) or detections (inference)
        """
        # 骨干网络提取特征
        features = self.backbone(images)  # (N, 2048, H/32, W/32)
        
        # RPN 前向传播
        objectness, bbox_deltas = self.rpn(features)
        
        if self.training and gt_boxes is not None:
            # 训练模式: 计算 RPN 损失
            # 此处简化，实际实现需要锚框匹配、采样等
            rpn_cls_loss = torch.tensor(0.0).to(images.device)
            rpn_reg_loss = torch.tensor(0.0).to(images.device)
            
            return {
                'rpn_cls_loss': rpn_cls_loss,
                'rpn_reg_loss': rpn_reg_loss,
            }
        else:
            # 推理模式: 解码检测结果
            return {
                'objectness': objectness,
                'bbox_deltas': bbox_deltas,
            }
```

### 3.6 训练管道与数据增强

```python
class SegmentationDataset(Dataset):
    """语义分割数据集."""
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx]).convert('L')
        
        if self.transform:
            image, mask = self.transform(image, mask)
        
        return image, mask


class ComposeTransforms:
    """组合数据增强变换."""
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask


class RandomHorizontalFlip:
    """随机水平翻转."""
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, image, mask):
        if random.random() < self.p:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        return image, mask


class RandomRotation:
    """随机旋转."""
    def __init__(self, degrees=15):
        self.degrees = degrees
    
    def __call__(self, image, mask):
        angle = random.uniform(-self.degrees, self.degrees)
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle)
        return image, mask


class RandomResizedCrop:
    """随机缩放裁剪."""
    def __init__(self, size, scale=(0.5, 1.0)):
        self.size = size
        self.scale = scale
    
    def __call__(self, image, mask):
        # 对 image 和 mask 使用相同的裁剪参数
        i, j, h, w = transforms.RandomResizedCrop.get_params(
            image, scale=self.scale, ratio=(3/4, 4/3))
        image = TF.resized_crop(image, i, j, h, w, self.size, interpolation=Image.BILINEAR)
        mask = TF.resized_crop(mask, i, j, h, w, self.size, interpolation=Image.NEAREST)
        return image, mask


class ColorJitter:
    """随机颜色抖动."""
    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1):
        self.jitter = transforms.ColorJitter(brightness, contrast, saturation, hue)
    
    def __call__(self, image, mask):
        image = self.jitter(image)
        return image, mask


class GaussianNoise:
    """添加高斯噪声 (模拟传感器噪声)."""
    def __init__(self, std=0.05):
        self.std = std
    
    def __call__(self, image, mask):
        if isinstance(image, Image.Image):
            image = TF.to_tensor(image)
        noise = torch.randn_like(image) * self.std
        image = torch.clamp(image + noise, 0, 1)
        return image, mask


class ToTensor:
    """转换为张量."""
    def __call__(self, image, mask):
        image = TF.to_tensor(image)
        mask = torch.from_numpy(np.array(mask)).long()
        return image, mask


def get_training_transforms(input_size=(256, 256)):
    """获取训练数据增强管道."""
    return ComposeTransforms([
        RandomResizedCrop(input_size),
        RandomHorizontalFlip(p=0.5),
        RandomRotation(degrees=15),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        GaussianNoise(std=0.02),
        ToTensor(),
    ])


def get_validation_transforms(input_size=(256, 256)):
    """获取验证变换管道 (无数据增强)."""
    return ComposeTransforms([
        RandomResizedCrop(input_size),
        ToTensor(),
    ])


class DiceLoss(nn.Module):
    """
    Dice 损失 (用于分割任务).
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    Dice Loss = 1 - Dice
    """
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: (N, C, H, W) logits
            target: (N, H, W) 标签
        """
        pred = torch.softmax(pred, dim=1)
        
        # 将 target 转换为 one-hot
        num_classes = pred.shape[1]
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


def train_epoch(model, dataloader, optimizer, criterion, device):
    """训练一个 epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_idx, (images, masks) in enumerate(dataloader):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device, num_classes):
    """验证."""
    model.eval()
    total_loss = 0.0
    
    # 分割指标
    iou_per_class = torch.zeros(num_classes)
    pixel_count_per_class = torch.zeros(num_classes)
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            
            preds = outputs.argmax(dim=1)
            
            for c in range(num_classes):
                pred_c = (preds == c)
                target_c = (masks == c)
                intersection = (pred_c & target_c).sum().float()
                union = (pred_c | target_c).sum().float()
                if union > 0:
                    iou_per_class[c] += (intersection / union)
                    pixel_count_per_class[c] += 1
    
    # 计算 mIoU
    valid_classes = pixel_count_per_class > 0
    miou = iou_per_class[valid_classes].mean().item() if valid_classes.any() else 0.0
    
    return total_loss / len(dataloader), miou


def train_segmentation_model(model, train_loader, val_loader, num_epochs=50,
                              lr=1e-4, num_classes=2, device='cuda'):
    """
    完整的分割训练管道.
    
    使用组合损失: CrossEntropy + Dice
    """
    model = model.to(device)
    
    ce_criterion = nn.CrossEntropyLoss()
    dice_criterion = DiceLoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    best_miou = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_miou': []}
    
    for epoch in range(num_epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            loss = ce_criterion(outputs, masks) + dice_criterion(outputs, masks)
            loss.backward()
            
            # 梯度裁剪 (稳定训练)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        scheduler.step()
        
        # 验证
        val_loss, miou = validate(model, val_loader,
                                   lambda o, m: ce_criterion(o, m) + dice_criterion(o, m),
                                   device, num_classes)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_miou'].append(miou)
        
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), 'best_segmentation_model.pth')
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"mIoU: {miou:.4f}")
    
    print(f"Training complete. Best mIoU: {best_miou:.4f}")
    return model, history, best_miou
```

### 3.7 迁移学习演示

```python
class TransferLearningDemo:
    """
    迁移学习演示: 从 ImageNet 预训练的 ResNet 迁移到自定义机器人视觉任务.
    
    场景: 机器人抓取检测 — 将预训练的分类网络改造为抓取位姿回归网络.
    """
    def __init__(self, num_grasp_params=5, backbone='resnet50'):
        """
        Args:
            num_grasp_params: 抓取参数数量
                (x, y, theta, w, h) — 抓取中心、角度、宽度、高度
            backbone: 预训练骨干网络
        """
        # 加载预训练模型
        if backbone == 'resnet18':
            pretrained_model = models.resnet18(weights='IMAGENET1K_V1')
            feature_dim = 512
        elif backbone == 'resnet50':
            pretrained_model = models.resnet50(weights='IMAGENET1K_V1')
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # 移除最后的全连接层，保留特征提取器
        self.feature_extractor = nn.Sequential(
            *list(pretrained_model.children())[:-1]
        )
        
        # 新的任务头: 抓取参数回归
        self.grasp_head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_grasp_params),
        )
        
        self.feature_dim = feature_dim
    
    def freeze_backbone(self):
        """冻结特征提取器 (用作固定特征提取器)."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        print("Backbone frozen.")
    
    def unfreeze_backbone(self):
        """解冻特征提取器 (允许微调)."""
        for param in self.feature_extractor.parameters():
            param.requires_grad = True
        print("Backbone unfrozen.")
    
    def unfreeze_partial(self, num_layers_to_unfreeze=1):
        """
        部分解冻: 仅解冻最后几层.
        
        Args:
            num_layers_to_unfreeze: 解冻的层数 (从最后一层往前数)
        """
        self.freeze_backbone()
        # 对于 ResNet, layer4 是最后一个残差阶段
        for name, param in self.feature_extractor.named_parameters():
            if 'layer4' in name or 'layer3' in name:
                if num_layers_to_unfreeze >= 2 or 'layer4' in name:
                    param.requires_grad = True
        print(f"Partially unfrozen: last {num_layers_to_unfreeze} layer(s).")
    
    def forward(self, x):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        grasp_params = self.grasp_head(features)
        return grasp_params
    
    def get_parameter_groups(self, base_lr=1e-4):
        """
        获取不同学习率的参数组.
        
        特征提取器使用较小的学习率，新任务头使用较大的学习率.
        """
        return [
            {'params': self.feature_extractor.parameters(), 'lr': base_lr * 0.1},
            {'params': self.grasp_head.parameters(), 'lr': base_lr},
        ]


def transfer_learning_example():
    """
    演示迁移学习工作流程.
    
    1. 加载预训练 ResNet
    2. 第一阶段: 冻结骨干网络，仅训练任务头
    3. 第二阶段: 解冻骨干网络，全网络微调
    """
    print("=" * 60)
    print("Transfer Learning Demo for Robotics")
    print("=" * 60)
    
    # 创建模型
    model = TransferLearningDemo(num_grasp_params=5, backbone='resnet50')
    
    # 打印参数统计
    total_params = sum(p.numel() for p in model.feature_extractor.parameters())
    trainable_params = sum(p.numel() for p in model.feature_extractor.parameters() if p.requires_grad)
    print(f"Feature Extractor: {total_params:,} total, {trainable_params:,} trainable")
    
    head_params = sum(p.numel() for p in model.grasp_head.parameters())
    print(f"Grasp Head: {head_params:,} trainable")
    
    # 阶段 1: 仅训练任务头
    print("\n--- Stage 1: Train grasp head only ---")
    model.freeze_backbone()
    optimizer = optim.AdamW(model.grasp_head.parameters(), lr=1e-3)
    print(f"Optimizer: AdamW, lr=1e-3, params={head_params:,}")
    
    # 阶段 2: 全网络微调
    print("\n--- Stage 2: Fine-tune full network ---")
    model.unfreeze_backbone()
    param_groups = model.get_parameter_groups(base_lr=1e-5)
    optimizer = optim.AdamW(param_groups)
    print("Optimizer: AdamW with differential learning rates")
    print("  - Backbone: lr=1e-6")
    print("  - Grasp Head: lr=1e-5")
    
    print("\nTransfer learning setup complete!")
    return model


class GraspLoss(nn.Module):
    """
    抓取检测损失函数.
    
    组合损失: L2 用于位置和尺寸, 角度使用周期损失.
    """
    def __init__(self, pos_weight=1.0, angle_weight=0.5, size_weight=1.0):
        super().__init__()
        self.pos_weight = pos_weight
        self.angle_weight = angle_weight
        self.size_weight = size_weight
    
    def forward(self, pred, target):
        """
        Args:
            pred: (N, 5) [x, y, theta, w, h]
            target: (N, 5)
        """
        # 位置损失 (L2)
        pos_loss = F.mse_loss(pred[:, :2], target[:, :2])
        
        # 角度损失 (周期损失: 考虑角度的周期性)
        angle_diff = pred[:, 2] - target[:, 2]
        angle_loss = (1.0 - torch.cos(angle_diff)).mean()
        
        # 尺寸损失 (L2)
        size_loss = F.mse_loss(pred[:, 3:], target[:, 3:])
        
        total_loss = (self.pos_weight * pos_loss +
                      self.angle_weight * angle_loss +
                      self.size_weight * size_loss)
        
        return total_loss, {'pos_loss': pos_loss.item(),
                           'angle_loss': angle_loss.item(),
                           'size_loss': size_loss.item()}
```

### 3.8 CNN 特征图与感受野可视化

```python
class FeatureMapVisualizer:
    """
    CNN 特征图可视化工具.
    
    用于理解和调试 CNN 学到的特征表示.
    """
    def __init__(self, model):
        self.model = model
        self.activations = {}
        self.hooks = []
    
    def _get_activation(self, name):
        """创建钩子函数，保存指定层的激活值."""
        def hook(model, input, output):
            self.activations[name] = output.detach()
        return hook
    
    def register_hooks(self, layer_names):
        """为指定层注册前向钩子."""
        for name, module in self.model.named_modules():
            if name in layer_names:
                self.hooks.append(module.register_forward_hook(self._get_activation(name)))
    
    def remove_hooks(self):
        """移除所有钩子."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def visualize_feature_maps(self, image, layer_name, num_channels=16, figsize=(12, 8)):
        """
        可视化指定层的特征图.
        
        Args:
            image: 输入图像 (1, 3, H, W)
            layer_name: 要可视化的层名
            num_channels: 显示的特征图通道数
            figsize: 图像大小
        """
        self.model.eval()
        self.register_hooks([layer_name])
        
        with torch.no_grad():
            self.model(image)
        
        self.remove_hooks()
        
        if layer_name not in self.activations:
            print(f"Layer '{layer_name}' not found in activations.")
            return
        
        feature_maps = self.activations[layer_name][0]  # (C, H, W)
        num_channels = min(num_channels, feature_maps.shape[0])
        
        rows = int(math.ceil(num_channels / 8))
        cols = min(8, num_channels)
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if rows > 1 else ([axes] if cols == 1 else axes)
        
        for i in range(num_channels):
            ax = axes[i]
            fmap = feature_maps[i].cpu().numpy()
            fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
            ax.imshow(fmap, cmap='viridis')
            ax.axis('off')
            ax.set_title(f'Ch {i}')
        
        for i in range(num_channels, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Feature Maps: {layer_name} ({feature_maps.shape[0]} channels)')
        plt.tight_layout()
        plt.show()
    
    def compute_receptive_field(self, layer_configs):
        """
        计算每层的理论感受野.
        
        Args:
            layer_configs: list of (kernel_size, stride) tuples
        Returns:
            receptive_fields: list of calculated receptive fields
        """
        receptive_fields = [1]
        current_rf = 1
        current_stride = 1
        
        for k, s in layer_configs:
            current_rf = current_rf + (k - 1) * current_stride
            current_stride *= s
            receptive_fields.append(current_rf)
        
        return receptive_fields
    
    def plot_receptive_field(self, layer_configs):
        """绘制感受野随层数增长曲线."""
        rfs = self.compute_receptive_field(layer_configs)
        
        plt.figure(figsize=(10, 5))
        plt.plot(range(len(rfs)), rfs, 'b-o', linewidth=2, markersize=8)
        plt.xlabel('Layer Index', fontsize=12)
        plt.ylabel('Receptive Field Size (pixels)', fontsize=12)
        plt.title('Receptive Field Growth Through Network Layers', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return rfs


def visualize_resnet_receptive_field():
    """
    可视化 ResNet-34 的感受野增长.
    
    ResNet-34 的层配置:
        conv1: 7x7, stride=2
        maxpool: 3x3, stride=2
        layer1: 6 个 3x3 卷积, stride=1
        layer2: 8 个 3x3 卷积, stride=2 (第一个)
        layer3: 12 个 3x3 卷积, stride=2 (第一个)
        layer4: 6 个 3x3 卷积, stride=2 (第一个)
    """
    configs = [
        (7, 2),   # conv1
        (3, 2),   # maxpool
        (3, 1), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1),  # layer1
        (3, 2), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1),  # layer2
        (3, 2), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1),
        (3, 1), (3, 1), (3, 1), (3, 1),  # layer3
        (3, 2), (3, 1), (3, 1), (3, 1), (3, 1), (3, 1),  # layer4
    ]
    
    vis = FeatureMapVisualizer(None)
    rfs = vis.plot_receptive_field(configs)
    print(f"Final receptive field: {rfs[-1]} pixels")
    return rfs


class GuidedBackprop:
    """
    Guided Backpropagation: 可视化哪些输入像素对特定神经元激活最重要.
    
    原理: 结合标准反向传播和 DeconvNet，仅反向传播正梯度通过 ReLU 层.
    """
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.hooks = []
    
    def _save_gradient(self, grad):
        self.gradients = grad
    
    def _relu_hook(self, module, grad_input, grad_output):
        """ReLU 的梯度钩子: 仅传递正梯度."""
        return (F.relu(grad_input[0]),)
    
    def register_hooks(self):
        """注册钩子."""
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                self.hooks.append(module.register_backward_hook(self._relu_hook))
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def generate(self, input_image, target_class=None):
        """
        生成 Guided Backprop 可视化.
        
        Args:
            input_image: 输入图像, requires_grad=True
            target_class: 目标类别索引 (None 表示使用最大激活的类别)
        Returns:
            guided_grad: 引导反向传播梯度图
        """
        self.register_hooks()
        
        input_image.requires_grad = True
        input_image.grad = None
        
        output = self.model(input_image)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # 创建 one-hot 目标
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        
        # 反向传播
        output.backward(gradient=one_hot)
        
        self.remove_hooks()
        
        guided_grad = input_image.grad[0].cpu().numpy()
        return guided_grad
```

### 3.9 实时分割演示

```python
class RealTimeSegmentationDemo:
    """
    实时语义分割演示.
    
    使用轻量级 U-Net 或 MobileNetV3 骨干网络实现实时分割.
    适合机器人嵌入式平台 (如 NVIDIA Jetson).
    """
    def __init__(self, model, input_size=(256, 256), num_classes=2):
        self.model = model
        self.input_size = input_size
        self.num_classes = num_classes
        self.device = next(model.parameters()).device
        
        # 颜色映射 (用于可视化)
        self.color_map = self._generate_color_map(num_classes)
    
    def _generate_color_map(self, num_classes):
        """为每个类别生成独特的颜色."""
        np.random.seed(42)
        colors = np.random.randint(0, 255, (num_classes, 3))
        # 背景为黑色
        colors[0] = [0, 0, 0]
        return colors
    
    def preprocess(self, image):
        """预处理输入图像."""
        # 调整大小
        image = image.resize(self.input_size, Image.BILINEAR)
        # 转换为张量并归一化
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor,
                                    mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
        return image_tensor.unsqueeze(0)
    
    def predict(self, image_tensor):
        """预测分割掩码."""
        self.model.eval()
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            logits = self.model(image_tensor)
            pred = logits.argmax(dim=1)[0]  # (H, W)
        return pred.cpu().numpy()
    
    def overlay_segmentation(self, image, mask, alpha=0.5):
        """将分割掩码叠加到原始图像上."""
        image = np.array(image.resize(self.input_size, Image.BILINEAR))
        colored_mask = self.color_map[mask]
        overlay = (image * (1 - alpha) + colored_mask * alpha).astype(np.uint8)
        return overlay
    
    def benchmark_fps(self, num_iterations=100):
        """测量推理速度 (FPS)."""
        dummy_input = torch.randn(1, 3, *self.input_size).to(self.device)
        
        # 预热
        for _ in range(10):
            with torch.no_grad():
                self.model(dummy_input)
        
        # 计时
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        start = torch.cuda.Event(enable_timing=True) if self.device.type == 'cuda' else None
        end = torch.cuda.Event(enable_timing=True) if self.device.type == 'cuda' else None
        
        if start is not None:
            start.record()
        
        import time
        t0 = time.perf_counter()
        for _ in range(num_iterations):
            with torch.no_grad():
                self.model(dummy_input)
        
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        
        elapsed = t1 - t0
        fps = num_iterations / elapsed
        
        return fps, elapsed


class LightweightSegmentationModel(nn.Module):
    """
    轻量级分割模型 (适合实时应用).
    
    使用深度可分离卷积 (Depthwise Separable Convolution) 减少计算量.
    """
    def __init__(self, num_classes=2):
        super().__init__()
        
        # 编码器: 使用深度可分离卷积
        def conv_dw(in_c, out_c, stride=1):
            return nn.Sequential(
                # 深度卷积 (Depthwise)
                nn.Conv2d(in_c, in_c, 3, stride, 1, groups=in_c, bias=False),
                nn.BatchNorm2d(in_c),
                nn.ReLU(inplace=True),
                # 逐点卷积 (Pointwise)
                nn.Conv2d(in_c, out_c, 1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )
        
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.enc2 = conv_dw(32, 64, stride=2)
        self.enc3 = conv_dw(64, 128, stride=2)
        self.enc4 = conv_dw(128, 256, stride=2)
        
        # 解码器
        self.dec4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.dec3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 64, 3, padding=1, bias=False),  # 128 + 128 = 256
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 32, 3, padding=1, bias=False),  # 64 + 64 = 128
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=False),  # 32 + 32 = 64
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        self.out = nn.Conv2d(32, num_classes, 1)
    
    def forward(self, x):
        # 编码器
        e1 = self.enc1(x)    # H/2,  32
        e2 = self.enc2(e1)   # H/4,  64
        e3 = self.enc3(e2)   # H/8,  128
        e4 = self.enc4(e3)   # H/16, 256
        
        # 解码器 + 跳跃连接
        d4 = self.dec4(e4)                    # H/8, 128
        d4 = torch.cat([d4, e3], dim=1)       # H/8, 256
        
        d3 = self.dec3(d4)                    # H/4, 64
        d3 = torch.cat([d3, e2], dim=1)       # H/4, 128
        
        d2 = self.dec2(d3)                    # H/2, 32
        d2 = torch.cat([d2, e1], dim=1)       # H/2, 64
        
        d1 = self.dec1(d2)                    # H, 32
        
        return self.out(d1)


def demo_segmentation_pipeline():
    """
    演示完整的分割管道.
    
    包含:
        1. 数据加载与增强
        2. 模型创建
        3. 训练
        4. 实时推理
    """
    print("=" * 60)
    print("Real-Time Segmentation Demo")
    print("=" * 60)
    
    # 创建轻量级模型
    model = LightweightSegmentationModel(num_classes=2)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # 计算 FLOPs (近似)
    input_size = (256, 256)
    print(f"Input size: {input_size}")
    
    # 创建演示器
    demo = RealTimeSegmentationDemo(model, input_size, num_classes=2)
    
    # 性能基准测试
    if torch.cuda.is_available():
        model = model.cuda()
        fps, elapsed = demo.benchmark_fps(100)
        print(f"FPS: {fps:.1f}")
        print(f"Latency: {1000/fps:.1f} ms")
    
    return model, demo
```

---

## 四、核心 Takeaway 与延伸阅读 (Key Takeaways & Further Reading)

### 4.1 核心 Takeaway

1. **CNN 的核心优势在于端到端学习**: 从原始像素直接学习到任务输出，不需要手工特征设计。卷积层提供平移等变性，池化层提供局部不变性，层次化结构学习从简单到复杂的特征表示。

2. **残差连接解决了深层网络的退化问题**: 通过恒等映射的捷径 (shortcut)，梯度可以直接传播到浅层，使得训练 100+ 层的网络成为可能。残差学习 $$\mathcal{F}(x) = H(x) - x$$ 比直接学习 $$H(x)$$ 更容易优化。

3. **批归一化是训练深层 CNN 的必备技术**: 通过归一化每层的输入分布，批归一化加速收敛、允许更大的学习率、减少对初始化的敏感性，并具有轻微的正则化效果。

4. **目标检测的两种范式**: 两阶段检测器 (Faster R-CNN) 精度更高但速度较慢，适合离线感知；单阶段检测器 (YOLO) 速度快但精度略低，适合机器人实时应用。RPN 是两阶段检测器中的关键创新，实现了端到端的区域提议。

5. **U-Net 是分割任务的黄金标准**: 对称的编码器-解码器结构结合丰富的跳跃连接，在保留空间细节的同时获取语义信息。在机器人学中，U-Net 广泛用于语义分割、抓取检测、场景理解等任务。

6. **迁移学习是机器人视觉的实用策略**: 在机器人数据稀缺的情况下，使用 ImageNet 预训练权重初始化网络，然后根据目标任务进行微调，可以显著提升性能。分阶段微调 (先训练任务头，再微调骨干网络) 是最佳实践。

7. **数据增强是提高泛化能力的关键**: 几何变换 (裁剪、翻转、旋转) 和光度变换 (亮度、对比度、噪声) 是标准做法。在机器人学中，域随机化 (domain randomization) 和遮挡增强 (cutout) 对 sim-to-real 迁移尤为重要。

### 4.2 延伸阅读

#### 基础文献

| 论文 | 年份 | 核心贡献 |
|------|------|---------|
| LeCun et al., "Gradient-Based Learning Applied to Document Recognition" | 1998 | LeNet-5, CNN 的奠基性工作 |
| Krizhevsky et al., "ImageNet Classification with Deep Convolutional Neural Networks" | 2012 | AlexNet, 深度学习时代的开端 |
| Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition" | 2014 | VGG, 统一使用 3x3 卷积 |
| He et al., "Deep Residual Learning for Image Recognition" | 2015 | ResNet, 残差连接 |
| Ioffe & Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift" | 2015 | 批归一化 |

#### 目标检测

| 论文 | 年份 | 核心贡献 |
|------|------|---------|
| Girshick et al., "Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation" | 2014 | R-CNN |
| Girshick, "Fast R-CNN" | 2015 | RoI Pooling, 多任务损失 |
| Ren et al., "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks" | 2015 | RPN, 端到端检测 |
| He et al., "Mask R-CNN" | 2017 | RoIAlign, 实例分割 |
| Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection" | 2016 | YOLO, 单阶段检测 |
| Liu et al., "SSD: Single Shot MultiBox Detector" | 2016 | SSD, 多尺度检测 |

#### 语义分割

| 论文 | 年份 | 核心贡献 |
|------|------|---------|
| Long et al., "Fully Convolutional Networks for Semantic Segmentation" | 2015 | FCN, 全卷积分割 |
| Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" | 2015 | U-Net, 对称编码器-解码器 |
| Chen et al., "DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs" | 2017 | 空洞卷积, ASPP |

#### 机器人学中的 CNN 应用

| 论文 | 年份 | 核心贡献 |
|------|------|---------|
| Levine et al., "Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection" | 2016 | 机器人抓取中的 CNN |
| Mahler et al., "Dex-Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic Point Clouds and Analytic Grasp Metrics" | 2017 | 抓取规划 |
| Tobin et al., "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World" | 2017 | 域随机化 |
| Sundermeyer et al., "Implicit 3D Orientation Learning for 6D Object Pose Estimation from RGB Images" | 2018 | 位姿估计 |
| Xiang et al., "PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes" | 2018 | PoseCNN |

---

## 五、练习与思考 (Exercises & Reflections)

### 5.1 理论练习

1. **卷积输出尺寸计算**: 给定输入尺寸 $$H_{in}=224, W_{in}=224, C_{in}=3$$，计算经过以下层的输出尺寸:
   (a) Conv2d(3, 64, k=7, s=2, p=3)
   (b) MaxPool2d(k=3, s=2, p=1)
   (c) Conv2d(64, 128, k=3, s=1, p=1)
   验证你的计算结果与 PyTorch 的实际输出一致。

2. **感受野递推公式证明**: 证明感受野的递推公式 $$RF_l = RF_{l-1} + (k_l - 1) \times \prod_{i=1}^{l-1} S_i$$。提示: 考虑单个输出像素在每层输入中对应的区域。

3. **卷积反向传播推导**: 对于单通道卷积 $$Y = X * W$$ (无 padding, stride=1)，手动推导 $$\frac{\partial \mathcal{L}}{\partial X}$$ 和 $$\frac{\partial \mathcal{L}}{\partial W}$$。验证 $$\frac{\partial \mathcal{L}}{\partial X}$$ 等价于 $$\frac{\partial \mathcal{L}}{\partial Y}$$ 与翻转卷积核的卷积。

4. **批归一化梯度推导**: 完整推导批归一化中 $$\frac{\partial \mathcal{L}}{\partial x_i}$$ 的表达式。验证在 $$\gamma=1, \beta=0$$ 时，$$\sum_i \frac{\partial \mathcal{L}}{\partial x_i} = 0$$。

5. **残差连接的梯度流动**: 对于残差块 $$y = F(x) + x$$，证明 $$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial F}{\partial x} + \frac{\partial \mathcal{L}}{\partial y}$$。解释为什么这一性质使得即使 $$\frac{\partial F}{\partial x}$$ 非常小，梯度也不会消失。

6. **锚框匹配策略**: 在 Faster R-CNN 中，为什么使用 IoU 阈值 0.7 和 0.3 来分配正负样本锚框？如果阈值设置得太高或太低会有什么后果？

7. **RoIAlign vs RoIPooling**: 解释 RoIPooling 的量化误差如何产生，并推导 RoIAlign 中双线性插值的梯度公式。

8. **空洞卷积的有效感受野**: 对于空洞率 $$r=6$$ 的 3x3 空洞卷积，计算其有效感受野。证明空洞卷积等效于在卷积核权重之间插入 $$r-1$$ 个零值。

9. **Dice 损失 vs 交叉熵**: 对于类别不平衡的分割任务 (如小目标分割)，比较 Dice 损失和交叉熵损失的优缺点。推导 Dice 系数对网络输出的梯度。

10. **YOLO 损失函数分析**: YOLO 损失函数中使用 $$\sqrt{w}$$ 和 $$\sqrt{h}$$ 而不是直接使用 $$w$$ 和 $$h$$。解释这种设计的动机，并推导相应的梯度形式。

### 5.2 编程练习

1. **从零实现 CNN**: 使用本章提供的 `Conv2dFromScratch` 等组件，构建一个简化的 LeNet-5，在 MNIST 上训练并达到 98%+ 的准确率。

2. **ResNet 对比实验**: 分别训练 ResNet-18、ResNet-34 和 ResNet-50 在 CIFAR-10 上，比较它们的训练曲线、最终精度和参数量。分析深度对性能的影响。

3. **批归一化消融实验**: 在 ResNet-18 上做消融实验，比较有无批归一化对训练收敛速度、最终精度和梯度范数的影响。绘制训练曲线。

4. **U-Net 分割项目**: 使用 U-Net 在自定义数据集上训练语义分割模型。完整实现数据加载、增强、训练、验证和可视化管道。计算并报告 mIoU 和 Dice 系数。

5. **目标检测实现**: 使用 Faster R-CNN 或 YOLO 在 Pascal VOC 或 COCO 的子集上训练目标检测器。实现 mAP 评估，并可视化检测结果。

6. **迁移学习实验**: 比较三种迁移学习策略 (冻结特征提取器、部分微调、全网络微调) 在小数据集上的表现。分析不同策略的优缺点和适用场景。

7. **特征图可视化**: 使用本章提供的 `FeatureMapVisualizer`，可视化不同层 (浅层、中层、深层) 的特征图。分析 CNN 学到的层次化特征表示。

8. **实时分割系统**: 使用 `LightweightSegmentationModel` 构建一个实时分割演示系统。测量在不同硬件 (CPU, GPU, Jetson) 上的推理速度，并分析瓶颈。

### 5.3 思考题

1. 在机器人学中，CNN 的平移等变性 (translation equivariance) 是优势还是劣势？考虑物体可能出现在图像中的任何位置，但也需要考虑视角变化和遮挡。

2. 为什么在 ImageNet 上预训练的 CNN 能够迁移到机器人视觉任务？讨论哪些特征是通用的，哪些是任务特定的。

3. 比较两阶段检测器和单阶段检测器在机器人学应用中的适用场景。在什么情况下你会选择 Faster R-CNN 而不是 YOLO，反之亦然？

4. 域随机化 (domain randomization) 是解决 sim-to-real 差距的有效方法，但它的局限性是什么？在什么情况下域随机化会失效？

5. 讨论 CNN 在 3D 视觉中的扩展。2D CNN 如何适应 3D 数据 (点云、体素)？3D 卷积的计算复杂度如何随分辨率增长？

6. 自监督学习 (self-supervised learning) 在减少对标注数据依赖方面显示出了巨大潜力。讨论如何将对比学习 (contrastive learning) 等自监督方法应用于机器人视觉任务。

7. 在实时机器人感知中，如何在精度和速度之间权衡？讨论模型压缩、量化和知识蒸馏等技术在机器人学中的应用。

8. 考虑一个机器人抓取场景: 需要从 RGB-D 图像中检测可抓取物体并规划抓取位姿。设计一个端到端的深度学习管道，并说明每个模块的设计选择。


---

<!-- chapter-nav -->
<div style="display:flex; justify-content:space-between; align-items:center; padding:1em 0;">
  <div><a href="ch06_位姿估计与图像处理.md">← 第六章: 位姿估计与图像处理</a></div>
  <div><a href="index.md">↑ 目录</a></div>
  <div><a href="ch08_基于学习的3D视觉.md">第八章: 基于学习的3D视觉 →</a></div>
</div>