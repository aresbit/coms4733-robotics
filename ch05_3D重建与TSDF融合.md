# 第五章: 3D重建与TSDF融合 (3D Reconstruction & TSDF Fusion)
> 原课程: COMS 4733 Computational Aspects of Robotics, Columbia University, Spring 2023
> 主讲: Shuran Song
> 本章基于 Lecture 3: 3D reconstruction (TSDF fusion)

## 一、本章概要 (Overview)

3D重建 (3D reconstruction) 是机器人感知的核心任务之一: 从传感器数据中恢复场景或物体的三维几何结构。对于机器人来说，拥有环境的三维模型是规划 (planning)、导航 (navigation) 和操作 (manipulation) 的前提。本章首先介绍常见的3D表示方法——点云 (point cloud)、体素网格 (voxel grid)、网格 (mesh) 和隐式表面 (implicit surface)——然后深入讲解截断符号距离函数 (TSDF, Truncated Signed Distance Function) 融合算法，这是实时稠密3D重建的里程碑式工作。

本章的核心逻辑链是:

1. 单一深度图 (depth map) 包含噪声和遮挡，直接融合多帧深度图可以得到更完整、更精确的3D模型
2. TSDF 是一种紧凑的隐式表面表示，通过加权平均实现增量式融合
3. KinectFusion (Newcombe et al., 2011) 首次将 TSDF 融合与 GPU 并行结合，实现了消费级深度传感器的实时3D重建
4. 后续方法通过体素哈希 (voxel hashing)、占用网络 (occupancy networks)、NeRF 等方式，不断突破重建精度和可扩展性的边界

**学习目标:**

- 理解点云、体素网格、网格、隐式表面四种3D表示及其优缺点
- 掌握 SDF 和 TSDF 的数学定义与计算
- 掌握 TSDF 体积融合 (volumetric fusion) 的核心算法
- 理解从 TSDF 体积中提取网格的 Marching Cubes 算法
- 能够用 PyTorch 实现基本的 TSDF 融合流水线
- 了解 NeRF 等现代方法如何从 TSDF 框架演进而来

---

## 二、核心概念与数学基础 (Core Concepts & Math)

### 2.1 3D表示的四种范式 (Four Paradigms of 3D Representation)

在计算机图形学与计算机视觉中，3D几何的表示方法可以分为四大类。每种表示方式在空间效率、精度、可微分性和拓扑灵活性方面各有取舍。

#### 2.1.1 点云 (Point Cloud)

点云是最原始的3D数据形式，由一组无序的三维点组成:

$$\mathcal{P} = \{\mathbf{p}_i \in \mathbb{R}^3 \mid i = 1, \ldots, N\}$$

其中每个点 $$\mathbf{p}_i = (x_i, y_i, z_i)$$ 是空间中的一个坐标。深度传感器 (depth sensor) 和激光雷达 (LiDAR) 直接输出点云数据。

**优点:** 数据获取直接，无需预处理；存储紧凑；可以表示任意拓扑。

**缺点:** 无法直接表示表面连续性；点与点之间没有拓扑关系；缺失区域难以推断；渲染需要额外步骤 (如点渲染 splatting)。

#### 2.1.2 体素网格 (Voxel Grid)

体素网格将三维空间离散化为规则的立方体单元:

$$\mathcal{V} = \{v_{ijk} \in \mathbb{R} \mid i=0,\ldots,W-1; j=0,\ldots,H-1; k=0,\ldots,D-1\}$$

其中每个体素 $$v_{ijk}$$ 存储该位置的值 (例如占用概率、SDF 值、颜色等)。

**优点:** 结构规则，适合卷积操作 (3D CNN)；表示定长，容易批处理。

**缺点:** 内存复杂度为 $$O(N^3)$$，分辨率受限 (通常 $$256^3$$ 已是极限)；大部分体素是空的 (稀疏性差)。

#### 2.1.3 网格 (Mesh)

网格由顶点 (vertices) 和面 (faces) 组成:

$$\mathcal{M} = (\mathcal{V}, \mathcal{F}), \quad \mathcal{V} = \{\mathbf{v}_i \in \mathbb{R}^3\}, \quad \mathcal{F} = \{(i_1, i_2, i_3)\}$$

每个面是一个三角形，由三个顶点索引定义。

**优点:** 紧凑表示表面；适合渲染和物理仿真；拓扑信息明确。

**缺点:** 拓扑固定，难以处理拓扑变化；从点云生成网格是一个不适定问题 (ill-posed problem)。

#### 2.1.4 隐式表面 (Implicit Surface)

隐式表面用一个标量函数来定义表面:

$$\mathcal{S} = \{\mathbf{x} \in \mathbb{R}^3 \mid f(\mathbf{x}) = 0\}$$

其中 $$f: \mathbb{R}^3 \to \mathbb{R}$$ 是某种标量场。最常见的例子是符号距离函数 (SDF) 和占用函数。

**优点:** 可以表示任意拓扑；连续且可微；表面是函数的零水平集 (zero level set)，数学性质良好。

**缺点:** 查询需要函数求值 (可能代价较高)；从函数中提取显式表面需要额外步骤 (如 Marching Cubes 或 ray marching)。

**四种表示总结:**

| 表示方式 | 内存复杂度 | 可微分 | 拓扑灵活性 | 渲染效率 |
|----------|-----------|--------|-----------|---------|
| 点云 (Point Cloud) | $$O(N)$$ | 是 | 高 | 低 |
| 体素网格 (Voxel Grid) | $$O(N^3)$$ | 是 | 中 | 中 |
| 网格 (Mesh) | $$O(N)$$ | 较难 | 低 | 高 |
| 隐式表面 (Implicit) | $$O(N^3)$$ 或 $$O(1)$$ (神经网络) | 是 | 高 | 中 |

### 2.2 符号距离函数 (Signed Distance Function, SDF)

#### 2.2.1 定义

符号距离函数 (SDF) 是本章最重要的数学工具。给定一个闭合表面 $$\mathcal{S} \subset \mathbb{R}^3$$，SDF 定义为:

$$d(\mathbf{x}) = \text{signed\_distance}(\mathbf{x}, \mathcal{S})$$

其中:

$$d(\mathbf{x}) = \begin{cases} +\| \mathbf{x} - \mathbf{x}_{\text{proj}} \|_2 & \text{if } \mathbf{x} \text{ is outside } \mathcal{S} \\ 0 & \text{if } \mathbf{x} \in \mathcal{S} \\ -\| \mathbf{x} - \mathbf{x}_{\text{proj}} \|_2 & \text{if } \mathbf{x} \text{ is inside } \mathcal{S} \end{cases}$$

这里 $$\mathbf{x}_{\text{proj}}$$ 是 $$\mathbf{x}$$ 在表面 $$\mathcal{S}$$ 上的最近点投影。符号约定 (sign convention) 为: 外部为正，内部为负。零水平集 $$\{\mathbf{x} \mid d(\mathbf{x}) = 0\}$$ 恰好是表面 $$\mathcal{S}$$。

#### 2.2.2 SDF 的基本性质

**性质 1: Eikonal 方程**。对于任意点 $$\mathbf{x}$$，SDF 的梯度满足:

$$\lVert \nabla d(\mathbf{x}) \rVert_2 = 1$$

这意味着 SDF 是一个 Lipschitz 常数为 1 的函数，其梯度方向指向表面的最近点。

**性质 2: 最近点查询**。给定空间中一点 $$\mathbf{x}$$，它在表面上的最近点可以通过下式得到:

$$\mathbf{x}_{\text{proj}} = \mathbf{x} - d(\mathbf{x}) \cdot \nabla d(\mathbf{x})$$

**性质 3: 法向量 (Normal Vector)**。表面在 $$\mathbf{x}$$ 处的法向量 (指向外部) 为:

$$\mathbf{n}(\mathbf{x}) = \nabla d(\mathbf{x})$$

#### 2.2.3 点到点云的 SDF 计算

实际中，我们通常没有解析的表面公式，而是有一个点云 $$\mathcal{P} = \{\mathbf{p}_i\}$$。此时，点 $$\mathbf{x}$$ 到点云的近似 SDF 可以定义为:

$$d(\mathbf{x}) \approx \text{signed\_distance}(\mathbf{x}, \mathcal{P}) = \pm \min_{\mathbf{p}_i \in \mathcal{P}} \lVert \mathbf{x} - \mathbf{p}_i \rVert_2$$

符号的确定需要法向量信息: 如果法向量 $$\mathbf{n}_i$$ 可用，则:

$$\text{sign}(\mathbf{x}) = \text{sign}\big((\mathbf{x} - \mathbf{p}_{\text{nearest}}) \cdot \mathbf{n}_{\text{nearest}}\big)$$

### 2.3 截断符号距离函数 (Truncated SDF, TSDF)

#### 2.3.1 为什么要截断？

在全 SDF 中，距离函数在整个空间中定义，但我们只关心表面附近的区域。对于远离表面的点，距离值对重建没有贡献，反而浪费存储和计算。TSDF 通过截断来解决这个问题:

$$d_{\text{trunc}}(\mathbf{x}) = \begin{cases} d(\mathbf{x}) & \text{if } \lvert d(\mathbf{x}) \rvert \leq \mu \\ \text{undefined (or } \mu \text{)} & \text{otherwise} \end{cases}$$

其中 $$\mu$$ 是截断距离 (truncation distance)，通常取体素边长的 2-4 倍。

#### 2.3.2 TSDF 的规范形式

在实现中，TSDF 通常规范化为 $$[-1, 1]$$ 区间:

$$\text{tsdf}(\mathbf{x}) = \frac{\min(\max(d(\mathbf{x}), -\mu), \mu)}{\mu}$$

这样，$$\text{tsdf}(\mathbf{x}) = 0$$ 表示在表面上，$$\text{tsdf}(\mathbf{x}) = 1$$ 表示在自由空间 (远离表面)，$$\text{tsdf}(\mathbf{x}) = -1$$ 表示在物体内部深处。

#### 2.3.3 投影 TSDF (Projective TSDF)

对于深度传感器 (depth sensor)，我们得到的是深度图 (depth map)，而不是直接的点云。投影 TSDF 利用针孔相机模型 (pinhole camera model) 将深度值直接投影到 TSDF 体积中。

给定一个像素坐标 $$(u, v)$$ 及其深度值 $$D(u, v)$$，该像素对应的3D点为:

$$\mathbf{p} = D(u, v) \cdot \mathbf{K}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

其中 $$\mathbf{K} \in \mathbb{R}^{3 \times 3}$$ 是相机内参 (camera intrinsic) 矩阵。

对于 TSDF 体积中的一个体素 $$\mathbf{v} \in \mathbb{R}^3$$ (在世界坐标系中)，我们首先将其变换到相机坐标系:

$$\mathbf{v}_{\text{cam}} = \mathbf{T}_{\text{wc}} \cdot \begin{bmatrix} \mathbf{v} \\ 1 \end{bmatrix}$$

其中 $$\mathbf{T}_{\text{wc}} \in SE(3)$$ 是将世界坐标变换到相机坐标的变换矩阵 (transformation matrix)。

然后，计算该体素在深度图中的投影像素坐标:

$$\tilde{\mathbf{p}} = \mathbf{K} \cdot \mathbf{v}_{\text{cam}}, \quad u = \frac{\tilde{p}_x}{\tilde{p}_z}, \quad v = \frac{\tilde{p}_y}{\tilde{p}_z}$$

该体素的投影 TSDF 值为:

$$d_{\text{proj}}(\mathbf{v}) = D(u, v) - \tilde{p}_z$$

即该体素在相机光轴方向上的符号距离。最后对其进行截断:

$$\text{tsdf}(\mathbf{v}) = \text{clamp}\left(\frac{d_{\text{proj}}(\mathbf{v})}{\mu}, -1, 1\right)$$

### 2.4 体积融合 (Volumetric Fusion)

#### 2.4.1 核心思想

TSDF 的核心优势在于: 来自不同视角的 TSDF 测量可以通过加权平均直接融合。这是增量式重建的基础。

假设我们有 $$N$$ 帧深度图，每帧给出一个 TSDF 测量 $$d_i(\mathbf{v})$$ 和一个权重 $$w_i(\mathbf{v})$$。融合后的 TSDF 为:

$$D(\mathbf{v}) = \frac{\sum_{i=1}^{N} w_i(\mathbf{v}) \cdot d_i(\mathbf{v})}{\sum_{i=1}^{N} w_i(\mathbf{v})}$$

权重 $$W(\mathbf{v}) = \sum_{i=1}^{N} w_i(\mathbf{v})$$ 也累加存储。

#### 2.4.2 增量更新

实际中，我们不需要存储所有历史帧。增量更新公式为:

$$D_{k}(\mathbf{v}) = \frac{W_{k-1}(\mathbf{v}) \cdot D_{k-1}(\mathbf{v}) + w_k(\mathbf{v}) \cdot d_k(\mathbf{v})}{W_{k-1}(\mathbf{v}) + w_k(\mathbf{v})}$$

$$W_k(\mathbf{v}) = W_{k-1}(\mathbf{v}) + w_k(\mathbf{v})$$

其中下标 $$k$$ 表示第 $$k$$ 帧，$$D_{k-1}$$ 和 $$W_{k-1}$$ 是此前累积的 TSDF 值和权重。

#### 2.4.3 权重设计

权重 $$w_i(\mathbf{v})$$ 的设计对融合质量有重要影响。常见的权重策略:

1. **均匀权重:** $$w_i(\mathbf{v}) = 1$$。简单但忽略测量质量差异。
2. **角度权重:** $$w_i(\mathbf{v}) = \cos(\theta)$$，其中 $$\theta$$ 是视线方向与表面法向量的夹角。正对表面的测量更可靠。
3. **距离权重:** $$w_i(\mathbf{v}) = \frac{1}{z^2}$$，其中 $$z$$ 是深度值。近处测量更可靠。
4. **边界权重:** 在深度图边缘处降低权重，因为这些区域噪声较大。

### 2.5 KinectFusion 算法详解 (Newcombe et al., 2011)

KinectFusion 是 2011 年由 Newcombe 等人提出的里程碑式算法，首次实现了使用消费级深度传感器 (Microsoft Kinect) 进行实时稠密3D重建。它由四个核心步骤组成。

#### 2.5.1 步骤 1: 深度图转换 (Depth Map Conversion)

将原始深度图转换为当前帧的顶点图 (vertex map) 和法向量图 (normal map):

$$\mathbf{V}_k(u, v) = D_k(u, v) \cdot \mathbf{K}^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

法向量通过顶点图的局部差分计算:

$$\mathbf{N}_k(u, v) = \frac{(\mathbf{V}_k(u+1, v) - \mathbf{V}_k(u, v)) \times (\mathbf{V}_k(u, v+1) - \mathbf{V}_k(u, v))}{\lVert \cdots \rVert_2}$$

#### 2.5.2 步骤 2: 相机追踪 (Camera Tracking)

使用 ICP (Iterative Closest Point) 算法估计当前帧相对于全局模型的相机位姿 (pose)。KinectFusion 使用投影数据关联 (projective data association) 来加速对应点搜索。

具体地，给定上一帧的位姿估计 $$\mathbf{T}_{k-1}$$，将全局模型的 TSDF 体积渲染出深度图和法向量图 (通过 raycasting)，然后与当前帧的深度图进行点到面的 ICP (point-to-plane ICP):

$$E(\mathbf{T}) = \sum_{(u,v) \in \Omega} \lVert (\mathbf{T} \cdot \mathbf{V}_k(u, v) - \hat{\mathbf{V}}_{k-1}(\hat{u}, \hat{v})) \cdot \hat{\mathbf{N}}_{k-1}(\hat{u}, \hat{v}) \rVert^2$$

其中 $$\hat{\mathbf{V}}_{k-1}$$ 和 $$\hat{\mathbf{N}}_{k-1}$$ 是从全局模型渲染出的顶点图和法向量图，$$(\hat{u}, \hat{v})$$ 是投影对应点。

#### 2.5.3 步骤 3: 体积融合 (Volumetric Integration)

将当前帧的深度测量融合到全局 TSDF 体积中。对于体积中的每个体素:

$$D(\mathbf{v}) \leftarrow \frac{W(\mathbf{v}) D(\mathbf{v}) + w(\mathbf{v}) d(\mathbf{v})}{W(\mathbf{v}) + w(\mathbf{v})}$$

$$W(\mathbf{v}) \leftarrow W(\mathbf{v}) + w(\mathbf{v})$$

#### 2.5.4 步骤 4: 表面渲染 (Surface Rendering)

使用 raycasting 从 TSDF 体积中渲染出表面，用于可视化 (给用户反馈) 和下一帧的 ICP 追踪。

### 2.6 Raycasting: 从 TSDF 体积渲染表面

给定一个 TSDF 体积，我们可以通过 raycasting 来渲染其表面。对于每条光线 (ray):

$$\mathbf{r}(t) = \mathbf{o} + t \cdot \mathbf{d}, \quad t \geq 0$$

其中 $$\mathbf{o}$$ 是光线原点 (相机光心)，$$\mathbf{d}$$ 是光线方向。

Raycasting 算法: 沿光线前进，寻找 TSDF 值的零交叉点 (zero-crossing)，即从正到负的转变点。在零交叉处进行线性插值:

$$t^* = t_{+} - \frac{\text{tsdf}(t_{+})}{\text{tsdf}(t_{+}) - \text{tsdf}(t_{-})} \cdot (t_{+} - t_{-})$$

其中 $$t_{-}$$ 是最后一个正 TSDF 值的位置，$$t_{+}$$ 是第一个负 TSDF 值的位置。交点处的法向量通过对 TSDF 的数值梯度计算:

$$\mathbf{n} = \frac{\nabla \text{tsdf}(\mathbf{x})}{\lVert \nabla \text{tsdf}(\mathbf{x}) \rVert_2}$$

### 2.7 Marching Cubes 算法

Marching Cubes (Lorensen & Cline, 1987) 是从标量体积场中提取等值面 (isosurface) 的经典算法。在 TSDF 重建中，我们在 $$f(\mathbf{x}) = 0$$ 处提取表面。

#### 2.7.1 算法步骤

1. **遍历所有体素单元:** 每个单元由 8 个相邻体素顶点组成
2. **确定单元配置:** 根据 8 个顶点的符号 (正/负) 生成一个 8 位索引 (0-255)，共 256 种可能配置
3. **查表获取三角形:** 使用预定义的查找表 (lookup table) 确定该配置对应的三角形顶点
4. **线性插值:** 对于每条与等值面相交的边，线性插值确定交点的精确位置:

$$\mathbf{x}_{\text{vertex}} = \mathbf{x}_a + \frac{f(\mathbf{x}_a)}{f(\mathbf{x}_a) - f(\mathbf{x}_b)} \cdot (\mathbf{x}_b - \mathbf{x}_a)$$

其中 $$f(\mathbf{x}_a)$$ 和 $$f(\mathbf{x}_b)$$ 符号相反，$$\mathbf{x}_a$$ 和 $$\mathbf{x}_b$$ 是边的两个端点。

#### 2.7.2 复杂度

对于分辨率为 $$N^3$$ 的体积，单元数为 $$(N-1)^3$$，每个单元产生 0-5 个三角形。总时间复杂度为 $$O(N^3)$$。

### 2.8 体素哈希 (Voxel Hashing) 与可扩展重建

传统 TSDF 存储整个体积，内存消耗为 $$O(N^3)$$。对于大场景，体素哈希 (Nießner et al., 2013) 通过只存储表面附近的体素来大幅降低内存消耗。

**核心思想:** 使用哈希表 (hash table) 存储体素块 (voxel block)，而不是稠密3D数组。哈希函数将3D坐标映射到哈希表条目:

$$H(\mathbf{v}) = \left( \mathbf{v}_x \cdot p_1 \oplus \mathbf{v}_y \cdot p_2 \oplus \mathbf{v}_z \cdot p_3 \right) \bmod n$$

其中 $$\oplus$$ 表示 XOR，$$p_1, p_2, p_3$$ 是大素数，$$n$$ 是哈希表大小。

每个哈希表条目对应一个 $$8^3$$ 或 $$16^3$$ 的体素块 (voxel block)，只在实际需要时分配 (惰性分配, lazy allocation)。

### 2.9 从 TSDF 到现代方法: 占用网络与 NeRF

#### 2.9.1 占用网络 (Occupancy Networks)

占用网络 (Mescheder et al., 2019) 将 TSDF 的"截断距离"推广为"占用概率": 用神经网络 $$f_\theta: \mathbb{R}^3 \to [0, 1]$$ 来预测空间中每一点被物体占用的概率:

$$o(\mathbf{x}) = f_\theta(\mathbf{x}, \mathbf{z}) \in [0, 1]$$

其中 $$\mathbf{z}$$ 是编码了输入 (点云/图像) 信息的潜在向量 (latent vector)。表面定义为 $$o(\mathbf{x}) = 0.5$$ 的等值面。

与 TSDF 相比，占用网络使用神经网络隐式表示，具有更强的先验知识，可以推断缺失区域。

#### 2.9.2 NeRF (Neural Radiance Fields)

NeRF (Mildenhall et al., 2020) 将3D重建问题转化为视图合成 (view synthesis) 问题。它用神经网络建模一个连续的辐射场:

$$F_\Theta: (\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma)$$

其中 $$\mathbf{x} \in \mathbb{R}^3$$ 是空间位置，$$\mathbf{d} \in \mathbb{S}^2$$ 是视线方向，$$\mathbf{c} \in \mathbb{R}^3$$ 是颜色，$$\sigma \in \mathbb{R}^+$$ 是体积密度 (volume density)。

体积渲染 (volume rendering) 公式为:

$$\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \cdot \alpha_i \cdot \mathbf{c}_i$$

其中:

$$T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right), \quad \alpha_i = 1 - \exp(-\sigma_i \delta_i)$$

这里 $$\delta_i = t_{i+1} - t_i$$ 是采样步长，$$T_i$$ 是累积透射率 (accumulated transmittance)，$$\alpha_i$$ 是 alpha 值。

NeRF 与 TSDF 的联系: 体积密度 $$\sigma$$ 可以看作 TSDF 的一种"软"版本——TSDF 有明确的表面 (零交叉)，而 NeRF 的密度在表面附近平滑过渡。实际上，可以通过将 TSDF 转换为密度场来桥接这两个框架:

$$\sigma(\mathbf{x}) = \Psi(\text{tsdf}(\mathbf{x}))$$

其中 $$\Psi$$ 是一个递减函数 (如 Sigmoid 的镜像: 越靠近表面，密度越大)。

---

## 三、算法与代码实现 (Algorithm & Code)

以下代码使用 PyTorch 实现，可在 CPU/GPU 上运行。所有代码均为教学目的，侧重算法清晰性而非工程优化。

### 3.1 SDF 计算: 从点云到符号距离

```python
import torch
import torch.nn.functional as F

def compute_sdf_from_point_cloud(
    query_points: torch.Tensor,   # (N, 3) 查询点
    cloud_points: torch.Tensor,   # (M, 3) 点云
    cloud_normals: torch.Tensor,  # (M, 3) 点云法向量
) -> torch.Tensor:
    """
    计算查询点到点云的符号距离函数 (SDF)。
    
    使用最近邻搜索确定距离，用法向量确定符号。
    
    Args:
        query_points:  (N, 3) 查询点坐标
        cloud_points:  (M, 3) 点云点坐标
        cloud_normals: (M, 3) 点云法向量 (已归一化，指向外部)
    
    Returns:
        sdf: (N,) 每个查询点的 SDF 值
    """
    N, M = query_points.shape[0], cloud_points.shape[0]
    
    # 计算成对距离: (N, M)
    # \|q_i - p_j\|^2 = \|q_i\|^2 + \|p_j\|^2 - 2 * q_i \cdot p_j
    q_norm_sq = (query_points ** 2).sum(dim=1, keepdim=True)   # (N, 1)
    p_norm_sq = (cloud_points ** 2).sum(dim=1, keepdim=True)    # (M, 1)
    dots = query_points @ cloud_points.T                         # (N, M)
    
    dist_sq = q_norm_sq + p_norm_sq.T - 2.0 * dots  # (N, M)
    dist_sq = torch.clamp(dist_sq, min=0.0)
    
    # 找到最近邻
    min_dist, nearest_idx = torch.min(dist_sq, dim=1)  # (N,)
    min_dist = torch.sqrt(min_dist)                     # (N,)
    
    # 获取最近点的法向量
    nearest_normals = cloud_normals[nearest_idx]  # (N, 3)
    
    # 向量从最近点指向查询点
    vec_to_query = query_points - cloud_points[nearest_idx]  # (N, 3)
    
    # 符号: 正如果在外部 (点积 > 0)，负如果在内部 (点积 < 0)
    dot_product = (vec_to_query * nearest_normals).sum(dim=1)  # (N,)
    sign = torch.sign(dot_product)
    
    # SDF 值
    sdf = sign * min_dist  # (N,)
    
    return sdf
```

### 3.2 TSDF 体积表示类

```python
import torch
import torch.nn as nn
from typing import Tuple, Optional

class TSDFVolume(nn.Module):
    """
    截断符号距离函数 (TSDF) 体积。
    
    存储一个规则3D网格的 TSDF 值和权重，支持增量融合。
    
    Attributes:
        resolution: 体积分辨率 (假设各向同性)
        voxel_size: 体素边长 (世界单位)
        truncation_distance: 截断距离 \mu (世界单位)
        origin: 体积左下角的世界坐标
        tsdf: (D, H, W) TSDF 值数组
        weight: (D, H, W) 权重数组
    """
    
    def __init__(
        self,
        resolution: int = 256,
        voxel_size: float = 0.02,
        truncation_distance: float = 0.06,
        origin: Tuple[float, float, float] = (-2.0, -2.0, -2.0),
        device: str = 'cpu',
    ):
        super().__init__()
        self.resolution = resolution
        self.voxel_size = voxel_size
        self.truncation_distance = truncation_distance
        self.origin = torch.tensor(origin, dtype=torch.float32, device=device)
        
        # 初始化 TSDF 值为 1 (自由空间) 和权重为 0
        self.tsdf = nn.Parameter(
            torch.ones(resolution, resolution, resolution, device=device),
            requires_grad=False
        )
        self.weight = nn.Parameter(
            torch.zeros(resolution, resolution, resolution, device=device),
            requires_grad=False
        )
    
    def world_to_voxel(self, points: torch.Tensor) -> torch.Tensor:
        """
        将世界坐标转换为体素坐标。
        
        Args:
            points: (N, 3) 世界坐标
        
        Returns:
            voxel_coords: (N, 3) 体素索引 (浮点数，可用于插值)
        """
        return (points - self.origin) / self.voxel_size
    
    def voxel_to_world(self, voxel_coords: torch.Tensor) -> torch.Tensor:
        """
        将体素坐标转换为世界坐标 (体素中心)。
        
        Args:
            voxel_coords: (N, 3) 体素索引
        
        Returns:
            world_coords: (N, 3) 世界坐标
        """
        return voxel_coords * self.voxel_size + self.origin + self.voxel_size / 2.0
    
    def get_valid_mask(self, voxel_coords: torch.Tensor) -> torch.Tensor:
        """
        检查体素坐标是否在有效范围内。
        
        Args:
            voxel_coords: (N, 3) 体素索引
        
        Returns:
            mask: (N,) bool tensor
        """
        return (
            (voxel_coords[:, 0] >= 0) & (voxel_coords[:, 0] < self.resolution) &
            (voxel_coords[:, 1] >= 0) & (voxel_coords[:, 1] < self.resolution) &
            (voxel_coords[:, 2] >= 0) & (voxel_coords[:, 2] < self.resolution)
        )
    
    def integrate(
        self,
        depth_map: torch.Tensor,
        camera_intrinsic: torch.Tensor,
        camera_pose: torch.Tensor,
        obs_weight: float = 1.0,
    ) -> None:
        """
        将一帧深度图融合到 TSDF 体积中 (投影 TSDF 融合)。
        
        Args:
            depth_map:     (H, W) 深度图
            camera_intrinsic: (3, 3) 相机内参矩阵
            camera_pose:   (4, 4) 相机在世界坐标系中的位姿 (T_world_cam)
            obs_weight:    本次观测的权重
        """
        resolution = self.resolution
        device = depth_map.device
        
        # 生成所有体素中心的世界坐标
        coords = torch.arange(resolution, device=device, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing='ij')
        
        voxel_indices = torch.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], dim=1)
        world_coords = self.voxel_to_world(voxel_indices)  # (N, 3)
        
        N = world_coords.shape[0]
        batch_size = 65536  # 分批处理以避免 OOM
        
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            batch_world = world_coords[start:end]  # (B, 3)
            batch_indices = voxel_indices[start:end].long()  # (B, 3)
            
            # 将世界坐标变换到相机坐标系
            # T_cam_world = inv(T_world_cam)
            R = camera_pose[:3, :3]
            t = camera_pose[:3, 3]
            
            # 世界 -> 相机: p_cam = R^T @ (p_world - t)
            batch_cam = (batch_world - t.unsqueeze(0)) @ R  # (B, 3)
            
            # 投影到图像平面
            batch_pixel_homog = batch_cam @ camera_intrinsic.T  # (B, 3)
            u = batch_pixel_homog[:, 0] / batch_pixel_homog[:, 2]
            v = batch_pixel_homog[:, 1] / batch_pixel_homog[:, 2]
            z_cam = batch_cam[:, 2]
            
            H, W = depth_map.shape
            
            # 检查像素是否在图像范围内
            in_image = (
                (u >= 0) & (u < W - 1) &
                (v >= 0) & (v < H - 1) &
                (z_cam > 0)
            )
            
            # 双线性插值获取深度值
            u0 = torch.floor(u).long().clamp(0, W - 2)
            v0 = torch.floor(v).long().clamp(0, H - 2)
            u1 = u0 + 1
            v1 = v0 + 1
            
            du = u - u0.float()
            dv = v - v0.float()
            
            d00 = depth_map[v0, u0]
            d01 = depth_map[v0, u1]
            d10 = depth_map[v1, u0]
            d11 = depth_map[v1, u1]
            
            depth_val = (
                d00 * (1 - du) * (1 - dv) +
                d01 * du * (1 - dv) +
                d10 * (1 - du) * dv +
                d11 * du * dv
            )
            
            # 计算投影 TSDF 值
            sdf = depth_val - z_cam  # 在相机光轴方向上的距离
            
            # 截断和归一化
            mu = self.truncation_distance
            tsdf_val = torch.clamp(sdf / mu, -1.0, 1.0)
            
            # 有效观测的条件: 在图像内，在截断带内
            valid = in_image & (sdf >= -mu) & (depth_val > 0)
            
            # 更新 TSDF 体积 (加权平均)
            vx = batch_indices[valid, 0]
            vy = batch_indices[valid, 1]
            vz = batch_indices[valid, 2]
            
            old_tsdf = self.tsdf[vz, vy, vx]
            old_weight = self.weight[vz, vy, vx]
            new_tsdf = tsdf_val[valid]
            new_weight = obs_weight * torch.ones_like(new_tsdf)
            
            total_weight = old_weight + new_weight
            self.tsdf[vz, vy, vx] = (old_weight * old_tsdf + new_weight * new_tsdf) / total_weight.clamp(min=1e-8)
            self.weight[vz, vy, vx] = total_weight
    
    def get_tsdf_at(self, points: torch.Tensor) -> torch.Tensor:
        """
        使用三线性插值查询任意点的 TSDF 值。
        
        Args:
            points: (N, 3) 世界坐标
        
        Returns:
            tsdf_vals: (N,) TSDF 值
        """
        voxel_coords = self.world_to_voxel(points)  # (N, 3)
        return self._trilinear_interpolate(voxel_coords)
    
    def _trilinear_interpolate(self, voxel_coords: torch.Tensor) -> torch.Tensor:
        """
        三线性插值查询 TSDF 体积。
        
        Args:
            voxel_coords: (N, 3) 体素坐标 (浮点数)
        
        Returns:
            values: (N,) 插值后的 TSDF 值
        """
        x, y, z = voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]
        
        x0 = torch.floor(x).long().clamp(0, self.resolution - 2)
        y0 = torch.floor(y).long().clamp(0, self.resolution - 2)
        z0 = torch.floor(z).long().clamp(0, self.resolution - 2)
        x1 = x0 + 1
        y1 = y0 + 1
        z1 = z0 + 1
        
        dx = x - x0.float()
        dy = y - y0.float()
        dz = z - z0.float()
        
        # 8 个角点的 TSDF 值
        c000 = self.tsdf[z0, y0, x0]
        c001 = self.tsdf[z0, y0, x1]
        c010 = self.tsdf[z0, y1, x0]
        c011 = self.tsdf[z0, y1, x1]
        c100 = self.tsdf[z1, y0, x0]
        c101 = self.tsdf[z1, y0, x1]
        c110 = self.tsdf[z1, y1, x0]
        c111 = self.tsdf[z1, y1, x1]
        
        # 三线性插值
        c00 = c000 * (1 - dx) + c001 * dx
        c01 = c010 * (1 - dx) + c011 * dx
        c10 = c100 * (1 - dx) + c101 * dx
        c11 = c110 * (1 - dx) + c111 * dx
        
        c0 = c00 * (1 - dy) + c01 * dy
        c1 = c10 * (1 - dy) + c11 * dy
        
        c = c0 * (1 - dz) + c1 * dz
        
        return c
```

### 3.3 深度图到 TSDF 的投影融合 (Projective TSDF Fusion)

```python
def projective_tsdf_from_depth(
    depth_map: torch.Tensor,
    camera_intrinsic: torch.Tensor,
    truncation_distance: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    从单帧深度图生成局部 TSDF 体积。
    
    生成以相机为中心的局部 TSDF 体积，用于后续融合到全局体积中。
    
    Args:
        depth_map:          (H, W) 深度图
        camera_intrinsic:   (3, 3) 相机内参矩阵
        truncation_distance: 截断距离 \mu
    
    Returns:
        local_tsdf:  (D, H_v, W_v) 局部 TSDF 体积
        local_weight: (D, H_v, W_v) 局部权重
    """
    H, W = depth_map.shape
    device = depth_map.device
    
    fx, fy = camera_intrinsic[0, 0], camera_intrinsic[1, 1]
    cx, cy = camera_intrinsic[0, 2], camera_intrinsic[1, 2]
    
    # 生成像素坐标网格
    u = torch.arange(W, device=device, dtype=torch.float32)
    v = torch.arange(H, device=device, dtype=torch.float32)
    uu, vv = torch.meshgrid(u, v, indexing='xy')
    
    # 反投影到3D (相机坐标系)
    z = depth_map  # (H, W)
    x_cam = (uu - cx) * z / fx
    y_cam = (vv - cy) * z / fy
    
    # 构建3D点云
    points_cam = torch.stack([x_cam, y_cam, z], dim=0)  # (3, H, W)
    
    # 生成局部 TSDF 体积 (以相机为中心，沿视线方向)
    # 这里简化: 在相机前方的3D区域采样
    volume_size = 64
    z_samples = torch.linspace(0.1, 3.0, volume_size, device=device)
    
    local_tsdf = torch.zeros(volume_size, H, W, device=device)
    local_weight = torch.zeros(volume_size, H, W, device=device)
    
    for i, z_s in enumerate(z_samples):
        # 对于每个采样深度 z_s，计算该平面上每个像素的3D坐标
        x_s = (uu - cx) * z_s / fx
        y_s = (vv - cy) * z_s / fy
        
        # 投影 TSDF: 沿视线方向的距离
        sdf = z - z_s  # (H, W)
        
        # 截断和归一化
        tsdf_val = torch.clamp(sdf / truncation_distance, -1.0, 1.0)
        
        # 权重 (边界处降低权重)
        valid = (z > 0) & (sdf > -truncation_distance)
        weight = valid.float()
        
        local_tsdf[i] = tsdf_val
        local_weight[i] = weight
    
    return local_tsdf, local_weight
```

### 3.4 Raycasting 渲染器: 从 TSDF 体积渲染表面

```python
def raycast_tsdf(
    tsdf_volume: torch.Tensor,
    origin: torch.Tensor,
    directions: torch.Tensor,
    voxel_size: float,
    volume_origin: torch.Tensor,
    truncation_distance: float,
    max_steps: int = 512,
    step_size: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    从 TSDF 体积中 raycasting 渲染表面。
    
    对每条光线沿着方向前进，寻找 TSDF 的零交叉点。
    
    Args:
        tsdf_volume:       (D, H, W) TSDF 体积
        origin:            (3,) 光线原点 (世界坐标)
        directions:        (N, 3) 光线方向 (已归一化)
        voxel_size:        体素边长
        volume_origin:     (3,) 体积左下角的世界坐标
        truncation_distance: 截断距离 \mu
        max_steps:         最大步数
        step_size:         步长 (世界单位)
    
    Returns:
        hit_points:  (N, 3) 交点世界坐标 (未命中则为零)
        hit_normals: (N, 3) 交点法向量
        hit_mask:    (N,)  是否命中的布尔掩码
    """
    device = tsdf_volume.device
    D, H, W = tsdf_volume.shape
    N = directions.shape[0]
    
    # 初始化
    positions = origin.unsqueeze(0).expand(N, -1).clone()  # (N, 3)
    hit_mask = torch.zeros(N, dtype=torch.bool, device=device)
    hit_points = torch.zeros(N, 3, device=device)
    hit_normals = torch.zeros(N, 3, device=device)
    
    prev_tsdf = torch.ones(N, device=device)  # 上一步的 TSDF 值
    
    for step in range(max_steps):
        # 查询当前位置的 TSDF 值
        voxel_coords = (positions - volume_origin) / voxel_size
        
        # 检查是否在体积内
        in_volume = (
            (voxel_coords[:, 0] >= 0) & (voxel_coords[:, 0] < W - 1) &
            (voxel_coords[:, 1] >= 0) & (voxel_coords[:, 1] < H - 1) &
            (voxel_coords[:, 2] >= 0) & (voxel_coords[:, 2] < D - 1)
        )
        
        # 三线性插值 (简化: 最近邻)
        vi = voxel_coords.long().clamp(
            torch.zeros(3, device=device, dtype=torch.long),
            torch.tensor([W - 1, H - 1, D - 1], device=device, dtype=torch.long)
        )
        curr_tsdf = tsdf_volume[vi[:, 2], vi[:, 1], vi[:, 0]]
        
        # 检测零交叉: 从正到负的转变
        zero_crossing = (prev_tsdf > 0) & (curr_tsdf <= 0) & in_volume & (~hit_mask)
        
        if zero_crossing.any():
            # 线性插值找到精确的零交叉位置
            alpha = prev_tsdf[zero_crossing] / (
                prev_tsdf[zero_crossing] - curr_tsdf[zero_crossing] + 1e-8
            )
            hit_points[zero_crossing] = (
                positions[zero_crossing] - alpha.unsqueeze(1) * directions[zero_crossing] * step_size
            )
            
            # 计算法向量 (中心差分)
            for offset_idx, offset in enumerate([
                torch.tensor([1, 0, 0], device=device),
                torch.tensor([0, 1, 0], device=device),
                torch.tensor([0, 0, 1], device=device),
            ]):
                p_plus = hit_points[zero_crossing] + offset * voxel_size
                p_minus = hit_points[zero_crossing] - offset * voxel_size
                vp = ((p_plus - volume_origin) / voxel_size).long().clamp(0, torch.tensor([W-1, H-1, D-1], device=device))
                vm = ((p_minus - volume_origin) / voxel_size).long().clamp(0, torch.tensor([W-1, H-1, D-1], device=device))
                grad = tsdf_volume[vp[:, 2], vp[:, 1], vp[:, 0]] - tsdf_volume[vm[:, 2], vm[:, 1], vm[:, 0]]
                hit_normals[zero_crossing, offset_idx] = grad
            
            # 归一化法向量
            norms = hit_normals[zero_crossing].norm(dim=1, keepdim=True)
            hit_normals[zero_crossing] = hit_normals[zero_crossing] / norms.clamp(min=1e-8)
            
            hit_mask[zero_crossing] = True
        
        # 前进
        prev_tsdf = curr_tsdf
        positions = positions + directions * step_size
        
        # 退出体积的光线不再前进
        positions[hit_mask] = positions[hit_mask] - directions[hit_mask] * step_size
    
    return hit_points, hit_normals, hit_mask
```

### 3.5 Marching Cubes: 从 TSDF 体积提取网格

```python
def marching_cubes_simplified(
    tsdf_volume: torch.Tensor,
    voxel_size: float,
    volume_origin: torch.Tensor,
    iso_level: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    简化版 Marching Cubes: 从 TSDF 体积提取等值面网格。
    
    这是一个教学简化版，实际应用中推荐使用 PyMCubes 或 skimage.measure.marching_cubes。
    
    Args:
        tsdf_volume:   (D, H, W) TSDF 体积
        voxel_size:    体素边长
        volume_origin: (3,) 体积左下角的世界坐标
        iso_level:     等值面水平 (TSDF 中通常为 0)
    
    Returns:
        vertices:  (V, 3) 顶点世界坐标
        faces:     (F, 3) 三角形面片 (顶点索引)
    """
    device = tsdf_volume.device
    D, H, W = tsdf_volume.shape
    
    # 简化: 检测零交叉并生成四边形面片
    vertices_list = []
    faces_list = []
    vertex_count = 0
    
    # 遍历 X, Y, Z 三个方向的边
    # 对于每条边，检测两端的 TSDF 值是否符号相反
    for z in range(D - 1):
        for y in range(H - 1):
            for x in range(W - 1):
                # 获取8个角点的 TSDF 值
                v000 = tsdf_volume[z, y, x]
                v001 = tsdf_volume[z, y, x + 1]
                v010 = tsdf_volume[z, y + 1, x]
                v011 = tsdf_volume[z, y + 1, x + 1]
                v100 = tsdf_volume[z + 1, y, x]
                v101 = tsdf_volume[z + 1, y, x + 1]
                v110 = tsdf_volume[z + 1, y + 1, x]
                v111 = tsdf_volume[z + 1, y + 1, x + 1]
                
                # 简化: 如果体素单元包含零交叉，生成一个点
                corners = torch.stack([v000, v001, v010, v011, v100, v101, v110, v111])
                has_surface = (corners.min() <= iso_level) & (corners.max() >= iso_level)
                
                if has_surface:
                    # 在体素中心放置一个近似顶点
                    cx = (x + 0.5) * voxel_size + volume_origin[0]
                    cy = (y + 0.5) * voxel_size + volume_origin[1]
                    cz = (z + 0.5) * voxel_size + volume_origin[2]
                    
                    vertices_list.append([cx, cy, cz])
                    
                    # 简化: 与邻居体素形成三角形 (不完整)
                    if x > 0 and y > 0 and z > 0:
                        faces_list.append([vertex_count - 3, vertex_count - 2, vertex_count - 1])
                    
                    vertex_count += 1
    
    if len(vertices_list) == 0:
        return (
            torch.zeros(0, 3, device=device),
            torch.zeros(0, 3, dtype=torch.long, device=device),
        )
    
    vertices = torch.tensor(vertices_list, dtype=torch.float32, device=device)
    faces = torch.tensor(faces_list, dtype=torch.long, device=device)
    
    return vertices, faces


def marching_cubes_zero_crossing(
    tsdf_volume: torch.Tensor,
    voxel_size: float,
    volume_origin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    通过检测零交叉来提取 TSDF 零水平集上的点。
    
    更精确的版本: 对于每条边，线性插值计算零交叉位置。
    
    Args:
        tsdf_volume:   (D, H, W) TSDF 体积
        voxel_size:    体素边长
        volume_origin: (3,) 体积左下角的世界坐标
    
    Returns:
        surface_points: (N, 3) 表面点世界坐标
        surface_normals: (N, 3) 表面法向量
    """
    device = tsdf_volume.device
    D, H, W = tsdf_volume.shape
    
    surface_points = []
    surface_normals = []
    
    # 检测 X 方向的边 (沿 W 维)
    for z in range(D - 1):
        for y in range(H - 1):
            v0 = tsdf_volume[z, y, :-1]
            v1 = tsdf_volume[z, y, 1:]
            crossing = (v0 * v1 < 0)  # 符号相反
            if crossing.any():
                x_indices = crossing.nonzero(as_tuple=True)[0]
                for xi in x_indices:
                    alpha = -v0[xi] / (v1[xi] - v0[xi] + 1e-8)
                    px = (xi + alpha.item()) * voxel_size + volume_origin[0]
                    py = (y + 0.5) * voxel_size + volume_origin[1]
                    pz = (z + 0.5) * voxel_size + volume_origin[2]
                    surface_points.append([px, py, pz])
                    
                    # 法向量: 中心差分
                    grad_x = v1[xi] - v0[xi]
                    surface_normals.append([grad_x.item(), 0.0, 0.0])
    
    # 检测 Y 方向的边
    for z in range(D - 1):
        for x in range(W - 1):
            v0 = tsdf_volume[z, :-1, x]
            v1 = tsdf_volume[z, 1:, x]
            crossing = (v0 * v1 < 0)
            if crossing.any():
                y_indices = crossing.nonzero(as_tuple=True)[0]
                for yi in y_indices:
                    alpha = -v0[yi] / (v1[yi] - v0[yi] + 1e-8)
                    py = (yi + alpha.item()) * voxel_size + volume_origin[1]
                    px = (x + 0.5) * voxel_size + volume_origin[0]
                    pz = (z + 0.5) * voxel_size + volume_origin[2]
                    surface_points.append([px, py, pz])
                    
                    grad_y = v1[yi] - v0[yi]
                    surface_normals.append([0.0, grad_y.item(), 0.0])
    
    # 检测 Z 方向的边
    for y in range(H - 1):
        for x in range(W - 1):
            v0 = tsdf_volume[:-1, y, x]
            v1 = tsdf_volume[1:, y, x]
            crossing = (v0 * v1 < 0)
            if crossing.any():
                z_indices = crossing.nonzero(as_tuple=True)[0]
                for zi in z_indices:
                    alpha = -v0[zi] / (v1[zi] - v0[zi] + 1e-8)
                    pz = (zi + alpha.item()) * voxel_size + volume_origin[2]
                    px = (x + 0.5) * voxel_size + volume_origin[0]
                    py = (y + 0.5) * voxel_size + volume_origin[1]
                    surface_points.append([px, py, pz])
                    
                    grad_z = v1[zi] - v0[zi]
                    surface_normals.append([0.0, 0.0, grad_z.item()])
    
    if len(surface_points) == 0:
        return (
            torch.zeros(0, 3, device=device),
            torch.zeros(0, 3, device=device),
        )
    
    surface_points = torch.tensor(surface_points, dtype=torch.float32, device=device)
    surface_normals = torch.tensor(surface_normals, dtype=torch.float32, device=device)
    
    # 归一化法向量
    norms = surface_normals.norm(dim=1, keepdim=True)
    surface_normals = surface_normals / norms.clamp(min=1e-8)
    
    return surface_points, surface_normals
```

### 3.6 点云到 TSDF 融合的完整流水线

```python
def point_cloud_to_tsdf_fusion(
    point_clouds: list,       # List of (N_i, 3) tensors, 多帧点云
    normals: list,            # List of (N_i, 3) tensors, 对应的法向量
    resolution: int = 128,
    voxel_size: float = 0.05,
    truncation_distance: float = 0.15,
    volume_origin: Tuple[float, float, float] = (-3.0, -3.0, -3.0),
    device: str = 'cpu',
) -> TSDFVolume:
    """
    将多帧点云融合为一个 TSDF 体积。
    
    这是将多视角点云重建为 TSDF 体积的完整流水线。
    
    Args:
        point_clouds: 多帧点云列表 (每帧是世界坐标系中的点)
        normals:      对应的法向量列表
        resolution:   TSDF 体积分辨率
        voxel_size:   体素边长
        truncation_distance: 截断距离
        volume_origin: 体积左下角
        device:      计算设备
    
    Returns:
        tsdf_volume: 融合后的 TSDFVolume 对象
    """
    tsdf_vol = TSDFVolume(
        resolution=resolution,
        voxel_size=voxel_size,
        truncation_distance=truncation_distance,
        origin=volume_origin,
        device=device,
    )
    
    # 生成所有体素中心的世界坐标
    coords = torch.arange(resolution, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing='ij')
    voxel_indices = torch.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], dim=1)
    world_coords = tsdf_vol.voxel_to_world(voxel_indices)  # (N_total, 3)
    
    for frame_idx, (pts, nrm) in enumerate(zip(point_clouds, normals)):
        pts = pts.to(device)
        nrm = nrm.to(device)
        
        N_total = world_coords.shape[0]
        batch_size = 32768
        
        for start in range(0, N_total, batch_size):
            end = min(start + batch_size, N_total)
            query = world_coords[start:end]
            batch_indices = voxel_indices[start:end].long()
            
            # 计算 SDF
            sdf_vals = compute_sdf_from_point_cloud(query, pts, nrm)
            
            # 截断和归一化
            mu = truncation_distance
            tsdf_vals = torch.clamp(sdf_vals / mu, -1.0, 1.0)
            
            # 有效体素: 在截断带内
            valid = torch.abs(sdf_vals) <= mu
            
            vx = batch_indices[valid, 0]
            vy = batch_indices[valid, 1]
            vz = batch_indices[valid, 2]
            
            old_tsdf = tsdf_vol.tsdf[vz, vy, vx]
            old_weight = tsdf_vol.weight[vz, vy, vx]
            new_tsdf = tsdf_vals[valid]
            new_weight = torch.ones_like(new_tsdf)
            
            total_weight = old_weight + new_weight
            tsdf_vol.tsdf[vz, vy, vx] = (
                (old_weight * old_tsdf + new_weight * new_tsdf) / total_weight.clamp(min=1e-8)
            )
            tsdf_vol.weight[vz, vy, vx] = total_weight
        
        print(f"Frame {frame_idx + 1}/{len(point_clouds)} fused.")
    
    return tsdf_vol
```

### 3.7 多视角 TSDF 融合演示 (合成数据)

```python
def demo_multi_view_tsdf_fusion():
    """
    使用合成球体数据演示多视角 TSDF 融合。
    
    生成多个视角下的球体深度图，然后融合为 TSDF 体积。
    """
    import torch
    import numpy as np
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 创建合成相机内参
    H, W = 240, 320
    fx, fy = 300.0, 300.0
    cx, cy = W / 2.0, H / 2.0
    
    camera_intrinsic = torch.tensor([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1],
    ], dtype=torch.float32, device=device)
    
    # 合成场景: 一个中心在 (0, 0, 2) 的球体，半径 0.5
    sphere_center = torch.tensor([0.0, 0.0, 2.0], device=device)
    sphere_radius = 0.5
    
    # 生成多个相机位姿 (围绕球体)
    num_views = 8
    camera_poses = []
    depth_maps = []
    
    for i in range(num_views):
        angle = 2 * np.pi * i / num_views
        
        # 相机在半径 2.5 的圆上，朝向球体
        cam_x = 2.5 * np.cos(angle)
        cam_y = 0.0
        cam_z = 2.5 * np.sin(angle) + 2.0
        
        # 构建相机位姿 (世界到相机)
        from scipy.spatial.transform import Rotation as R
        look_at = sphere_center - torch.tensor([cam_x, cam_y, cam_z], device=device)
        look_at = look_at / look_at.norm()
        
        # 简化: 相机朝向球体
        up = torch.tensor([0.0, 1.0, 0.0], device=device)
        z_axis = -look_at
        x_axis = torch.cross(up, z_axis)
        x_axis = x_axis / x_axis.norm()
        y_axis = torch.cross(z_axis, x_axis)
        
        R_mat = torch.stack([x_axis, y_axis, z_axis], dim=1)  # (3, 3)
        t = torch.tensor([cam_x, cam_y, cam_z], device=device)
        
        T_world_cam = torch.eye(4, device=device)
        T_world_cam[:3, :3] = R_mat
        T_world_cam[:3, 3] = t
        
        camera_poses.append(T_world_cam)
        
        # 生成该视角的深度图 (射线-球体相交)
        depth_map = torch.zeros(H, W, device=device)
        
        u = torch.arange(W, device=device, dtype=torch.float32)
        v = torch.arange(H, device=device, dtype=torch.float32)
        uu, vv = torch.meshgrid(u, v, indexing='xy')
        
        # 光线方向 (相机坐标系)
        ray_dirs_cam = torch.stack([
            (uu - cx) / fx,
            (vv - cy) / fy,
            torch.ones_like(uu),
        ], dim=0)  # (3, H, W)
        
        # 归一化光线方向
        ray_dirs_cam = ray_dirs_cam / ray_dirs_cam.norm(dim=0, keepdim=True)
        
        # 光线方向 (世界坐标系)
        ray_dirs_world = torch.einsum('ij,jhw->ihw', R_mat.T, ray_dirs_cam)
        ray_origin = t  # (3,)
        
        # 射线-球体相交检测
        # 求解 |o + t*d - c|^2 = r^2
        oc = ray_origin - sphere_center  # (3,)
        
        a = (ray_dirs_world * ray_dirs_world).sum(dim=0)  # (H, W)
        b = 2 * (oc[0] * ray_dirs_world[0] + oc[1] * ray_dirs_world[1] + oc[2] * ray_dirs_world[2])  # (H, W)
        c = (oc * oc).sum() - sphere_radius ** 2
        
        discriminant = b ** 2 - 4 * a * c
        
        # 取最近的交点
        t_hit = (-b - torch.sqrt(torch.clamp(discriminant, min=0))) / (2 * a)
        
        # 转换到相机坐标系的深度
        hit_mask = (discriminant > 0) & (t_hit > 0)
        ray_in_cam = torch.einsum('ij,jhw->ihw', R_mat, ray_dirs_world)
        depth_cam = t_hit * ray_in_cam[2]  # Z 分量
        
        depth_map[hit_mask] = depth_cam[hit_mask]
        
        depth_maps.append(depth_map)
    
    # 创建 TSDF 体积
    tsdf_vol = TSDFVolume(
        resolution=128,
        voxel_size=0.03,
        truncation_distance=0.09,
        origin=(-2.0, -2.0, 0.0),
        device=device,
    )
    
    # 融合所有视角的深度图
    for i, (depth_map, pose) in enumerate(zip(depth_maps, camera_poses)):
        tsdf_vol.integrate(depth_map, camera_intrinsic, pose)
        print(f"View {i + 1}/{num_views} integrated.")
    
    # 提取表面点
    surface_pts, surface_nrm = marching_cubes_zero_crossing(
        tsdf_vol.tsdf, tsdf_vol.voxel_size, tsdf_vol.origin
    )
    
    print(f"Extracted {surface_pts.shape[0]} surface points.")
    print(f"TSDF volume stats: min={tsdf_vol.tsdf.min():.3f}, "
          f"max={tsdf_vol.tsdf.max():.3f}, "
          f"non-empty voxels={(tsdf_vol.weight > 0).sum().item()}")
    
    return tsdf_vol, surface_pts, surface_nrm


if __name__ == "__main__":
    tsdf_vol, surface_pts, surface_nrm = demo_multi_view_tsdf_fusion()
```

### 3.8 基础 NeRF 风格体积渲染演示

```python
def demo_nerf_volume_rendering():
    """
    基础 NeRF 风格体积渲染演示。
    
    展示如何从密度场和颜色场进行体积渲染，建立 TSDF 与 NeRF 之间的概念联系。
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    class TinyNeRF(nn.Module):
        """
        微型 NeRF 模型: 将 3D 位置和视线方向映射为颜色和密度。
        
        这个简化版本用于教学，展示体积渲染的核心概念。
        """
        def __init__(self, hidden_dim: int = 128):
            super().__init__()
            # 位置编码: 使用高频函数将低维输入映射到高维空间
            self.L_pos = 6   # 位置编码频率
            self.L_dir = 4   # 方向编码频率
            
            pos_input_dim = 3 + 3 * 2 * self.L_pos  # 3 + 3*2*L
            dir_input_dim = 3 + 3 * 2 * self.L_dir
            
            # 主网络: 位置 -> 特征 + 密度
            self.pos_net = nn.Sequential(
                nn.Linear(pos_input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            
            self.density_head = nn.Sequential(
                nn.Linear(hidden_dim, 1),
                nn.ReLU(),  # 密度必须非负
            )
            
            self.feature_head = nn.Linear(hidden_dim, hidden_dim)
            
            # 颜色网络: 特征 + 方向 -> 颜色
            self.color_net = nn.Sequential(
                nn.Linear(hidden_dim + dir_input_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 3),
                nn.Sigmoid(),  # 颜色在 [0, 1]
            )
        
        def positional_encoding(self, x: torch.Tensor, L: int) -> torch.Tensor:
            """
            位置编码: \gamma(p) = [p, sin(2^0 \pi p), cos(2^0 \pi p), ...]
            
            Args:
                x: (N, D) 输入坐标
                L: 频率级别
            
            Returns:
                encoded: (N, D + D*2*L) 位置编码后的特征
            """
            encoded = [x]
            for i in range(L):
                freq = 2.0 ** i
                encoded.append(torch.sin(freq * torch.pi * x))
                encoded.append(torch.cos(freq * torch.pi * x))
            return torch.cat(encoded, dim=-1)
        
        def forward(self, positions: torch.Tensor, directions: torch.Tensor):
            """
            前向传播。
            
            Args:
                positions: (N_rays, N_samples, 3) 采样点位置
                directions: (N_rays, 3) 光线方向
            
            Returns:
                colors: (N_rays, N_samples, 3) 颜色
                densities: (N_rays, N_samples, 1) 体积密度
            """
            N_rays, N_samples, _ = positions.shape
            
            # 扁平化位置
            positions_flat = positions.reshape(-1, 3)  # (N_rays*N_samples, 3)
            
            # 位置编码
            pos_enc = self.positional_encoding(positions_flat, self.L_pos)
            
            # 从位置预测密度和特征
            features = self.pos_net(pos_enc)
            densities = self.density_head(features)  # (N_rays*N_samples, 1)
            features = self.feature_head(features)
            
            # 方向编码
            directions_expanded = directions.unsqueeze(1).expand(-1, N_samples, -1)
            directions_flat = directions_expanded.reshape(-1, 3)
            dir_enc = self.positional_encoding(directions_flat, self.L_dir)
            
            # 预测颜色
            color_input = torch.cat([features, dir_enc], dim=-1)
            colors = self.color_net(color_input)  # (N_rays*N_samples, 3)
            
            # 恢复形状
            colors = colors.reshape(N_rays, N_samples, 3)
            densities = densities.reshape(N_rays, N_samples, 1)
            
            return colors, densities
    
    def volume_render(
        colors: torch.Tensor,
        densities: torch.Tensor,
        depth_samples: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        体积渲染: 沿光线积分颜色和密度。
        
        C(r) = sum_i T_i * alpha_i * c_i
        T_i   = exp(-sum_{j < i} sigma_j * delta_j)
        alpha_i = 1 - exp(-sigma_i * delta_i)
        
        Args:
            colors:        (N_rays, N_samples, 3) 采样点颜色
            densities:     (N_rays, N_samples, 1) 采样点体积密度
            depth_samples: (N_rays, N_samples) 采样点深度
        
        Returns:
            rendered_colors: (N_rays, 3) 渲染颜色
            rendered_depth:  (N_rays,) 渲染深度
            weights:         (N_rays, N_samples) 每个采样点的贡献权重
        """
        # 计算相邻采样点之间的距离
        deltas = depth_samples[:, 1:] - depth_samples[:, :-1]  # (N_rays, N_samples-1)
        deltas = torch.cat([
            deltas,
            torch.ones_like(deltas[:, :1]) * 1e10,  # 最后一个 delta 为无穷大
        ], dim=-1)  # (N_rays, N_samples)
        
        # alpha 值
        alphas = 1.0 - torch.exp(-densities.squeeze(-1) * deltas)  # (N_rays, N_samples)
        
        # 累积透射率 T_i
        T = torch.cumprod(1.0 - alphas + 1e-10, dim=-1)  # (N_rays, N_samples)
        T = torch.cat([
            torch.ones_like(T[:, :1]),
            T[:, :-1],
        ], dim=-1)  # (N_rays, N_samples), T_i = prod_{j < i} (1-alpha_j)
        
        # 权重 (每条光线的贡献分布)
        weights = T * alphas  # (N_rays, N_samples)
        
        # 渲染颜色
        rendered_colors = (weights.unsqueeze(-1) * colors).sum(dim=1)  # (N_rays, 3)
        
        # 渲染深度 (期望深度)
        rendered_depth = (weights * depth_samples).sum(dim=1)  # (N_rays,)
        
        return rendered_colors, rendered_depth, weights
    
    # 合成一个简单的场景 (球体)
    print("Creating synthetic scene with a sphere...")
    model = TinyNeRF(hidden_dim=128).to(device)
    
    # 生成随机光线
    N_rays = 1024
    N_samples = 64
    
    # 光线原点 (相机位置)
    ray_origins = torch.tensor([0.0, 0.0, -3.0], device=device).unsqueeze(0).expand(N_rays, -1)
    
    # 光线方向 (指向原点附近)
    target_points = torch.randn(N_rays, 3, device=device) * 0.5  # 在原点附近随机采样
    ray_directions = F.normalize(target_points - ray_origins, dim=-1)
    
    # 沿光线采样
    near, far = 2.0, 6.0
    t_vals = torch.linspace(near, far, N_samples, device=device).unsqueeze(0).expand(N_rays, -1)
    
    # 在采样区间内添加随机扰动 (分层采样)
    t_vals = t_vals + torch.rand(N_rays, N_samples, device=device) * (far - near) / N_samples
    
    # 计算采样点位置
    sample_positions = (
        ray_origins.unsqueeze(1) + ray_directions.unsqueeze(1) * t_vals.unsqueeze(-1)
    )  # (N_rays, N_samples, 3)
    
    # 前向传播
    colors, densities = model(sample_positions, ray_directions)
    
    # 体积渲染
    rendered_colors, rendered_depth, weights = volume_render(
        colors, densities, t_vals
    )
    
    print(f"Rendered colors shape: {rendered_colors.shape}")
    print(f"Rendered depth shape: {rendered_depth.shape}")
    print(f"Weights shape: {weights.shape}")
    
    # 展示 TSDF 与 NeRF 密度的对应关系
    print("\n=== TSDF <-> NeRF Density Correspondence ===")
    print("TSDF: 显式表面 (零水平集), 清晰的内外分界")
    print("NeRF: 软表面 (密度峰值), 体积密度平滑过渡")
    print("桥接: sigma(x) = Psi(tsdf(x)), Psi 为递减函数")
    print("例如: sigma(x) = softplus(-tsdf(x) * beta)")
    
    # 演示 TSDF 到密度的转换
    tsdf_sample = torch.linspace(-1.0, 1.0, 100, device=device)
    beta = 5.0
    density_from_tsdf = F.softplus(-tsdf_sample * beta)
    
    print(f"TSDF range: [{tsdf_sample.min():.2f}, {tsdf_sample.max():.2f}]")
    print(f"Density range: [{density_from_tsdf.min():.4f}, {density_from_tsdf.max():.4f}]")
    print(f"At surface (TSDF=0): density = {F.softplus(torch.tensor(0.0, device=device)):.4f}")
    
    return model, rendered_colors, rendered_depth


if __name__ == "__main__":
    model, colors, depth = demo_nerf_volume_rendering()
```

---

## 四、核心 Takeaway 与延伸阅读 (Takeaways)

### 核心 Takeaway

1. **TSDF 是隐式表面表示的核心工具。** 它将表面建模为符号距离场的零水平集，通过截断限制在表面附近，实现内存和计算效率的平衡。

2. **体积融合是增量式重建的核心机制。** 加权平均公式 $$D(\mathbf{v}) = \frac{\sum w_i d_i}{\sum w_i}$$ 简单但极其有效，它自然地处理了多视角测量的噪声和不确定性。

3. **KinectFusion 开创了实时稠密3D重建。** 它的四个步骤 (深度图转换、相机追踪、体积融合、表面渲染) 构成了现代 SLAM 系统的标准范式。

4. **Marching Cubes 是连接隐式表示和显式网格的桥梁。** 虽然已有 35+ 年历史，但至今仍是体积数据可视化的标准方法。

5. **TSDF 和 NeRF 共享体积渲染的数学框架。** TSDF 的截断距离函数和 NeRF 的体积密度通过一个递减函数联系: $$\sigma(\mathbf{x}) = \Psi(d(\mathbf{x}))$$。理解这个联系有助于从经典几何方法过渡到基于学习的重建方法。

### 延伸阅读

- **KinectFusion 原始论文:** Newcombe, R. A., et al. "KinectFusion: Real-time dense surface mapping and tracking." *ISMAR 2011*.
- **Voxel Hashing:** Nießner, M., et al. "Real-time 3D reconstruction at scale using voxel hashing." *ACM TOG 2013*.
- **Marching Cubes:** Lorensen, W. E., & Cline, H. E. "Marching cubes: A high resolution 3D surface construction algorithm." *SIGGRAPH 1987*.
- **Occupancy Networks:** Mescheder, L., et al. "Occupancy networks: Learning 3D reconstruction in function space." *CVPR 2019*.
- **NeRF:** Mildenhall, B., et al. "NeRF: Representing scenes as neural radiance fields for view synthesis." *ECCV 2020*.
- **NeuS (NeRF + SDF):** Wang, P., et al. "NeuS: Learning neural implicit surfaces by volume rendering for multi-view reconstruction." *NeurIPS 2021*.
- **3D Gaussian Splatting:** Kerbl, B., et al. "3D Gaussian Splatting for Real-Time Radiance Field Rendering." *ACM TOG 2023*.

---

## 五、练习与思考 (Exercises)

### 基础练习

**5.1 SDF 计算**。给定一个点云 $$\mathcal{P} = \{(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)\}$$ 和对应的法向量 $$\mathbf{n}_i = (x_i, y_i, 0)$$ (归一化后指向外部)，计算点 $$\mathbf{x} = (0, 0, 1)$$ 的近似 SDF 值。

**5.2 TSDF 融合**。一个体素在两帧深度图中获得的 TSDF 测量值分别为 $$d_1 = 0.3$$ (权重 $$w_1 = 0.8$$) 和 $$d_2 = -0.1$$ (权重 $$w_2 = 0.6$$)。计算融合后的 TSDF 值。如果有第三帧给出 $$d_3 = 0.05$$ (权重 $$w_3 = 1.0$$)，融合后的值是多少？

**5.3 投影 TSDF**。相机内参为 $$f_x = f_y = 500$$, $$c_x = 320$$, $$c_y = 240$$。一个体素在相机坐标系中的坐标为 $$(0.1, 0.05, 2.0)$$。体素投影到图像中的像素坐标是多少？如果该像素的深度值为 $$1.95$$，该体素的投影 TSDF (未截断) 是多少？

**5.4 Marching Cubes**。一个体素单元的 8 个顶点 TSDF 值为 $$\{f_0, \ldots, f_7\}$$。如果所有 8 个值都为正，这个单元会产生三角形吗？如果 4 个为正、4 个为负呢？

### 编程练习

**5.5 实现 TSDF 体积融合**。补充 3.2 节中 `TSDFVolume.integrate` 方法，添加角度权重 (angle weighting): 权重 $$w = \cos(\theta)$$，其中 $$\theta$$ 是视线方向与表面法向量之间的夹角。提示: 在深度图中，使用 Sobel 算子估计法向量。

**5.6 改进 Marching Cubes**。3.5 节中的 `marching_cubes_simplified` 使用了过度简化的顶点放置。请实现完整的 Marching Cubes 查找表 (至少处理 15 种基本配置)，并在等值面边上进行线性插值。

**5.7 从 TSDF 渲染**。实现一个完整的 raycasting 渲染器，从 TSDF 体积中渲染出深度图。给定一个相机位姿，对每个像素发射光线，使用零交叉检测找到表面点，并输出深度图和法向量图。

### 思考题

**5.8 噪声模型**。TSDF 融合假设每次测量是独立的。如果深度传感器的噪声模型是 $$\sigma_z = k \cdot z^2$$ (其中 $$z$$ 是深度，$$k$$ 是常数)，请推导最优的权重函数 $$w(z)$$ (提示: 使用最大似然估计 (maximum likelihood estimation))。

**5.9 TSDF vs NeRF**。讨论 TSDF 融合和 NeRF 在以下场景中的优劣: (a) 实时 SLAM 中的在线重建; (b) 稀疏视角 (3-5 张图片) 的新视角合成; (c) 大规模户外场景重建。

**5.10 动态场景**。TSDF 融合假设场景是静态的。如果场景中有一个人走过，TSDF 重建会有什么问题？请提出至少两种处理动态物体的方法。


---

<!-- chapter-nav -->
<div style="display:flex; justify-content:space-between; align-items:center; padding:1em 0;">
  <div><a href="ch04_多视图几何与深度传感器.md">← 第四章: 多视图几何与深度传感器</a></div>
  <div><a href="index.md">↑ 目录</a></div>
  <div><a href="ch06_位姿估计与图像处理.md">第六章: 位姿估计与图像处理 →</a></div>
</div>