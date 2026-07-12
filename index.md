# COMS 4733: 计算机器人学 (Computational Aspects of Robotics)

> **原课程**: COMS 4733 Computational Aspects of Robotics, Columbia University, Spring 2023
> **主讲**: Prof. Shuran Song
> **中文翻译版**: 含详细数学推导与 PyTorch 实现代码

## 课程简介

本课程系统介绍**计算机器人学 (Computational Aspects of Robotics)** 的核心算法与数学基础，涵盖感知 (Perception)、规划 (Planning)、控制 (Control) 与学习 (Learning) 四大模块。课程从坐标变换与位姿表示出发，逐步深入到多视图几何、3D 重建、CNN 视觉、路径规划、操作臂运动学、触觉感知、抓取、强化学习、模仿学习、语言引导机器人学等前沿主题。

本中文版的特点：
- **完整数学推导**: 每个公式从第一性原理出发，无跳步
- **PyTorch 代码实现**: 所有算法配有可运行的 Python/PyTorch 代码
- **中英术语对照**: 核心术语首次出现时标注英文，附有统一术语表
- **论文精读**: 经典论文的方法论解读与实验分析

## 目录

### 第一部分: 基础与感知 (Foundations & Perception)

| 章节 | 标题 | 内容 |
|------|------|------|
| 1 | [课程导论](ch01_课程导论.md) | 计算机器人学概述、数学基础、PyTorch 入门 |
| 2 | [坐标变换与位姿表示](ch02_坐标变换与位姿.md) | SO(3)/SE(3)、旋转矩阵、欧拉角、四元数、李代数 |
| 3 | [相机模型与图像形成](ch03_相机模型与图像形成.md) | 针孔相机模型、内参/外参、畸变模型、相机标定 |
| 4 | [多视图几何与深度传感器](ch04_多视图几何与深度传感器.md) | 对极几何、本质矩阵、基础矩阵、三角测量、立体视觉 |
| 5 | [3D 重建与 TSDF 融合](ch05_3D重建与TSDF融合.md) | SDF/TSDF、体积融合、KinectFusion、Marching Cubes |
| 6 | [位姿估计与图像处理](ch06_位姿估计与图像处理.md) | PnP、ICP、RANSAC、卷积、边缘检测、特征匹配 |

### 第二部分: 学习与感知 (Learning & Perception)

| 章节 | 标题 | 内容 |
|------|------|------|
| 7 | [基于学习的 2D 视觉 CNN](ch07_基于学习的2D视觉CNN.md) | CNN 基础、ResNet、目标检测、语义分割、U-Net |
| 8 | [基于学习的 3D 视觉](ch08_基于学习的3D视觉.md) | PointNet、DGCNN、VoteNet、NeRF、3D Gaussian Splatting |
| 9 | [仿真环境与机器人定义](ch09_仿真环境与机器人定义.md) | 物理引擎、URDF、域随机化、Sim-to-Real、可微仿真 |

### 第三部分: 规划与控制 (Planning & Control)

| 章节 | 标题 | 内容 |
|------|------|------|
| 10 | [路径规划基础](ch10_路径规划基础.md) | 构型空间、碰撞检测、Minkowski 和、距离场 |
| 11 | [基于搜索的规划](ch11_基于搜索的规划.md) | BFS/DFS、Dijkstra、A*、Weighted A*、ARA*、D* Lite、JPS |
| 12 | [基于采样的路径规划](ch12_基于采样的路径规划.md) | PRM、RRT、RRT-Connect、RRT*、Informed RRT* |
| 13 | [机器人操作臂与运动学](ch13_机器人操作臂与运动学.md) | DH 参数、正运动学、逆运动学、Jacobian、奇异性 |

### 第四部分: 交互与操作 (Interaction & Manipulation)

| 章节 | 标题 | 内容 |
|------|------|------|
| 14 | [触觉感知](ch14_触觉感知.md) | GelSight、光学触觉、滑移检测、触觉伺服、多模态融合 |
| 15 | [抓取](ch15_抓取.md) | 形封闭/力封闭、抓取质量、GraspNet、Dex-Net |
| 16 | [基于学习的规划与决策](ch16_基于学习的规划与决策.md) | MDP、Q-learning、DQN、策略梯度、Actor-Critic、MPC |
| 17 | [模仿学习与自监督学习](ch17_模仿学习与自监督学习.md) | BC、DAgger、IRL、GAIL、SimCLR、CURL |

### 第五部分: 前沿主题 (Advanced Topics)

| 章节 | 标题 | 内容 |
|------|------|------|
| 18 | [强化学习](ch18_强化学习.md) | PPO、SAC、TD3、HER、离线 RL (CQL)、安全 RL |
| 19 | [足式机器人与运动控制](ch19_足式机器人与运动控制.md) | ZMP、LIPM、SLIP、步态生成、RL 运动控制 |
| 20 | [语言引导的机器人学](ch20_语言引导的机器人学.md) | CLIP、VLM、LLM 规划、RT-1/RT-2、VLA 模型 |
| 21 | [家用机器人](ch21_家用机器人.md) | 移动操作、语义建图、长时程任务、可变形物体操作 |

## 资源

- [中英术语对照表](glossary.md)
- [原课程网站](https://sites.google.com/view/coms4733-sp2023/home)

## 使用方式

本书设计为在 GitHub Pages 上发布，使用 Jekyll + kramdown + MathJax 3 渲染数学公式。本地阅读时，推荐使用支持 LaTeX 数学公式的 Markdown 编辑器 (如 VS Code + Markdown Preview Enhanced)。

## 引用

如果本书对您的研究有帮助，请引用原课程：

```
@misc{song2023coms4733,
  title={COMS 4733: Computational Aspects of Robotics},
  author={Shuran Song},
  year={2023},
  institution={Columbia University}
}
```