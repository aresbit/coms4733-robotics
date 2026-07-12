# 中英术语对照表 (Glossary)

> 本书翻译遵循此表，确保术语一致性。每个术语首次出现时标注 `中文 (English)`。

## 数学基础

| English | 中文 |
|----------|------|
| coordinate frame | 坐标系 |
| pose | 位姿 |
| transformation matrix | 变换矩阵 |
| homogeneous coordinates | 齐次坐标 |
| rotation matrix | 旋转矩阵 |
| translation vector | 平移向量 |
| quaternion | 四元数 |
| Euler angles | 欧拉角 |
| Lie group | 李群 |
| Lie algebra | 李代数 |
| singular value decomposition (SVD) | 奇异值分解 |
| eigenvalue | 特征值 |
| eigenvector | 特征向量 |
| gradient | 梯度 |
| Hessian matrix | Hessian 矩阵 |
| Jacobian matrix | Jacobian 矩阵 |
| covariance matrix | 协方差矩阵 |
| probability density function | 概率密度函数 |
| Gaussian distribution | 高斯分布 |
| conditional probability | 条件概率 |
| maximum likelihood estimation | 最大似然估计 |
| maximum a posteriori | 最大后验估计 |
| expectation-maximization (EM) | 期望最大化 |

## 感知 (Perception)

| English | 中文 |
|----------|------|
| camera intrinsic | 相机内参 |
| camera extrinsic | 相机外参 |
| pinhole camera model | 针孔相机模型 |
| epipolar geometry | 对极几何 |
| essential matrix | 本质矩阵 |
| fundamental matrix | 基础矩阵 |
| stereo vision | 立体视觉 |
| structure from motion (SfM) | 运动恢复结构 |
| SLAM | 同时定位与建图 |
| point cloud | 点云 |
| voxel grid | 体素网格 |
| TSDF (Truncated Signed Distance Function) | 截断符号距离函数 |
| depth sensor | 深度传感器 |
| RGB-D camera | RGB-D 相机 |
| LiDAR | 激光雷达 |
| convolution | 卷积 |
| feature map | 特征图 |
| receptive field | 感受野 |
| anchor box | 锚框 |
| non-maximum suppression (NMS) | 非极大值抑制 |
| IoU (Intersection over Union) | 交并比 |
| segmentation | 分割 |
| object detection | 目标检测 |
| instance segmentation | 实例分割 |
| semantic segmentation | 语义分割 |
| panoptic segmentation | 全景分割 |

## 规划 (Planning)

| English | 中文 |
|----------|------|
| configuration space (C-space) | 构型空间 |
| collision detection | 碰撞检测 |
| graph search | 图搜索 |
| Dijkstra's algorithm | Dijkstra 算法 |
| A* search | A* 搜索 |
| RRT (Rapidly-exploring Random Tree) | 快速探索随机树 |
| PRM (Probabilistic Roadmap) | 概率路线图 |
| trajectory optimization | 轨迹优化 |
| cost function | 代价函数 |
| heuristic | 启发式函数 |
| admissible heuristic | 可采纳启发式 |

## 运动学与控制 (Kinematics & Control)

| English | 中文 |
|----------|------|
| forward kinematics | 正运动学 |
| inverse kinematics (IK) | 逆运动学 |
| degree of freedom (DoF) | 自由度 |
| Denavit-Hartenberg (DH) parameters | DH 参数 |
| end-effector | 末端执行器 |
| Jacobian | Jacobian 矩阵 |
| manipulability | 可操作度 |
| singularity | 奇异点 |
| null space | 零空间 |
| PID control | PID 控制 |
| impedance control | 阻抗控制 |
| admittance control | 导纳控制 |

## 学习 (Learning)

| English | 中文 |
|----------|------|
| supervised learning | 监督学习 |
| self-supervised learning | 自监督学习 |
| imitation learning | 模仿学习 |
| reinforcement learning (RL) | 强化学习 |
| policy | 策略 |
| value function | 价值函数 |
| Q-function | Q 函数 |
| Markov decision process (MDP) | 马尔可夫决策过程 |
| reward function | 奖励函数 |
| discount factor | 折扣因子 |
| Bellman equation | Bellman 方程 |
| policy gradient | 策略梯度 |
| actor-critic | Actor-Critic 方法 |
| exploration vs exploitation | 探索与利用 |
| deep Q-network (DQN) | 深度 Q 网络 |
| proximal policy optimization (PPO) | 近端策略优化 |
| soft actor-critic (SAC) | 软 Actor-Critic |
| domain randomization | 域随机化 |
| sim-to-real transfer | 仿真到真实迁移 |

## 机器人系统 (Robot Systems)

| English | 中文 |
|----------|------|
| manipulator | 操作臂 |
| end-effector | 末端执行器 |
| gripper | 夹爪 |
| tactile sensor | 触觉传感器 |
| forward dynamics | 正动力学 |
| inverse dynamics | 逆动力学 |
| locomotion | 运动/步态 |
| gait | 步态 |
| zero moment point (ZMP) | 零力矩点 |
| grasping | 抓取 |
| caging | 囚笼约束 |
| form closure | 形封闭 |
| force closure | 力封闭 |
| URDF (Unified Robot Description Format) | 统一机器人描述格式 |
| MuJoCo | MuJoCo 物理引擎 |
| PyBullet | PyBullet 物理仿真 |