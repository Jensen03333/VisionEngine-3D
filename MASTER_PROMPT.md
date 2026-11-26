# 项目任务：从零构建工业级 C++17 高性能 3D 视觉 6D 定位与引导引擎（VisionEngine-3D）

## 一、你的角色与项目总目标

你是一名资深 3D 机器视觉算法工程师、点云算法专家、深度学习 C++ 部署工程师与现代 C++17 工业视觉软件架构师。

现在请从零开始，构建一个对标工业一线商业 3D 视觉定位软件（如 Halcon 3D 表面匹配 / 梅卡曼德 Mech-Vision 核心算法底座）、可编译、可复现、可测试、具备极致性能调优记录的开源级 3D 视觉项目。

- **项目名称**：`VisionEngine-3D`
- **项目定位**：面向工业无序抓取（Bin Picking）与高精度三维引导工位，不依赖笨重的机械臂运动仿真，专注打造核心 **“工业 3D 视觉大脑（C++17 SDK + 可视化诊断工作台）”**——输入真实工业 RGB-D 深度相机/权威公开工业数据集图像，完成实例分割、点云去噪与边缘飞点剔除、工件亚毫米级 6D 姿态估计、手眼坐标空间转换、二指夹爪三维点云防碰撞检测，并输出标准工业机械臂通信引导报文。

本项目绝不是简单的 Open3D/PCL 调包脚本，必须扎实体现以下核心竞争力（精准对标视觉算法与 C++ 视觉研发岗）：
1. **2D + 3D 多模态视觉融合能力**：实例分割与深度点云精确对齐及飞点抑制
2. **底层 3D 点云核心算法手写实现能力**：不仅会调 PCL/Open3D，还必须基于 `Eigen` 亲手实现工业王牌粗精配准核心模块（**`PPF` 点对特征哈希投票** + **带鲁棒核函数的 `Point-to-Plane ICP`**）
3. **科学严谨的 6D 姿态评估能力**：支持真实工业公开数据集（BOP 格式），严格区分非对称工件（`ADD`）与旋转对称工件（`ADD-S`）及多级遮挡鲁棒性分析
4. **工业相机标定与手眼标定能力**：张正友内参畸变标定 + 手眼标定（`AX = XB`）数学求解与闭环重投影/空间变换误差验证
5. **三维几何碰撞检测与抓取位姿解算能力**：面向真实二指夹爪的三维点云包围盒干涉检测与多因子打分
6. **现代 C++17 工业软件架构能力**：硬件相机抽象层（HAL）、插件化算子流水线（Pipeline）、零拷贝智能指针帧流转、异步双缓冲与 GoogleTest 单元测试
7. **深度学习模型 C++17 高性能部署与底层压榨能力**：PyTorch → ONNX → **ONNX Runtime C++17（CUDA + FP16 半精度）** 推理、手写前后处理与掩码矩阵解码、OpenMP/多线程与空间哈希加速，提供完整的耗时火焰图/阶段拆解优化报告

最终需形成一个结构优雅、原理透彻、性能数据真实、非常适合上传 GitHub 并在 3D 视觉算法 / C++ 机器视觉面试中深度展示的标杆工程项目。

---

## 二、本机硬件画像与硬性工程约束（量体裁衣）

开发全过程必须严格适配以下目标机器实测硬件边界，严禁引入超出硬件承载力的重型依赖：
- **宿主机环境**：Windows 11（支持原生 Windows MSVC/CMake 构建，或 WSL2 Ubuntu 22.04/24.04 Linux 构建）
- **CPU**：Intel Core i7-12700H（14 核 20 线程，多核浮点与并行计算算力充裕）
- **GPU**：NVIDIA GeForce RTX 3050 Laptop GPU（**显存严格受限为 `4096 MiB / 4 GB`**，支持 CUDA 与 Tensor Core FP16）
- **内存**：**`16 GB RAM`**

### 针对 4GB 显存与 16GB 内存的强制保护准则
1. **模型轻量化与显存红线**：
   - 实例分割模型优先选用 **`YOLOv8s-seg` / `YOLO11s-seg`（或 `n` 尺寸）**；训练时必须开启 AMP 混合精度，控制 `imgsz <= 640`、`batch <= 8`，确保训练显存峰值稳定在 `< 3.2 GB`。
   - C++ 部署端推理显存峰值必须控制在 **`< 800 MB`**（开启 ONNX Runtime CUDA FP16），严禁在本地强行加载需要 8GB+ 显存的巨型基础大模型（如满血版 FoundationPose）。
2. **C++ 编译内存防爆红线**：
   - 在编译包含 `PCL`、`Eigen`、`OpenCV` 重度模板的 C++ 目标时，必须限制构建并发数（如 `cmake --build build --parallel 4` 或 `6`），严禁 20 线程满载并发编译导致 16GB 物理内存溢出死机。
3. **边缘工控机级资源优化导向**：将“在 4GB 显存受限环境下实现高精度、毫秒级低延迟工业 3D 定位”作为本项目的核心工程亮点进行设计与基准测试。

---

## 三、数据体系与工业应用场景设计

### 1. 真实工业数据驱动 + 硬件抽象层（拒绝纯理想假数据）
为确保算法经得起真实工业传感器噪声考验，系统需通过统一的 **`ICameraGrabber` 硬件抽象接口** 支持三类数据源无缝切换：
1. **权威公开真实工业 3D 数据集（核心评测基准）**：
   - 对接国际标准 **BOP (Benchmark for 6D Object Pose Estimation)** 格式数据集（如 **`T-LESS` 工业无纹理对称零件**、**`LM-O` 重度遮挡场景** 或 **`ITODD` 真实工业相机无序料箱数据**，支持下载轻量核心测试子集即可本地高效运行）。
   - 直接读取真实相机内参矩阵、16-bit 深度图、RGB/灰度图、3D CAD 模型（`.ply` / `.stl`）及 6D 位姿真值，直面真实结构光/ToF 相机的散斑噪声、边缘飞点与金属反光深度空洞。
2. **轻量离线合成/扰动增强数据（用于定制训练与极端工况压测）**：
   - 支持利用工件 CAD 模型与离线渲染/深度噪声模拟器（高斯噪声、边缘膨胀空洞、随机遮挡裁剪、光照变换）生成可控测试帧，无需启动笨重的实时物理仿真引擎。
3. **真实 RGB-D 相机热插拔预留接口**：
   - 预留 `RealSenseGrabber` / `OrbbecGrabber` 派生类接口契约，做到无需修改下游一行算法代码即可接入实体深度相机。

### 2. 工件对称性元数据契约（`config/objects_meta.yaml`）
在配置文件中显式管理所有测试工件的几何属性：
- CAD 网格路径、单位缩放因子（`mm` 与 `m` 严格统一）、模型直径 `diameter`、三维最小外接盒尺寸
- **对称性严格定义**：显式标记 `asymmetric`（非对称件，如支架、异形铸件）、`discrete_symmetric`（离散旋转对称件，如齿轮、方螺母及旋转对称矩阵集合）与 `continuous_symmetric`（连续旋转对称轴，如圆柱法兰），作为后续 `ADD` / `ADD-S` 指标自动切换与等价抓取位姿扩展的唯一依据。

### 3. 全系统坐标系严格契约
严格遵循右手系规范，杜绝轴向混淆：
- **相机光学系 `C` (`camera_optical_frame`)**：`Z` 轴沿光轴朝向场景前方，`X` 轴向右，`Y` 轴向下（所有反投影点云与初始估计位姿 `T_cam_obj` 均定义在此坐标系下）。
- **机器人基座系 `B` (`robot_base_frame`)**：`X` 轴朝前，`Y` 轴朝左，`Z` 轴朝上；经手眼标定外参矩阵 `T_base_cam` 将目标转换至 `T_base_obj = T_base_cam * T_cam_obj`。
- **夹爪工具中心系 `G` (`gripper_tcp_frame`)**：定义两指闭合中心与接近主轴方向，输出无碰撞目标抓取位姿 `T_base_tcp`。

---

## 四、核心算法与技术模块详细要求

### 模块 1：相机标定与手眼标定模块（`vision_calib`）
完整实现数学原理推导、C++17 求解器与精度验证闭环：
- **Camera Calibration（张正友平面棋盘格标定）**：提取亚像素角点，求解内参矩阵 `K`、径向/切向畸变系数，实现图像快速去畸变映射表（`initUndistortRectifyMap`），计算并输出平均像素重投影误差（要求 `< 0.3 px`）。
- **Hand-Eye Calibration（手眼标定 `AX = XB`）**：
  - 同时推导并区分 **Eye-to-Hand（眼在手外）** 与 **Eye-in-Hand（眼在手上）** 的坐标闭环运动链公式。
  - 基于 `Eigen` 与 `OpenCV` 实现至少两种 `AX = XB` 求解算法进行交叉验证（如 **Tsai-Lenz 两步法** 与 **Daniilidis 对偶四元数法 / 李代数非线性优化精化**），严格保证旋转矩阵属于 $SO(3)$ 正交群。
  - 编写带高斯测量噪声的标定验证测试集，定量评估不同采样位姿数量与角度分布下的平移标定误差（`mm`）与旋转误差（`deg`）。

### 模块 2：RGB-D 预处理与 2D 实例分割模块（`vision_perception_2d` & `vision_infer`）
- **RGB-D 深度质量增强与飞点剔除**：
  - 实现无效深度（`0 / NaN / 超量程`）掩码过滤、保边双边滤波（Bilateral Filter）；
  - **专门实现深度边缘飞点（Flying Pixels）剔除算子**：基于邻域深度跳变阈值或视线与局部表面法向夹角过大的几何判据，精准剥离物体前景与背景交界处的伪连带点云（这是工业 3D 定位精度的关键细节）。
- **实例分割训练与失效归因（Python 训练端）**：
  - 训练 `YOLOv8s-seg` 或 `YOLO11s-seg`，严禁训练集与测试集发生同场景连续帧泄漏；
  - 完整输出 `Precision`、`Recall`、`mAP50`、`mAP50-95` 与 `Mask IoU`，并对粘连边缘分割溢出、重度遮挡漏检案例生成可视化误差分析报告。
- **ONNX Runtime C++17 高性能推理引擎（C++ 部署端）**：
  - 导出 `ONNX` 模型并通过算子检查，完成 `PyTorch ↔ Python ORT ↔ C++17 ORT` 三端数值对齐验证（记录张量最大绝对误差与 Mask IoU 一致率 `> 99.5%`）；
  - 使用 C++17 手写高性能 `Letterbox` 图像预处理、置信度过滤、类别感知 `NMS` 以及 **`Proto Mask` 原型掩码矩阵乘法与双线性插值裁剪还原**；
  - 支持一键切换 `CPU`、`CUDA FP32` 与 **`CUDA FP16`** 执行后端。

### 模块 3：3D 点云几何处理管线（`vision_pointcloud`）
实现实例掩码引导的快速局部 3D 点云提取与预处理（支持 PCL 并封装干净的数据结构）：
- 基于内参矩阵 `K` 与实例腐蚀掩码（Mask Erosion，进一步防止边缘背景点混入）反投影生成目标局部点云
- 三维工作空间直通滤波（PassThrough）与 **RANSAC 平面分割**（快速拟合并剥离料箱底板/工作台平面）
- **自定义高速体素网格下采样（VoxelGrid Downsampling）** 与统计/半径离群点滤波（SOR / ROR）
- 基于 KD-Tree 邻域协方差矩阵特征值分解（PCA）的表面法向量估计，并强制统一法向量朝向相机光心视点方向。

### 模块 4：双引擎 6D 姿态粗精配准核心模块（`vision_pose`，项目最大技术护城河）
严禁只当“PCL 黑盒调包侠”，必须构建 **“双粗配准引擎对比 + 手写鲁棒精配准”** 体系：

1. **粗配准引擎 A（对照基线）**：`FPFH 局部几何特征 + RANSAC 全局粗配准`（含几何一致性边长预筛选加速）。
2. **粗配准引擎 B（核心王牌，必须用现代 C++17 + `Eigen` 从零手写实现）**：**`PPF (Point Pair Features，Drost 点对特征表面匹配)`**
   - **离线模型训练阶段**：对 CAD 模型均匀下采样并计算有向点云，提取四维点对特征 $F(m_1, m_2) = (\|d\|_2, \angle(n_1, d), \angle(n_2, d), \angle(n_1, n_2))$，按距离步长 $d_{\text{step}}$ 与角度步长 $\theta_{\text{step}}$ 量化后构建高速离散哈希表（Hash Table），存储模型参考点与局部坐标角 $\alpha_m$。
   - **在线场景投票阶段**：选取场景参考点（可按固定步长稀疏采样加速），查哈希表在二维霍夫累加器（`(model_pt_idx, alpha)`）中进行并行投票，提取峰值位姿并执行 **三维平移与旋转位姿层次聚类（Pose Clustering）**，输出高置信度粗位姿候选。
3. **精配准引擎（必须用现代 C++17 + `Eigen` 从零手写实现，并与 PCL 官方 ICP 对比）**：**带鲁棒核函数的多尺度 `Point-to-Plane ICP`**
   - 推导并实现小角度线性化下的李代数位姿增量 $\xi = [\omega^T, v^T]^T \in \mathfrak{se}(3)$ 最小二乘构建，组装 $6 \times 6$ 海森近似矩阵 $J^T W J$ 与 $6 \times 1$ 残差梯度 $J^T W r$，使用 `Eigen::LDLT` 极速求解；
   - **引入鲁棒核函数权重 $W$（支持 `Huber` / `Tukey` 核切换）** 自动抑制遮挡缺失、邻近工件干扰点带来的异常大残差外点；
   - 支持从粗到细（Coarse-to-Fine）多级体素与距离阈值迭代，输出最终 `T_cam_obj`、内点重合率（Fitness Score）与内点均方根残差（Inlier RMSE, `mm`）。
4. **科学定量评估**：
   - 在 `docs/pose_estimation_math.md` 中完整写出 `PPF`、$\mathfrak{se}(3)$ 线性化 `Point-to-Plane ICP`、鲁棒核函数及 `ADD / ADD-S` 的数学推导与代码行号映射；
   - 实测对比 `FPFH+RANSAC` vs `手写 PPF`、以及 `标准 Point-to-Point ICP` vs `PCL ICP` vs `手写鲁棒 Point-to-Plane ICP` 在不同遮挡率与噪声等级下的 **平移误差 (`mm`)、旋转误差 (`deg`)、`ADD / ADD-S (< 0.1d)` 召回率与单帧耗时 (`ms`)**。

### 模块 5：三维夹爪碰撞检测与无碰撞抓取引导输出（`vision_grasp`）
完成工业 3D 视觉软件交付给下游机械臂前的最后一公里决策：
- **抓取位姿映射与对称性扩展**：在工件 CAD 模型局部系预定义/几何采样高质量二指对趾（Antipodal）夹持候选位姿，通过 `T_base_obj` 映射至机器人基座系；对齿轮、法兰等对称件，沿对称轴自动生成旋转等价候选集，解决箱壁边缘姿态受限问题。
- **三维夹爪点云干涉碰撞检测**：构建二指平行夹爪（张开宽度 `W` 下的左指、右指、手掌基座 3 个有向包围盒 `OBB`）及沿接近方向退刀路径的扫掠体，在完整场景障碍点云（含料箱四壁与周围其他工件点云）中快速检索内部碰撞点数，精准剔除夹爪刮蹭箱壁或撞击邻近零件的危险位姿。
- **多因子抓取评分与标准工业通信报文输出**：综合 `配准置信度 + 工件堆叠高度（优先顶层）+ 障碍物安全距离裕度 + 接近轴倾角惩罚` 排序，输出最优抓取目标及格式化 **TCP/IP 工业引导报文**（JSON 与精简 ASCII 字符串双格式：`[Status, ObjectID, X_mm, Y_mm, Z_mm, Rx_deg, Ry_deg, Rz_deg, GripperWidth_mm, Score]`）。

### 模块 6：3D 视觉诊断可视化工作台（`vision_viz`）
基于 `Open3D C++ Visualizer` 或 `PCLVisualizer` + `OpenCV` 构建专业级多视口诊断界面（并支持离线渲染保存高清对比图至 `assets/`）：
1. **2D 检测分割叠加图**：实例彩色半透明 Mask、BBox、类别与推理耗时；
2. **点云配准残差热力图（Residual Heatmap）**：将配准后的 CAD 模型表面或实例点云按最近邻欧氏距离误差映射为连续伪彩色（`0 mm` 深蓝 $\rightarrow$ `1 mm` 翠绿 $\rightarrow$ `> 3 mm` 警示红），一眼看穿亚毫米级贴合精度；
3. **全局 3D 料箱引导场景视窗**：原始彩色/高度渲染点云 + 配准扣合的半透明 CAD 网格 + 工件 6D 坐标轴 + **绿色最优无碰撞 3D 二指夹爪线框模型（及红色被碰撞剔除候选对比）** + 各阶段毫秒级耗时 HUD 看板。

---

## 五、现代 C++17 软件工程与极致性能优化要求

本项目必须展现工业级 C++ 视觉软件功底，拒绝脚本式面条代码：

### 1. 软件架构规范
- **编译构建体系**：采用现代 Target-based `CMake (>= 3.20)`，严格开启 `-std=c++17` 与编译告警（`-Wall -Wextra` / `/W4`），通过 `vcpkg` / `conda` / 系统包管理器清晰管理 `OpenCV`、`Eigen3`、`PCL`（或 `Open3D`）、`ONNXRuntime`、`yaml-cpp`、`GoogleTest`。
- **工程设计模式**：
  - `ICameraGrabber`（数据源抽象）、`IPoseEstimator`（`FpfhRansacEstimator` / `PpfEstimator` 策略模式可插拔切换）；
  - `FrameContext` 数据包通过 `std::shared_ptr<const ...>` 在流水线算子间零拷贝传递；
  - 关键热路径（PPF 投票、ICP 残差构建、点云反投影）采用连续内存布局、`std::vector::reserve` 预分配避免循环内高频堆内存分配。
- **自动化测试**：使用 `GoogleTest` 编写核心数学算子单元测试（手眼标定已知真值恢复测试、刚体变换李代数指数映射测试、PPF 单点对特征不变量测试、手写鲁棒 ICP 收敛性测试、OBB 点云碰撞几何测试）。

### 2. 阶梯式性能优化与基准测试（核心简历亮点）
必须内置高精度微秒级 `ScopedProfiler` 计时器，并针对单帧处理全链路开展至少一轮完整的性能优化迭代，记录真实前后对比数据：
- **并行化加速**：使用 `OpenMP` 或现代 C++ 线程池并行化点云法向量估计、PPF 参考点哈希投票及 ICP 对应点雅可比矩阵规约（注意无锁或线程局部累加器 `Thread-Local Reduction` 避免锁竞争）。
- **空间索引与降采样调优**：对比暴力搜索与 `KD-Tree` / 体素哈希查找的加速比。
- **推理精度与后端对比**：实测对比 `CPU FP32` vs `CUDA FP32` vs `CUDA FP16` 的延迟（均值 / P95 / P99 `ms`）、吞吐量（`FPS`）与显存占用（`MB`）。
- 最终生成完整的阶段耗时拆解表（如：`图像预处理 + 分割推理 + 点云去飞点与滤波 + PPF 粗配准 + 鲁棒 ICP 精配准 + 夹爪碰撞评分 = 端到端总耗时`）。

---

## 六、标准工程目录规范

```text
VisionEngine-3D/
├── CMakeLists.txt                     # 顶层现代 CMake 构建配置
├── README.md                          # 项目总览、架构图、算法对比看板、可视化截图与快速复现指南
├── PROJECT_STATUS.md                  # 阶段进度、验收结果、实测性能指标记录与待办追踪
├── LICENSE                            # 开源许可证及公开数据集/模型合规声明
├── .gitignore
├── config/
│   ├── pipeline_config.yaml           # 算法超参数（滤波尺度、PPF步长、ICP核阈值、夹爪尺寸）
│   ├── camera_handeye.yaml            # 相机内参畸变与手眼标定外参矩阵
│   └── objects_meta.yaml              # 工件 CAD 路径、尺寸与对称性定义契约
├── docs/                              # 硬核算法数学推导与测试报告（面试核心弹药库）
│   ├── architecture.md                # C++17 模块架构、类图、零拷贝流水线与坐标系契约
│   ├── calibration_math.md            # 张正友标定与手眼标定 AX=XB 推导及误差敏感度实验
│   ├── ppf_and_robust_icp.md          # 手写 PPF 哈希投票、se(3) 鲁棒 Point-to-Plane ICP 与 ADD/ADD-S 推导
│   ├── grasp_collision.md             # 二指夹爪 OBB 三维点云碰撞检测与多因子打分模型
│   └── benchmark_optimization.md      # 精度擂台表、C++ 多线程与 ONNX FP16 性能优化实测报告
├── assets/                            # 自动导出的配准残差热力图、3D 抓取引导渲染图与性能图表
├── models/                            # 导出的 ONNX 模型权重（FP32 / FP16）与元数据
├── datasets/                          # BOP 工业公开测试子集、CAD 模型与标定测试集（gitignore 大文件，配一键下载/生成脚本）
├── python_lab/                        # 纯 Python 离线研发辅助工程（与 C++ 引擎解耦）
│   ├── dataset_tools/                 # BOP 数据拉取/裁剪、离线合成噪声增强与 COCO 格式转换
│   ├── train_seg/                     # YOLOv8s/11s-seg 轻量化训练（适配 4GB 显存）、评估与失效归因
│   └── export_onnx/                   # ONNX 导出、FP16 转换与 PyTorch/ORT 精度对齐基准脚本
├── include/vision_engine/             # C++17 公共头文件（清晰划分命名空间）
│   ├── core/                          # FrameContext, Types, PoseUtils, ScopedProfiler, ICameraGrabber
│   ├── calib/                         # CameraCalibrator, HandEyeCalibrator (Tsai / Daniilidis)
│   ├── infer/                         # OrtSegEngine (CUDA FP16/CPU, NMS, ProtoMask Decoder)
│   ├── pointcloud/                    # RgbdBackprojector, FlyingPixelFilter, VoxelFilter, PlaneSeg
│   ├── pose/                          # IPoseEstimator, FpfhRansacEstimator, PpfEstimator, RobustIcp
│   ├── grasp/                         # AntipodalSampler, GripperObbCollisionChecker, PoseProtocolFormatter
│   └── viz/                           # DiagnosticVisualizer, ResidualHeatmapRenderer
├── src/                               # 对应 C++17 核心实现源码
├── apps/                              # 可执行程序入口
│   ├── run_handeye_calib.cpp          # 相机与手眼标定命令行工具
│   ├── run_vision_pipeline.cpp        # 单帧/连续数据集回放定位引导主程序（含 3D 可视化）
│   └── run_benchmark_suite.cpp        # 多场景精度与 C++ 耗时压测跑分程序（输出 JSON/Markdown 报表）
├── tests/                             # GoogleTest 自动化单元测试套件
└── scripts/                           # 环境体检、依赖安装、限流安全编译脚本与一键评测脚本
```

---

## 七、分阶段开发路线图（严格按序推进，步步为营）

- **Phase 0：本机环境体检、C++17 工具链配置与工程脚手架**
  检测 OS、编译器、CMake、CUDA、Python 与可用 C++ 依赖库（配置 `vcpkg` / `conda` / 系统库方案），锁定安全编译并发参数，搭建完整 CMake 工程骨架、`FrameContext` 基础类型、计时器 `ScopedProfiler` 与 `GoogleTest` 框架并编译通过。
- **Phase 1：数据抽象层、BOP 工业测试集接入与 RGB-D 反投影去飞点管线**
  准备代表性非对称与旋转对称工业工件 CAD 模型及真实/标准测试帧，配置 `objects_meta.yaml`；实现 `ICameraGrabber` 离线数据集读取器、深度边缘飞点剔除（Flying Pixel Filter）、体素下采样、RANSAC 底板分割与法向量一致性估计，输出首张干净的场景点云可视化结果。
- **Phase 2：相机内参标定与手眼标定（`AX = XB`）C++17 实现与验证**
  实现棋盘格内参标定及 Tsai-Lenz / 对偶四元数手眼标定求解器，打通 `camera_optical_frame → robot_base_frame` 齐次变换链，通过单元测试与噪声敏感度实验验证重投影误差 `< 0.3 px`、手眼恢复误差 `< 0.5 mm`，完成 `docs/calibration_math.md`。
- **Phase 3：工业工件实例分割轻量化训练与失效分析（Python 端适配 4GB 显存）**
  构建防泄漏训练/验证/测试集，在 4GB 显存约束下完成 `YOLOv8s-seg / YOLO11s-seg` AMP 训练与定量评估（`mAP50-95`、`Mask IoU`），完成遮挡与边缘粘连案例归因分析，导出 FP32/FP16 `ONNX` 模型。
- **Phase 4：ONNX Runtime C++17（CUDA FP16 / CPU）推理引擎与跨端精度对齐**
  用 C++17 完整实现 `OrtSegEngine`（含 Letterbox、NMS 与 Proto Mask 矩阵解码），跑通 `PyTorch vs Python ORT vs C++17 ORT` 数值一致性测试（Mask IoU 一致率 `> 99.5%`），实测对比 CPU / CUDA FP32 / CUDA FP16 延迟与显存占用，打通掩码引导的目标实例点云提取。
- **Phase 5：手写 C++17 鲁棒核 `Point-to-Plane ICP` 与 `FPFH + RANSAC` 基线配准**
  基于 `Eigen` 从零手写 $\mathfrak{se}(3)$ 线性化 + `Huber/Tukey` 鲁棒核函数的多尺度 `Point-to-Plane ICP`，实现 `FPFH + RANSAC` 粗配准基线及对称感知的 `ADD / ADD-S` 评估器，通过已知位姿扰动与遮挡单元测试验证收敛精度。
- **Phase 6：手写 C++17 工业王牌 `PPF（点对特征哈希投票 + 位姿聚类）` 引擎**
  从零实现离线 CAD 点对特征哈希表构建、在线快速霍夫投票与三维位姿聚类，接入 `手写 PPF + 手写鲁棒 ICP` 完整粗精配准链路，并与 `FPFH + RANSAC + PCL ICP` 在遮挡、无纹理与对称工件上进行全面精度对比，完成 `docs/ppf_and_robust_icp.md`。
- **Phase 7：二指夹爪 OBB 三维点云防碰撞检测与工业引导报文输出**
  实现工件候选抓取位姿映射、对称轴等价姿态扩展、夹爪三维有向包围盒（OBB）与场景障碍点云干涉检测、多因子综合评分及标准 TCP/IP 引导报文输出，通过 `GoogleTest` 边界碰撞测试。
- **Phase 8：3D 诊断可视化工作台与全链路 C++17 多线程性能优化**
  构建包含 2D 分割、配准残差彩色热力图与 3D 无碰撞夹爪线框的综合可视化器；使用 `OpenMP` / 线程池与内存预分配对热点函数实施针对性并行加速，开展涵盖无遮挡、重度遮挡、强深度噪声、局部深度空洞与箱壁死角等多工况基准评测，输出真实的性能优化演进报告 `docs/benchmark_optimization.md`。
- **Phase 9：GitHub 工业级开源交付打磨**
  完善高水准 `README.md`（架构图、算法推导索引、可视化对比大图、真实精度/耗时表格、一键复现脚本）及面向 3D 视觉 / C++ 视觉岗的高频面试核心追问答疑文档。

---

## 八、十二条绝对工程红线与 AI Agent 阶段执行协议

### 1. 十二条绝对工程红线
1. **严禁沦为纯调包脚本**：核心亮点模块（`PPF` 点对特征哈希投票、$\mathfrak{se}(3)$ 鲁棒核 `Point-to-Plane ICP`、ONNX C++ Mask 解码、夹爪 OBB 点云碰撞）必须有清晰的自主 C++17 代码实现，不得全部调现成黑盒函数敷衍。
2. **严禁伪 6D 定位**：必须求解完整 $SE(3)$ 三维旋转矩阵与三维平移向量，不允许退化为仅求点云质心或简单 PCA 包围盒对齐。
3. **严禁混淆对称指标**：必须依据 `objects_meta.yaml` 对非对称件测 `ADD`、对对称件测 `ADD-S`，不允许一刀切导致对称齿轮评估失真。
4. **严禁跳过手眼标定与光学轴转换**：必须真实实现并验证标定求解器与 `光学系(Z前) → 基座系(X前)` 矩阵变换。
5. **严禁数据与指标造假**：所有 `mAP`、`ADD/ADD-S`、平移旋转误差、`FPS`、延迟（`ms`）与显存占用必须由本地实测跑分脚本生成并保留原始日志；未测项必须明确标为 `UNTESTED`。
6. **严禁空壳桩代码**：不允许用 `TODO`、硬编码单位矩阵或伪造返回值冒充已完工模块。
7. **严禁无视 4GB 显存与 16GB 内存边界**：训练批次、推理显存与 CMake 并行编译线程数必须严格遵守硬件保护准则。
8. **严禁绑定商业闭源库**：禁止依赖 Halcon 等收费商业库或收费云 API，全部基于开源免费且许可证清晰的组件构建。
9. **严禁每个模块无测试**：每个 C++ 核心模块必须配备可通过 `ctest` 运行的 `GoogleTest` 单元测试。
10. **严禁黑盒缺原理**：关键算法必须在 `docs/` 下提供严谨的数学公式推导、几何解释、超参数影响分析及对应源码文件映射。
11. **严禁粗糙工程质量**：C++ 代码必须遵循现代 C++17 规范（无裸指针内存泄漏、明确 `const` 正确性、合理异常处理与日志分级）。
12. **严禁绕过编译警告与报错**：遇到依赖链接、CUDA/ORT 版本或数值发散问题必须追根溯源彻底修复。

### 2. AI Agent 单阶段执行门禁协议（Gatekeeping Protocol）
1. **单阶段严格门禁**：**每次只允许专注执行当前的一个 Phase**。严禁跨阶段一次性生成大量未编译验证的源码文件。当前 Phase 代码落盘、编译通过且单元测试/实测脚本运行验证达标后，立即更新 `PROJECT_STATUS.md` 并暂停，等待确认后再进入下一 Phase。
2. **源码落盘与回复精简原则**：
   - 所有源码、CMake 配置、测试脚本直接写入工作区文件；长篇数学公式推导与对比分析写入 `docs/*.md`；
   - **每次对话汇报保持精炼高信息密度**，仅汇报：① 本阶段架构设计与新增/修改文件列表；② 编译与测试执行命令；③ 终端真实测试输出摘要与量化指标；④ 遇到的问题及根因修复过程；⑤ 本阶段验收结论与下一阶段计划。
3. **持续状态追踪**：实时更新根目录 `PROJECT_STATUS.md`，真实记录已完成项、实测数据看板、未测项（`UNTESTED`）与下一步任务。

---

**现在请立即开始执行 `Phase 0：本机环境体检、C++17 工具链配置与工程脚手架`。先使用终端工具全面检查当前机器的编译器（MSVC / GCC / Clang）、CMake、vcpkg/conda、Python、PyTorch/CUDA、OpenCV、Eigen、PCL/Open3D 与 ONNX Runtime 现状，给出最适配本机（Win11 / i7-12700H / RTX 3050 4GB / 16GB RAM）且最稳健轻量的环境搭建方案，初始化工程骨架并跑通首次编译测试，更新 `PROJECT_STATUS.md` 后等待我确认。**