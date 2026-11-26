# SDK 架构与坐标契约

`VisionEngine::core` 是一个 C++17 静态库。采集方把同一时刻、同一像素网格的颜色与深度缓冲区移交给 `FrameContext`，后续算子按值传递 `FrameContext::Ptr`。只读句柄共享帧的所有权。最后一个句柄释放后，两块缓冲区随帧销毁。可运行的最小消费者位于 [core_smoke.cpp](../apps/core_smoke.cpp)。

## 帧契约

| 字段 | 表示与约束 |
| --- | --- |
| `sequence`、`capture_time` | 数据源提供的帧号和相对于该源时基的纳秒时间戳。缺少时刻时设 `has_capture_time=false`，BOP 测试帧采用此表示。跨相机对时由采集侧处理。 |
| 颜色 | 连续逐行 `RGB8` 或 `Gray8`。`RGB8` 的通道顺序为 R、G、B。 |
| 深度 | 连续逐行 `uint16_t`，和颜色共用 `width × height` 网格。构造帧时保留原始零值。 |
| 深度单位 | `z_m = raw × meters_per_depth_unit`。采集方提供有限正比例，单位为米／刻度。BOP 读取器将毫米／刻度换算为米／刻度。 |
| 内参 | `K` 的三行分别为 `(fx, skew, cx)`、`(0, fy, cy)`、`(0, 0, 1)`。焦距为正，参数均须有限。裁剪后主点允许落在像幅外。 |
| 光学系 | 右手系，X 向右、Y 向下、Z 向前。后续 `T_a_b` 表示将 b 系坐标变换到 a 系。 |

构造函数先校验元数据、长度乘法和两块栅格的实际大小，再移动向量。非法帧抛出 `std::invalid_argument`，尺寸乘法溢出抛出 `std::length_error`。验证失败时调用者仍持有原始存储。发布成功后，生产者须结束通过旧指针写入缓冲区的操作。SDK 的公开访问器只返回只读引用。[帧接口](../include/vision_engine/core/frame_context.hpp) · [构造与校验](../src/core/frame_context.cpp) · [所有权和边界测试](../tests/frame_context_test.cpp)

`ScopedProfiler` 在构造时读取 `steady_clock`，在析构时向调用者的独立槽位写入带小数的微秒时长。作用域异常退出也会写回。每个并行任务使用自己的槽位，计时热路径无需互斥锁、堆分配或 I/O。微秒是输出单位，硬件时钟分辨率由平台决定。[计时器](../include/vision_engine/core/scoped_profiler.hpp) · [单调性、嵌套和异常测试](../tests/scoped_profiler_test.cpp)

## 构建边界

| 目标 | 依赖 | 作用 |
| --- | --- | --- |
| `vision_core`／`VisionEngine::core` | Eigen 标头、Threads | 帧和内参、采集接口、两帧容量的异步预取 |
| `vision_core_smoke` | `VisionEngine::core` | 发布一帧 2×2 人工测试栅格并校验两块存储地址 |
| `vision_core_tests` | `VisionEngine::core`、GoogleTest | CTest 单独发现和运行各个测试用例 |
| `vision_pointcloud`／`VisionEngine::pointcloud` | core、yaml-cpp | 参数解析、深度清洗、反投影、平面与法向估计 |
| `vision_bop`／`VisionEngine::bop` | pointcloud、LodePNG、yaml-cpp | BOP 采集、可见掩码、CAD 与对称性配置 |
| `run_vision_pipeline`、`vision_phase1_tests` | bop，测试还依赖 GoogleTest | 真实数据回放、文件输出、几何和读盘回归验证 |
| `vision_calib`／`VisionEngine::calib` | core、Eigen、OpenCV core／imgproc／calib3d | 亚像素棋盘、内参与畸变、手眼与固定棋盘的联合精化、光学系到基座的刚体变换 |
| `run_handeye_calib`、`vision_calib_tests` | calib，命令行另用 imgcodecs 和 yaml-cpp，测试另用 GoogleTest | 图像采集清单、配对位姿、YAML 和 JSON 读写、GoogleTest 数值及退化测试 |

实际回放从 `ICameraGrabber` 取得只读帧，场景与实例分支共享同一幅清洗后的深度。实例编号和位姿标注保留在数据读取层，几何拟合接收点云和配置。[Phase 1 算法与验证](phase1_pointcloud.md)

标定模块复用 `CameraIntrinsics`。对眼在手上的相机，调用方提交与图像同步的 `T_base_tcp` 和标定所得 `T_tcp_cam`，顺次左乘 `T_cam_obj`。对固定相机，直接左乘 `T_base_cam`。`transform` 产出米制完整 `T_base_obj`。DS1 示例将记录法兰视作 TCP。夹爪闭合中心相对实际法兰的工具偏置需在对应硬件上确定。[两种坐标链推导](calibration_math.md) · [第 0 帧实际输出](../reports/phase2/base_object.json)

## 运行图、对象生命周期与坐标流

```mermaid
classDiagram
  ICameraGrabber <|-- BopGrabber
  ICameraGrabber <|-- BufferedGrabber
  ICameraGrabber --> FrameContext
  Session --> OrtSegEngine
  Session --> PoseReplay
  PoseReplay --> IPoseEstimator
  IPoseEstimator <|-- FpfhRansacEstimator
  IPoseEstimator <|-- PpfEstimator
  PoseReplay --> RobustIcp
  Session --> CollisionScene
  Session --> Decision
```

`guidance::Session` 是生产回放的进程级状态。构造时载入一次 ORT、五个模型的采样与 PPF 哈希索引，并预生成 CAD 接触模板。在同一帧中，检测结果、各实例的稠密观测点、粗精配准结果与抓取决定拥有各自的输出缓冲。`FrameContext::Ptr` 让多个消费者共享只读采集缓冲。掩码缩放、深度清洗、坐标变换与降采样会生成新的数据，这些分配在对应阶段计时内。[采集与帧](../include/vision_engine/core/camera_grabber.hpp) · [端到端会话](../apps/guidance_replay.hpp) · [实现](../apps/guidance_replay.cpp)

| 目标／入口 | 输入 → 输出 | 生命周期与故障行为 |
| --- | --- | --- |
| `VisionEngine::infer` | 彩色帧 → 类别、置信度、原图框与逐实例掩码 | ORT 会话按进程复用。加载时核验张量契约，CUDA 和 CPU 使用同一套 C++ 后处理。[接口](../include/vision_engine/infer/ort_seg_engine.hpp) |
| `VisionEngine::pose` | 米制 CAD 有向点、相机系观测点 → `T_cam_obj` | `IPoseEstimator` 可切换 PPF 与 FPFH + RANSAC。精化给出收敛、重叠不足、退化等显式状态。[接口与状态](../include/vision_engine/pose/registration.hpp) |
| `VisionEngine::grasp` | 已收敛位姿、对称性、完整障碍云、`T_base_cam` → 有序候选及双格式报文 | 每帧障碍点仅建一次 KD 树。每个候选保留三维位姿、开口、碰撞计数、裕度和分数，供工作台及独立复算读取。[接口](../include/vision_engine/grasp/guidance.hpp) |
| `VisionEngine::viz` | 帧、预测、拟合、同一抓取决定和计时 → 三个视图 | 可选 CMake 目标，输出图片或打开工作台。选中实例、姿态和红绿状态直接来自引导结果。[接口](../include/vision_engine/viz/diagnostics.hpp) |
| `run_vision_pipeline` | 数据集、后端、相机安装与输出参数 → 单帧或序列 | `--grasp` 运行生产链。`--pose` 单独评测粗精配准。离线默认写文件，只有显式指定 TCP 地址才发送。[主程序](../apps/run_vision_pipeline.cpp) |
| `run_optimization_benchmark` | 固定三帧、同一 CAD、五类工况和种子 → JSONL | 每个进程先热身，逐帧保存阶段时间、姿态与引导几何，准确率与延迟可独立重算。[计时程序](../apps/run_optimization_benchmark.cpp) |

**单位与输入边界。** `T_A_B` 作用在 B 系列向量上。CAD 表面、场景和所有内部平移使用米，出线前转换为毫米和度。离线 BOP 相机记录提供世界到相机的变换，取逆得到 `T_base_cam`。实机应读取安装标定与同步机器人位姿。官方工件位姿和掩码仅供对照评测。实际抓取路径只使用预测实例，障碍点取整幅有效深度，能保留分割漏掉的几何。[BOP 读取](../src/io/bop.cpp) · [抓取坐标链](grasp_collision.md)

**并行与确定性。** `geometry_blocks` 按输入规模选择 1–4 个连续块。`parallel_blocks` 等待各块结束后在调用线程重新抛出异常。各块拥有独立累加器和工作缓冲。ICP 按固定块序归约下三角正规方程，PPF 按场景参考点序合并，检测框和抓取在分数相同时有固定次序。编译开关 `VE_PARALLEL_KERNELS` 切换参考与优化几何路径。固定分块能保证同一可执行程序的归约顺序，跨构建比较保留浮点容差。[并行实现](../src/core/parallel.cpp) · [异常传播与规模测试](../tests/parallel_test.cpp) · [配对数据](benchmark_optimization.md)
