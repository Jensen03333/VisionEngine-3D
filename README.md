# VisionEngine-3D

面向料箱无序抓取的 **C++17 RGB-D 视觉 SDK 与诊断工作台**。输入一幅配准的彩色／深度图、相机参数和工件 CAD，输出机器人基座系下的二指抓取位姿、开口与评分。没有可用候选时也会发送一条完整的无抓取报文。项目以 T-LESS 实拍数据复现从分割到引导的全链路，标定求解另外使用 DS1 实拍棋盘和机器人记录。[阶段验收](PROJECT_STATUS.md) · [算法面试指南](docs/interview_guide.md) · [数据出处](datasets/README.md)

Windows x64 全新 Release 构建通过 **100/100 项 CTest** 和 **13 项 Python 回归**。完整链路使用预测掩码，在同一帧保存六维位姿、每个候选的碰撞证据和两种协议输出。[最终 CTest 日志](reports/phase9/ctest.log) · [发布复现记录](reports/phase9/reproduction.log)

## 从一帧深度图到抓取坐标

```mermaid
flowchart LR
  source["RGB-D 采集或 BOP 回放"] --> frame["core · 只读 FrameContext"]
  frame --> infer["infer · ONNX 实例分割"]
  frame --> cloud["pointcloud · 清洗与反投影"]
  infer --> pose["pose · 实例点云与六维配准"]
  cloud --> pose
  cad["CAD 与对称性目录"] --> pose
  cad --> grasp["grasp · 二指接触与扫掠 OBB"]
  pose --> grasp
  frame --> obs["完整视场有效深度点"]
  obs --> grasp
  calib["calib · 相机至基座变换"] --> grasp
  grasp --> wire["TCP · JSON 或 ASCII"]
  grasp --> viz["viz · 诊断工作台与 PNG"]
  infer --> viz
  pose --> viz
```

图中两条点云路径有不同职责。配准可腐蚀掩码、去除离群点并降采样。碰撞查询保留原始有效深度中的目标面、邻件、底板和箱壁。默认离线基座是 BOP 工作台世界系，接入实体工位时由固定手眼外参或逐帧同步外参给出 `T_base_cam`。[模块与数据所有权](docs/architecture.md) · [坐标链](docs/calibration_math.md)

```mermaid
flowchart TD
  rgbd["同步 RGB-D 与预测实例"] --> init["PPF 粗配准"]
  init --> refine["鲁棒点到平面 ICP"]
  refine --> valid{"有收敛位姿？"}
  valid -->|有| expand["CAD 接触对与等价抓取姿态"]
  expand --> sweep["沿接近方向扫掠左指、右指和手掌"]
  sweep --> clear{"有通过碰撞门限的候选？"}
  clear -->|有| score["按内点比例、高度、裕度和接近角排序"]
  score --> ok["Status 1 · 基座位姿、开口和得分"]
  clear -->|无| empty["Status 0 · 其余字段清零"]
  valid -->|无| empty
```

抓取入口只读预测掩码和估计位姿。官方工件位姿与可见掩码用于独立评测。输出十字段 `Status, ObjectID, X_mm, Y_mm, Z_mm, Rx_deg, Ry_deg, Rz_deg, GripperWidth_mm, Score`，TCP 以 CRLF 分帧。工程内使用米，长度与角度在序列化时转为毫米与度。[协议与碰撞几何](docs/grasp_collision.md) · [三帧报文及逐候选记录](reports/phase7/guidance.jsonl)

## 实拍诊断

以下三张 1920 × 1080 图由发布程序在 T-LESS 场景 14、帧 000002 生成。原始输入、预测和配准残差可以逐帧对应。[工作台与色标](docs/diagnostics.md) · [帧数据](reports/phase8/render/guidance.jsonl)

**分割**　左侧是原始 RGB，右侧是原生 ONNX 解码的实例掩码、框、类别、分数与耗时。

![T-LESS 帧 000002 原始 RGB 与实例分割叠加](assets/phase8/segmentation.png)

**配准**　左侧叠加工件 23 的观测点和已配准 CAD，右侧显示 1,999 个观测点到 CAD 表面采样的最近邻距离。平均 2.78 mm，P95 为 16.01 mm。红色集中区保留了局部贴合偏差。

![工件 23 的 CAD 对齐与毫米制最近邻残差热力图](assets/phase8/residuals.png)

**抓取**　绿色候选的观测净距为 4.73 mm。右侧红色候选有 261 个深度点进入带保护余量的扫掠体。同一帧 60 个候选中，9 个通过、51 个剔除。

![最佳绿色夹爪与扫掠路径产生碰撞的红色夹爪](assets/phase8/guidance.png)

## 实测精度

| 验证任务 | 样本与口径 | 结果 |
| --- | --- | --- |
| 相机与手眼 | DS1 独立留出 432 个角点，已知真值及标称噪声下的手眼恢复 | 平均重投影 0.1112 px，手眼 48/48 小于 0.5 mm。DS1 实拍闭环 RMS 为 7.54 mm／0.571°。[标定记录](docs/calibration_math.md) |
| 实例分割 | 按采集场景隔离的 113 张测试图，400 个目标 | Mask mAP50 **31.03%**，mAP50–95 **19.81%**，工作点 P/R **42.75%／28.75%**。重遮挡实例检出 0/30。[原始指标](reports/phase3/metrics.json) |
| 受控六维恢复 | CAD 已知真值，3 个种子 × 3 个裁切率 × 3 个噪声水平 | 手写 PPF + 鲁棒 ICP **27/27**，最大平移误差 0.14214 mm、最大旋转误差 0.29611°。[逐工况记录](reports/phase6/acceptance.json) |
| 实拍六维召回 | 三帧共 21 个目标，ADD 或 ADD-S < 0.1 倍直径 | 官方掩码下，FPFH + RANSAC + PCL ICP **5/21**，PPF + 鲁棒 ICP **12/21**。后者使用预测掩码为 **5/21**。[同帧、同模型对照](docs/ppf_and_robust_icp.md) |
| 抓取与通信 | 三帧真实深度，逐像素独立穷举核验 120 个候选 | 帧 2、253 各 9 个候选通过，均输出工件 23。帧 493 无有效位姿，输出状态 0。TCP 回环收到 3 条 JSON 和 1 条 ASCII。[独立核验](reports/phase7/acceptance.json) |

实拍位姿误差和已知真值恢复分别统计。实拍官方掩码返回的 16 个精配准解中，平移中位误差为 5.594 mm。实体相机／机械臂联调、绝对定位精度与抓取成功率为 `UNTESTED`。[逐项验收边界](PROJECT_STATUS.md)

## 实测延迟与显存

i7-12700H、16 GB 内存、RTX 3050 Laptop 4 GB，MSVC 19.44 Release。冻结优化前二进制，预热三帧后重复同三帧六轮。CUDA FP32 从内存中 RGB-D 到双格式报文的 18 对结果逐字段一致。墙钟含分割、深度、配准和碰撞，绘图、读盘与网络传输另计。[逐帧原始数据与计时边界](docs/benchmark_optimization.md)

| 路径 | 优化前 | 优化后 |
| --- | ---: | ---: |
| PPF 粗配准均值 | 48.27 ms | 25.47 ms |
| 鲁棒 ICP 均值 | 262.49 ms | 42.15 ms |
| 碰撞、打分与报文均值 | 80.27 ms | 83.68 ms |
| 全链均值 | 504.58 ms | **206.99 ms** |
| 全链 P95／P99 | 897.01／918.41 ms | **308.25／309.94 ms** |
| 全链吞吐 | 1.98 FPS | **4.83 FPS** |

全链实测提速 **2.44×**。同一 ORT 图在基线运行中的单帧前向最高达 133.12 ms，运行波动也计入墙钟比值。热点的 C++ 改动包括独立分块法向估计、每线程复用 PPF 投票表、ICP 小矩阵分块规约及精确一近邻查询。[并行实现与五工况压测](docs/benchmark_optimization.md)

发布前从另一组全新构建目录复跑相同协议，参考内核 **508.90 ms**，优化内核 **209.62 ms**，提速 **2.43×**。实拍召回与受控恢复也完成了独立复验。[发布验收摘要](reports/phase9/acceptance.json) · [本轮逐帧原始记录](reports/phase9/after.jsonl)

| 独立分割进程，113 张留出图 | 平均 ms | P95 ms | P99 ms | FPS | 进程显存峰值 MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 114.07 | 125.98 | 137.47 | 8.77 | 0.00 |
| CUDA FP32 | 15.50 | 16.67 | 18.22 | 64.53 | 256.57 |
| CUDA FP16 | 12.79 | 13.74 | 14.05 | 78.20 | 195.75 |
| CUDA FP16 + FP32 前景复核 | 31.11 | 38.92 | 40.03 | 32.14 | 384.50 |

纯 CUDA FP16 相对 PyTorch FP32 仅 236/270 个实例通过严格 Mask IoU > 0.995 门槛。CPU FP32、CUDA FP32 和前景复核模式均为 269/269。此项一致性与模型在真实标注上的 mAP 分别计算。[严格逐实例判定](reports/phase4/self-audit/acceptance.json) · [四后端原始计时与采样](reports/phase8/inference)

## 一键编译与复现

在 Windows x64 的项目根目录执行。需 VS 2022 桌面 C++ 工具、Windows SDK、CMake、Ninja、兼容 CUDA 12 的 NVIDIA 驱动及可创建 OpenGL 上下文的桌面会话。完整性能复现用到 GPU。首次运行需要网络和可调用的 `conda.exe`，或通过 `-Python` 与 `-OpenCVDir` 提供已安装的 CUDA Python 环境和 OpenCV 4 原生 SDK。默认两路编译，可用 `-Jobs 1` 降低内存占用。[工具链与版本](docs/environment.md)

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_delivery.ps1 -Jobs 2
```

脚本准备数据和依赖，在 `build/delivery/reference`、`build/delivery/release` 分别配置和构建参考与优化内核，执行 CTest、Python 回归、三帧抓取与回环、五工况压测、四后端推理、原生渲染及 21 个实拍目标与 27 组已知真值的配准对照。本次运行的原始数据和三张 PNG 写入 `build/delivery/evidence/reports` 与 `build/delivery/evidence/assets`，重算报告为 `build/delivery/evidence/benchmark_optimization.md`。仓库内保存交付时的测量，后续复现写入各自构建目录。[一键脚本](scripts/run_delivery.ps1) · [最终构建与测试](reports/phase9)

打开交互工作台可复用已编译的发布程序。数字键 `0` 显示总览，`1`、`2`、`3` 聚焦三个视图，`A/D`、`W/S` 旋转，`+/-` 缩放，`Esc` 退出。只需离线图片时，保留 `--diagnostics` 参数即可。

```powershell
. .\scripts\opencv_toolchain.ps1
$opencv = Enter-VisionOpenCV
.\build\delivery\release\run_vision_pipeline.exe --frame 2 --backend cpu --workbench --diagnostics build\view --output build\view
```

`--grasp` 运行无界面的生产引导。`--base-camera` 可传入米制基座外参，`--tcp-host`、`--tcp-port`、`--wire-format json` 或 `ascii` 可向指定接收端发送。省略网络参数时，双格式报文和逐候选几何记录保存在本地。更换夹爪时需给出实物尺寸与安装外参。[夹爪配置](config/pipeline_config.yaml) · [SDK 接口](include/vision_engine/grasp/guidance.hpp)

## 算法与代码入口

| 核心问题 | 推导、代码与验证 |
| --- | --- |
| RGB-D、内存所有权、各模块输入输出 | [SDK 架构](docs/architecture.md) · [深度清洗与法向](docs/phase1_pointcloud.md) |
| 光学系到机器人基座 | [Zhang 内参、手眼与误差敏感度](docs/calibration_math.md) |
| 实例掩码如何跨后端复现 | [数据与训练](docs/phase3_segmentation.md) · [原生解码与精度审计](docs/phase4_inference.md) |
| 全局假设、鲁棒精化与对称评估 | [FPFH + RANSAC、SE(3) 与 ADD/ADD-S](docs/pose_estimation_math.md) · [PPF 与鲁棒 ICP](docs/ppf_and_robust_icp.md) |
| 接近路径能否容纳两指与手掌 | [抓取与碰撞](docs/grasp_collision.md) · [3D 诊断](docs/diagnostics.md) |
| 如何复算每个性能与质量指标 | [基准与原始数据](docs/benchmark_optimization.md) · [面试追问与答法](docs/interview_guide.md) |

原创 C++ SDK 使用 MIT。T-LESS 图像、CAD 和相应衍生图遵循 CC BY 4.0，DS1 标定数据来自 USDA。随附 Ultralytics 衍生模型保留 AGPL-3.0 许可。各上游库及数据的署名见各自说明。[SDK 许可](LICENSE) · [第三方依赖](third_party/README.md) · [数据署名](datasets/README.md) · [模型许可](models/LICENSE-AGPL-3.0.txt)
