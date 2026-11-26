# VisionEngine-3D 阶段记录

**2026-11-26 · Phase 7、8、9 已按顺序完成本地交付。** 两次全新 Windows x64 Release 构建各通过 100/100 项 CTest。原始任务书的 SHA-256 与附件备份一致。Phase 4 纯 CUDA FP16 的逐实例严格一致性仍低于门槛，两个 FP32 后端及带前景复核的后端通过。[交付入口](README.md) · [最终 CTest](reports/phase9/ctest.log) · [Phase 4 严格判定](reports/phase4/self-audit/acceptance.json)

## Phase 9 发布构建与复现

从空的参考、发布构建目录运行一键脚本，使用本机缓存并校验过的数据、模型和 SDK。发布构建启用标定、原生推理、冻结模型测试、PPF／鲁棒 ICP、官方 PCL 对照、夹爪与 Open3D／OpenCV 工作台。MSVC 19.44、Ninja Release 双作业，112 个构建步骤，编译和链接 0 错误、0 告警。最终参考路径 CTest 80/80 通过，发布路径 CTest **100/100 通过，4.79 s**，另有 **13 项 Python 回归通过**。两项新增的 GoogleTest 验证并行块数约束、异常传播及退出前完成所有分块。[配置](reports/phase9/configure.log) · [编译](reports/phase9/build.log) · [CTest](reports/phase9/ctest.log) · [Python](reports/phase9/python-tests.log) · [全程输出](reports/phase9/reproduction.log)

| 独立复验 | 发布构建实测 |
| --- | --- |
| 同三帧重复六轮，参考内核与优化内核各 18 次 | **508.90 → 209.62 ms，2.43×**。两种格式均一致，逐候选位姿最大元素差约 $10^{-13}$。[参考原始记录](reports/phase9/before.jsonl) · [优化后记录](reports/phase9/after.jsonl) |
| 真实与受控配准，重新运行原生求解 | PPF + 鲁棒 ICP 使用官方掩码 12/21、预测掩码 5/21。三种种子与九个裁切噪声组合共 27/27 恢复成功。官方掩码下 FPFH + RANSAC + PCL ICP 为 5/21。[逐例输出](reports/phase9/pose-cases.jsonl) · [预测链](reports/phase9/pose-predicted.json) |
| 抓取、坐标链与传输 | 120 个候选独立核对。本地 TCP 收到 3 条 JSON 与 1 条 ASCII。另向基座 X 注入 10 mm 位移，固定外参和逐帧同步外参均得到相同的 10 mm 报文变化。错误单位被拒绝并保全上一条发布记录。[独立回放核验](reports/phase9/grasp.json) |
| 原生推理、诊断和 GitHub 文档 | 四个后端分别跑相同 113 张图。三张 1920 × 1080 PNG 由发布程序重新导出。实际启动交互窗口并定时关闭。README 的架构、数据流以及 SDK 类关系三图均用 Mermaid 11.12.0 在本地浏览器成功渲染。[推理采样摘要](reports/phase9/inference-summary.json) · [窗口冒烟](reports/phase9/workbench.log) · [图表检验](reports/phase9/mermaid.json) |

`scripts/run_delivery.ps1` 会准备原生依赖，分别构建参考和优化路径，重建原始报告与诊断图。仓库收录按摘要校验的四个基础依赖归档、两个 ONNX 和训练权重，数据按清单获取。README 嵌入的三张实图保留 Phase 8 计时快照。数学与代码映射覆盖深度、标定、掩码、六维位姿、对称评价、碰撞与可视化。现场精度边界见下方阶段总表。GitHub 私有仓库为 [Jensen03333/VisionEngine-3D](https://github.com/Jensen03333/VisionEngine-3D)，默认分支为 `main`。[复现脚本](scripts/run_delivery.ps1) · [架构](docs/architecture.md) · [诊断](docs/diagnostics.md) · [性能与原始数据](docs/benchmark_optimization.md) · [面试指南](docs/interview_guide.md) · [发布验收摘要](reports/phase9/acceptance.json)

## Phase 8 诊断工作台与实测优化

Open3D 0.19.0 与 OpenCV 4.10 的 C++ 工作台已在本机创建 OpenGL 上下文，运行多视口预览并实际导出三张 1920 × 1080 PNG。首版三维抓屏出现空白，定位到视角换算前几何包围盒尚未初始化。修复后检查两块视口的像素方差、绿红夹爪颜色、图像尺寸及 SHA-256。Qt 平台插件从选用的 OpenCV SDK 定位。全量 CTest 98/98 通过，4.88 s。[分割](assets/phase8/segmentation.png) · [残差](assets/phase8/residuals.png) · [夹爪](assets/phase8/guidance.png) · [实拍运行](reports/phase8/render/guidance.jsonl) · [CTest](reports/phase8/build/ctest.log)

先实测原实现并保存二进制、配置与源码指纹，再启用有界 OpenMP、线程局部投票与 ICP 规约、缓存复用、余弦量化和专用一近邻查询。同三帧六轮共 18 对，CUDA FP32 从 RGB-D 到报文的热态均值 **504.58 → 206.99 ms，2.44×**。PPF **48.27 → 25.47 ms**，ICP **262.49 → 42.15 ms**。18 对报文逐字段一致，五类工况三颗种子与五种整帧扰动已运行。113 帧独立进程复测得到 CPU、CUDA FP32、纯 CUDA FP16、复核模式的均值分别为 **114.07、15.50、12.79、31.11 ms**，进程显存峰值分别为 **0、256.57、195.75、384.50 MB**。[优化前指纹](reports/phase8/before-fingerprints.json) · [实测报告与原始数据](docs/benchmark_optimization.md) · [成图与配对核验](reports/phase8/acceptance.json)

## Phase 7 二指抓取与 TCP 输出

开发前完整复读原始任务书与阶段记录，核对公开头文件、实现、构建选项与测试。原 Phase 0–6 Release 全量 CTest 88/88 通过，4.87 s。恢复了与 GPU ORT 匹配的 cuDNN DLL 搜索路径，并保留纯 FP16 的历史精度例外。[前序完整复验](reports/phase7/prior-build/ctest.log) · [逐实例精度审计](reports/phase4/self-audit/acceptance.json)

原生回放从分割器预测出发，仅对精配准收敛的实例生成 CAD 对趾抓取，使用逐帧 BOP 世界系作为离线基座。实拍帧 2、253 各得到 60 个候选，各有 9 个通过、51 个碰撞剔除，均选中工件 23。帧 493 无收敛姿态，发出状态 0。完整深度分别提供 386,684、382,134、223,994 个障碍点。独立 NumPy 全像素穷举复核 120 个候选的碰撞点数、裕度与分数，重建两个最优报文的 SE(3)。实际 TCP 回环接收三条 JSON 与一条 ASCII。MSVC Release 两路增量构建 39 步，未见编译告警，CTest 96/96 通过，5.30 s。实体控制器与夹紧执行为 UNTESTED。[原始报文与候选矩阵](reports/phase7/guidance.jsonl) · [独立核验](reports/phase7/acceptance.json) · [CTest](reports/phase7/build/ctest.log) · [原理与接口](docs/grasp_collision.md)

根目录 `MASTER_PROMPT.md` 已与原始附件逐字节比较，共 28,912 字节。两者 SHA-256 均为 `0940188AEC80D496EABA14B41EC163B5963362F1D518CB3FB7A97A226E796460`。Git 对该文件禁用行尾转换。恢复 Phase 0 后先在当前目录以两路并发完成 MSVC Release 构建，CTest **13/13 通过，0.24 s**，冒烟程序报告 `same_storage=true`，随后开始 Phase 1。[原文](MASTER_PROMPT.md) · [备份比对](reports/phase1/master-backup.json) · [复验 CTest](reports/phase0/current-root/ctest.log) · [冒烟](reports/phase0/current-root/smoke.log)

## Phase 6 手写 PPF 与三种 ICP 的配对验证

C++17/Eigen 实现有向 CAD 四维点对哈希、线程局部二维霍夫投票、平移与四元数测地角的完全链接层次聚类，以及双向空间验证。五个 CAD 在 PPF 回放读首帧前完成索引，每个保存 356,154–358,130 个有效有序点对。SDK 可返回各候选的位姿、票数、独立参考点数和覆盖率。生产入口 `--pose-engine ppf` 把首选交给鲁棒点到平面 ICP。另实现标准 Kabsch 点到点 ICP，比较程序实际调用官方 PCL 1.14.1。Windows 导入表显示对比程序链接了 `pcl_registration.dll`，生产回放只需要项目原有运行时。[PPF](src/pose/ppf.cpp) · [点到点 ICP](src/pose/point_icp.cpp) · [PCL 适配](apps/pcl_icp.cpp) · [PE 导入表](reports/phase6/native-imports.json) · [参数与推导](docs/ppf_and_robust_icp.md)

### 真实无纹理工件

场景 14 的帧 2、253、493 共 21 个真值实例。每个实例复用同一份可见掩码点云，两种粗引擎分别求初值，每种初值各交给三种精配准。召回分母含失败实例。误差列为有返回位姿的中位数，转角列使用完整 SO(3) 角。对称件按 ADD-S 计分，因此可能出现较大原始转角和较小表面距离。时间包含本实例实际尝试的粗、精配准，不含索引、深度清洗、掩码和评价。[逐例矩阵、误差及耗时](reports/phase6/comparison.jsonl) · [按对称性、可见率和帧分组](reports/phase6/acceptance.json)

| 官方可见掩码配准路径 | 返回位姿 | ADD 或 ADD-S < 0.1d | 平移 mm | 转角 ° | ADD 或 ADD-S mm | 配准均值 ms/实例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FPFH + RANSAC 粗配准 | 11 | 6/21 | 17.267 | 121.189 | 10.038 | 20.46 |
| PPF 粗配准 | 19 | 13/21 | 6.953 | 174.761 | 5.397 | 15.44 |
| FPFH + RANSAC → 标准点到点 | 6 | 4/21 | 17.738 | 152.029 | 8.158 | 114.74 |
| FPFH + RANSAC → 官方 PCL | 11 | 5/21 | 21.597 | 131.626 | 12.133 | 156.66 |
| FPFH + RANSAC → 鲁棒点到平面 | 10 | 7/21 | 17.530 | 151.152 | 7.474 | 67.28 |
| PPF → 标准点到点 | 11 | 9/21 | 3.435 | 178.398 | 2.823 | 140.95 |
| PPF → 官方 PCL | 19 | 12/21 | 12.480 | 173.627 | 6.411 | 228.43 |
| PPF → 鲁棒点到平面 | 16 | **12/21** | **5.594** | 163.055 | **5.798** | **87.77** |

PPF + 鲁棒 ICP 的帧内配准时间分别为 **688.86、630.06、524.21 ms**，平均 **614.38 ms/帧**。FPFH + RANSAC + 官方 PCL 对应 **906.69、1775.96、607.28 ms**，平均 **1096.64 ms/帧**。这两条链在非对称／离散对称／连续对称组分别命中 **1/6、9/12、2/3** 和 **0/6、4/12、1/3**。PPF + 鲁棒 ICP 在可见率低于 30%、30% 至低于 70%、至少 70% 的三个区间分别为 **0/1、1/4、11/16**。帧 2 的实例 0（工件 19）粗配准达标，精配准达到迭代上限，最终没有发布位姿，故精配准召回由 13 降至 12。[生产入口官方掩码回放](reports/phase6/ppf-official.json) · [三帧 CAD 投影](assets/phase6/tless_registration.png)

预测路径只向程序提供 RGB、深度和相机参数。CPU 分割器输出 8 个实例，其中 6 个按同类掩码 IoU ≥ 0.5 与真值一对一匹配，PPF + 鲁棒 ICP 的最终召回为 **5/21（23.81%）**。独立 NumPy/SciPy 复算与 C++ 报告的最大差异为平移 **4.33×10⁻¹⁰ mm 以内**、转角 **4.29×10⁻¹⁰° 以内**、ADD／ADD-S **1.63×10⁻¹⁰ mm 以内**。[预测回放](reports/phase6/ppf-predicted.json) · [独立审计](reports/phase6/independent-audit.log)

### 遮挡、噪声与收敛判据

非对称 CAD 22 的模型与观测独立采样。三颗种子覆盖单侧裁切 0%、35%、60%，光轴噪声标准差 0、0.35、0.8 mm 的九种组合，全部含邻近干扰点。PPF + 鲁棒 ICP 从全局初值出发 **27/27** 达到 ADD 门限，并全部满足平移 < 0.5 mm、转角 < 1°。最大平移 **0.14214 mm**、最大转角 **0.29611°**、最大 ADD **0.19971 mm 以内**。同批观测上 FPFH + RANSAC + 官方 PCL 命中 **9/27**，九次命中均在零裁切组。将三种 ICP 改为共用已知扰动初值（4.1231 mm、6.8755°），标准点到点、官方 PCL、鲁棒点到平面分别命中 **9/27、9/27、27/27**。受控法向来自 CAD，实拍法向由深度估算。[受控采样](apps/benchmark_scene.hpp) · [原生配对程序](apps/run_phase6_comparison.cpp) · [27 次逐例证据](reports/phase6/comparison.jsonl)

官方 PCL 的 `hasConverged()` 可在达到迭代上限时返回真。报告保留同一次 `align()` 按原生判据返回的位姿和是否耗尽预算，另用 `pcl_strict` 统计最细层满足收敛判据时的结果。真实 FPFH + PCL 路径中，有 8/11 个原生位姿在末层达到预算，严格口径返回 3 个、命中 3/21。表中主列采用官方原生口径。GoogleTest 用一个迭代预算验证两种读数，并用穷举最近邻核验该步返回的几何残差。[适配器](apps/pcl_icp.cpp#L20) · [回归测试](tests/pcl_icp_test.cpp#L10)

### 编译、资源与复现

全新目录用 MSVC 19.44 x64、C++17、Ninja Release 两路并发，启用姿态、PCL 对照、标定、推理和发布模型回归。配置 **11.269 s**，96 步编译／链接 **67.875 s**，编译警告 **0**。串行 CTest **88/88 通过，5.42 s**，Python 单测 **13/13 通过**，核验 36 个数据文件。仅开启姿态的独立几何构建通过 **55/55 项 GoogleTest，1.91 s**。新增测试覆盖点对不变性、滚转边界、线程数一致性、不同空间位置、同位置半周对称解、退化输入、两个点到点实现及 PCL 的预算终止。MSVC 稳定排序的临时存储与 Eigen 候选对齐不兼容，改用原地排序。固定尺寸 SVD 的编译期条件在解包的 Eigen 3.4.0 中按 C++17 处理。[完整构建日志](reports/phase6/build/build.log) · [CTest](reports/phase6/build/ctest.log) · [独立几何构建](reports/phase6/geometry-build/ctest.log) · [Python 单测](reports/phase6/python-tests.log) · [数据核验](reports/phase6/dataset.log)

配准运行于 CPU，本阶段参考实现使用两个 PPF 工作线程。配对原生进程观测峰值工作集 **123.68 MiB**，采样期间系统可用物理内存最低 **4.70 GiB**。独立复查从原始逐例位姿重建了汇总指标与 PCL 两种终止口径。实体工位绝对精度、其他场景的泛化召回和 Linux 构建为 `UNTESTED`。Phase 7–9 已按用户后续指示连续执行，各阶段另有独立验收记录。[内存原始采样](reports/phase6/resources.json) · [实测终端输出](reports/phase6/run.log) · [复现脚本](scripts/run_phase6.ps1)

```powershell
.\scripts\run_phase6.ps1 -Jobs 2 -BuildDir build/phase6-signoff
```

## Phase 5 六维粗配准、鲁棒 ICP 与对称感知评估

新增 `VisionEngine::pose`。CPU 上的 FPFH + RANSAC 从有向 CAD 和实例点云估计完整 `T_cam_obj`。手写多尺度 Point-to-Plane ICP 用 Eigen 的 6×6 LDLT 和 Huber／Tukey 权重细化。模型均按三角形面积采样。共享的 KD 树支持最近邻查询，坐标、法向和核权重逐层更新。无共识、几何退化、支持不足或迭代失败均输出明确状态。评估器从工件目录选择 ADD 或 ADD-S，对完整原始 CAD 顶点计分。[公开接口](include/vision_engine/pose/registration.hpp) · [推导、超参数与源码行号](docs/pose_estimation_math.md) · [构建配置](cmake/Phase5.cmake)

### 本机编译与受控恢复

在全新目录使用 MSVC 19.44 x64、C++17、Ninja Release 和两路编译，启用姿态、标定、推理及发布模型回归。配置 9.836 s，88 步编译／链接 56.498 s，编译告警 0 条。CTest 输出 `100% tests passed, 0 tests failed out of 81`，总用时 4.25 s。新增的 15 项覆盖指数映射、刚体不变量、边长不相容、遮挡收敛、两种核对外点的响应、不可观自由度、终态误差和对称指标等。前序 Python 单测 13/13 通过，独立帧冒烟 `same_storage=true`。[构建日志](reports/phase5/build/build.log) · [CTest](reports/phase5/build/ctest.log) · [Python](reports/phase5/python-tests.log) · [测试源码](tests/pose_test.cpp)

仅启用姿态模块、使用随包几何依赖，CTest **49/49 通过，1.08 s**。采用默认配置关闭姿态、标定和推理模块，全新构建的既有 **34/34 通过，0.53 s**。两条路径均通过帧冒烟，编译告警 0 条。[独立几何回归](reports/phase5/geometry-only/ctest.log) · [默认配置回归](reports/phase5/default-build/ctest.log)

非对称 T-LESS CAD 22 的模型与观测独立采样，初值偏移 **4.1231 mm／6.8755°**。三个随机种子分别涵盖连续裁切 0%、35%、60% 与光轴噪声标准差 0、0.35、0.8 mm 的九种组合，每八个保留点另加一个 6–12 mm 干扰点。每例要求收敛、平移小于 0.5 mm、旋转小于 1° 且 ADD 小于 0.1 倍直径。[逐次位姿和耗时](reports/phase5/controlled.jsonl) · [受控生成器](apps/run_benchmark_suite.cpp)

| ICP 核 | 达标数 | 平移误差中位／最大 mm | 旋转误差中位／最大 ° | 最大 ADD mm | 单实例均值／P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Huber | 27/27 | 0.03375／0.14214 | 0.04941／0.29443 | 0.19970 | 27.30／33.40 |
| Tukey | 27/27 | 0.02299／0.10770 | 0.04904／0.29469 | 0.16972 | 27.48／36.47 |

### 真实 T-LESS 场景 14

三帧 000002、000253、000493 共含 5 种 CAD、21 个真值实例。真实基线从实例点云启动，无已知位姿初值。召回以全部 21 个实例为分母，零点云、无共识、迭代失败和误差超限均计零。时间按实际调用的实例统计，粗配准覆盖 21 次，精配准覆盖 11 次。模型首次准备时间另记。[逐实例原始结果](reports/phase5/real-replay.json) · [分组统计](reports/phase5/acceptance.json)

| 输入与阶段 | 发布位姿 | ADD 命中／非对称件 | ADD-S 命中／对称件 | 总召回 | 单实例均值／P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方可见掩码，FPFH + RANSAC | 11 | 0/6 | 6/15 | 6/21（28.57%） | 20.38／54.29 |
| 官方可见掩码，接 Huber ICP | 10 | 1/6 | 6/15 | 7/21（33.33%） | 91.56／137.96 |

精配准达标数按官方可见率分为重遮挡 0/1、部分遮挡 1/4、可见率至少 70% 时 6/16。粗配准有 8 例无共识、2 例点云支持不足。11 个粗位姿中有 1 例在最细层耗尽迭代，另外 10 例收敛，其中 3 例仍超过姿态误差门限。10 个已收敛位姿的 ADD／ADD-S 中位数为 **7.474 mm**。受控试验达到的亚毫米恢复精度限于所述初值、采样和噪声条件。[实拍深度与配准结果](reports/phase5/real-replay.json)

在仅含相机表、RGB 和深度的三帧输入目录上，使用 Phase 4 已达标的 **CPU FP32** 入口，得到 8 个预测实例。按同类掩码 IoU 至少 0.5 一对一匹配到 6 个真值，3 个实例给出收敛且达标的姿态，总召回 **3/21（14.29%）**。对照实验仅将帧 000002 的实例索引 4 的真值平移替换为 (1, 2, 3) m，两阶段输出矩阵的最大逐元素变化均为 0，评估器读出的平移误差变为 3,235.412 mm。所有已评分受控和实拍输出经 NumPy／SciPy 独立复算，平移、角度、ADD／ADD-S 与 C++ 的最大绝对差分别为 4.15×10⁻⁹ mm 以内、4.97×10⁻¹⁰° 以内、2.38×10⁻⁹ mm 以内。[预测回放](reports/phase5/predicted-replay.json) · [匹配与校验记录](reports/phase5/acceptance.json) · [独立核验脚本](python_lab/pose/evaluate_phase5.py)

**问题与修复。** 首次构建时，Eigen 3.4.0 固定尺寸 LDLT 实例化了 Ref、三角解和置换中的编译期条件，触发 C4127。沿用项目的解包兼容机制将相应常量分支改成 C++17 `if constexpr`，保留原始归档、算法和 `/W4`。独立角度校验还发现，BOP 文本旋转含约 10⁻⁶ 的正交误差，直接从相对矩阵取角度可相差约 0.000019°。角度计算增加极分解修正，ADD／ADD-S 继续使用文件中的原始坐标，并补上舍入矩阵回归测试。[首次编译告警](reports/phase5/dev-build/build.log) · [Eigen 兼容修改](cmake/EigenCxx17.cmake) · [修复前实拍输出](reports/phase5/integration/real-replay.json) · [角度回归](tests/pose_test.cpp#L345)

从项目根目录复现本阶段全量验收。RGB-D 回放增加 `--pose` 开关，参数来自 `config/pipeline_config.yaml`。采集、模型和标定接口沿用前序阶段。本阶段在 CPU 上配准，实体生产工位绝对定位精度、其他场景的泛化召回和 Linux 构建为 `UNTESTED`。Phase 6 的 PPF 与官方 PCL 同条件对照见本页上方记录。[完整运行日志](reports/phase5/run.log) · [脚本](scripts/run_phase5.ps1) · [回放接入](apps/pose_replay.cpp)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase5.ps1 -Jobs 2 -BuildDir build\phase5-acceptance -ReportDir reports\phase5
```

## Phase 4 原生实例分割部署

`VisionEngine::infer` 的 C++17 `OrtSegEngine` 手写 RGB／灰度 Letterbox、类别感知 NMS、系数与原型的矩阵乘法、原图双线性插值与裁剪。部署沿用 Phase 3 发布的两个 ONNX 文件、类别顺序与工作点。回放入口直接将预测掩码交给既有深度清洗和实例反投影。半精度部署可显式选择前景复核模式。[SDK](include/vision_engine/infer/ort_seg_engine.hpp) · [会话实现](src/infer/ort_seg_engine.cpp) · [前后处理](src/infer/segmentation.cpp) · [回放入口](apps/run_vision_pipeline.cpp) · [数学推导与参数](docs/phase4_inference.md)

### 严格自检与复测（当前结论）

项目自有源码、测试与脚本中未发现未实现的 TODO 或冒充计算结果的常量返回。部署代码将神经网络前向交给 ORT，手写算子均有实现和测试。Python 核验端使用 Ultralytics 和 OpenCV 提供独立对照。真实相机适配器执行调用方提供的采集回调，实体相机的现场性能为 `UNTESTED`。[源码检查记录](reports/phase4/self-audit/source-audit.txt) · [算子实现](src/infer/segmentation.cpp)

首次验收以平均 IoU 判断通过。本次按任务书的“一致率”同时检查平均 IoU 和逐实例 IoU 超过 0.995 的比例，两项都须严格超过 99.5%。以同帧同类一对一匹配，每个未配对实例记零，双空帧单列。113 张留出图均为真实 T-LESS 图像。下表统一以原始 PyTorch FP32 为基准，耗时含预处理、同步前向和原图掩码解码。显存为原生进程的本地显存采样峰值。[验收判定](reports/phase4/self-audit/acceptance.json) · [延迟、显存与算子剖析](reports/phase4/self-audit/benchmark.json)

| C++ 后端 | 逐实例 IoU > 0.995 | 未配对 | 平均 Mask IoU | 均值 / P95 / P99 ms | FPS | 显存 MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32 | 269/269 | 0 | 99.99998% | 111.41 / 116.48 / 123.10 | 8.98 | 0.00 |
| CUDA FP32 | 269/269 | 0 | 99.99996% | 15.87 / 17.04 / 17.98 | 63.00 | 256.57 |
| 纯 CUDA FP16 | 236/270 | 2 | 99.07510% | 13.34 / 15.23 / 15.98 | 74.95 | 195.75 |
| CUDA FP16 加 FP32 前景复核 | 269/269 | 0 | 99.99996% | 24.87 / 28.94 / 29.88 | 40.21 | 384.50 |

- **纯半精度仍有精度缺口。** 对同精度 PyTorch CUDA FP16，纯 C++ CUDA FP16 为 254/270（94.07%），未配对 1 个，平均 IoU 99.53519%。两个 ORT 入口的输入、检测头与原型头最大绝对误差均为 0。仅在 PyTorch 内将同一检查点从 FP32 改为 FP16，也只有 236/270 个实例超过 0.995。实拍帧 000020 和 000463 的同类框 IoU 分别向两个方向跨越 0.70 NMS 阈值。独立验证集上尝试四组 ORT 图优化与 cuDNN 配置，纯 FP16 对原始 FP32 的达标数为 159–163/180。所有比较均使用同一发布权重和冻结工作点。[三端及 PyTorch 内部对照](reports/phase4/self-audit/cuda-fp16-alignment.json) · [四组配置](reports/phase4/self-audit/fp16-policy-validation.csv) · [逐实例原始值](reports/phase4/self-audit/cuda-fp16-instance-iou.csv)
- **修复前景复核和验收脚本。** 即使置信度与 NMS 决策稳定，掩码边缘仍会因原型 logit 变号而移动。任一原始类别概率在验证余量内可能到达工作点，部署即重新运行 FP32 图并解码整帧。独立 Python ORT 复现每一帧的分支和最终张量，并对照 Phase 3 的 PyTorch 掩码。验证集复核 56/63 帧，180/180 个实例达标。测试集复核 102/113 帧，269/269 个实例达标，最小 IoU 99.99389%。四个后端的 Python ORT 与 C++ ORT 对应输入和原始输出最大绝对误差均为 0。整轮验收实际退出码为 1，失败项为纯 FP16 的同精度及对原始 FP32 两项。[验证集](reports/phase4/self-audit/checked-val.json) · [测试集](reports/phase4/self-audit/checked-test.json) · [完整运行日志](reports/phase4/self-audit/run.log)
- **修复 SDK 加载与数值边界。** 会话使用通过字节数与 SHA-256 校验的同一份模型内存，并核对图内类别与 BOP ID。候选采集阈值始终严格生效，异常类别概率、非有限框和溢出的原型乘积会报错。实测单字节权重变化、类别互换、FP16 图误标为 FP32 均被拒绝。[会话实现](src/infer/ort_seg_engine.cpp) · [真实权重 GoogleTest](tests/inference_release_test.cpp) · [图类型负测](reports/phase4/self-audit/wrong-precision.log)
- **重新编译并运行全部单测。** 新目录 MSVC 19.44 x64 Release，Ninja 并发 2，配置 9.075 s，76 步构建 38.061 s，编译告警 0，CTest 66/66 通过（3.81 s）。其中 20 项推理测试包含真实 RGB-D 入口、发布模型的归档掩码校验和 6 个尺寸的 RGB／灰度传感器裁片逐像素 OpenCV 对照。合并执行 Python 单测时，Ultralytics 的导入副作用曾将灰度图变为三维数组，使 1 项旧测试失败。将验收指标提取为独立 NumPy 模块后，Phase 3 的 9 项与 Phase 4 的 4 项均通过。另直接运行四个 GoogleTest 可执行文件与 Python，结果相同。[全新构建](reports/phase4/self-audit/fresh-build/build.log) · [全量逐项 CTest](reports/phase4/self-audit/fresh-build/ctest.log) · [首次 Python 异常](reports/phase4/self-audit/before-metrics-isolation.log) · [直接运行原始输出](reports/phase4/self-audit/unit-tests-brief.log)
- **点云与资源。** 无标注入口重跑三帧 RGB-D，生成 8 个实例掩码、12,415 个点。原生掩码逐像素一致，点到 NumPy 对应体素质心最大误差 3.065 × 10⁻⁸ m。四组实测期间最低可用主存 4.73 GB。两种含半精度的后端显存采样峰值均低于 800 MB。验证余量来自这台机器及冻结验证集，新相机、新分布与 Linux 构建均为 `UNTESTED`。[点云核验](reports/phase4/self-audit/cloud-verification.json) · [实拍渲染](assets/phase4/predicted_rgbd.png)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ./scripts/run_phase4.ps1 -Jobs 2 -BuildDir build/phase4-strict-audit -ReportDir reports/phase4/self-audit -AssetDir assets/phase4
```

### 首次本机验证记录（平均 IoU 口径，历史数据）

RTX 3050 Laptop 4096 MiB、ORT 1.20.0、批量 1。四个独立原生进程各预热 6 帧，再依次处理同一批 113 张 T-LESS 留出实拍图。延迟为内存中原图到 CPU 可用掩码的同步墙钟时间，包含预处理、模型前向、数据传输与解码。显存取 Windows 对目标 PID 的两种本地显存计数器的较大采样峰值，单位为十进制 MB。末列以原始 PyTorch FP32 为统一对照，逐实例一对一匹配，未匹配计零，两端均空的帧单列。[计时、内存和算子分配](reports/phase4/benchmark.json) · [完整运行日志](reports/phase4/run.log)

| C++ 后端 | 均值 ms | P95 ms | P99 ms | FPS | 进程峰值 MB | 对原始 FP32 的平均 Mask IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU FP32（2 线程） | 110.83 | 119.90 | 124.50 | 9.02 | 0.00 | 99.99998% |
| CUDA FP32 | 15.48 | 17.09 | 18.11 | 64.58 | 256.57 | 99.99996% |
| CUDA FP16 | 13.09 | 13.98 | 14.46 | 76.40 | 195.75 | 99.07510% |
| CUDA FP16 加边界复核 | 18.83 | 28.76 | 29.75 | 53.11 | 384.50 | 99.92786% |

- **构建与回归。** MSVC 19.44 x64 Release、C++17、Ninja 并发 2。全新配置 9.463 s，74 步构建 39.111 s，编译告警 0 条。GoogleTest **59/59 通过**，含 13 项推理测试。补充回放精度标识后重新编译并复跑 59/59，用时 1.11 s。关闭推理功能，既有 **46/46 通过**。另以误标为 FP32 的真实 FP16 图实测，SDK 在会话契约检查时拒绝输入。[全新构建](reports/phase4/clean-build/build.log) · [最终 GoogleTest](reports/phase4/build/ctest.log) · [关闭推理回归](reports/phase4/without-inference/ctest.log) · [图类型负测](reports/phase4/wrong-precision.log)
- **三端数值。** 三个基础后端的 C++ 与 Python ORT 输入、检测头及原型头的最大绝对误差均为 **0**，各自的全部实例 Mask IoU 均超过 0.995。PyTorch 与 C++ 同精度的平均 Mask IoU 在 CPU FP32、CUDA FP32、CUDA FP16 上分别为 **99.99998%、99.99996%、99.53519%**。FP16 同精度比较有 1 个未配对实例，逐实例 IoU 超过 0.995 的比例为 94.07%。同精度 FP16 在筛选前的框、分数、系数和原型最大绝对误差分别为 3.5 px、0.007568、0.019531 和 0.066406。FP32 参考的 269 个工作点掩码与 Phase 3 归档逐像素一致，12 帧两端均空。[CPU 对齐](reports/phase4/cpu-alignment.json) · [CUDA FP32 对齐](reports/phase4/cuda-fp32-alignment.json) · [FP16 全部对照及逐帧归因](reports/phase4/cuda-fp16-alignment.json)
- **跨精度边界。** 纯 FP16 对原始 FP32 的两处实例差异来自同类 NMS。帧 000020 的框 IoU 从 0.699646 变到 0.702555，帧 000463 从 0.700979 变到 0.699173，分别跨过 0.70。复核模式的概率和框边余量仅由独立的 63 张验证图计算，保留冻结的置信度与 NMS 阈值。验证集复核 16/63 帧，平均 Mask IoU 99.8800%。测试集复核 **53/113** 帧，**269 个实例全部配对**，平均 **99.9279%**，最小 **98.4647%**，逐实例超过 0.995 的比例 **96.28%**。[逐帧校准](reports/phase4/validation-margins.csv) · [验证集](reports/phase4/checked-val.json) · [测试集](reports/phase4/checked-test.json) · [每个实例的结果](reports/phase4/checked-test-iou.csv)
- **资源与执行位置。** 纯 FP16 与复核模式均低于 800 MB。两者整卡起始／峰值分别为 1552.50／1748.19 MB、1550.53／1937.46 MB。四组测试期间最低可用主存为 4.44 GB。CUDA FP32 和纯 FP16 单帧各记录 265 个 CUDA 节点事件。复核帧的两份会话剖析各记录 265 个 CUDA 节点事件。[纯 FP16 显存原始采样](reports/phase4/cuda-fp16-memory.csv) · [复核模式采样](reports/phase4/cuda-fp16-checked-memory.csv) · [FP16 节点剖析](reports/phase4/cuda-fp16-ort-profile.json.gz) · [FP32 复核节点剖析](reports/phase4/cuda-fp16-checked-review-ort-profile.json.gz)
- **掩码到三维。** 输入目录只含相机表、实拍 RGB 和深度。纯 CUDA FP16 在场景 14 的帧 000002、000253、000493 分别输出 4、3、1 个实例及 5,147、6,491、777 个点。8 个掩码与独立 RGB 入口逐像素相同。用 NumPy 独立复算掩码腐蚀、有效深度投影及体素质心，12,415 个最终点到对应参考体素质心的最大距离为 **3.07 × 10⁻⁸ m**。该距离衡量实现间的一致性。生产工位检测精度与实体相机实时延迟为 `UNTESTED`。[回放摘要](reports/phase4/cloud-replay.json) · [点云核验](reports/phase4/cloud-verification.json) · [实拍掩码与点云图](assets/phase4/predicted_rgbd.png)

**问题与修复。** Phase 3 先以 0.001 收集候选，再按 0.60 计分。仅在工作点执行 NMS 会改变候选总数，触发不同的掩码裁框舍入。恢复原流程并补上 49／50 候选边界测试，归档掩码完全复现。原型乘法改为按连续原型平面累加，消除了 Eigen 模板实例化的 C4127 告警。CUDA FP32 关闭 TF32，半精度图单独允许 cuDNN 选择 Tensor Core 计划。进程显存采样同时使用 PDH 专用显存和 WDDM 本地预算用量，覆盖初始化到退出。[修复前掩码对照](reports/phase4/before-proposal-fix.json) · [初始编译告警](reports/phase4/prototype-initial-warnings.log) · [边界测试](tests/segmentation_test.cpp) · [显存采样器](python_lab/export_onnx/measure_phase4.py)

从项目根目录执行下列命令可复现本阶段验收。脚本核对模型与数据指纹，执行编译、GoogleTest、全部后端基准、数值核验与实拍成图。[一键脚本](scripts/run_phase4.ps1) · [独立核验](python_lab/export_onnx/verify_phase4.py)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase4.ps1 -Jobs 2 -BuildDir build\phase4-signoff
```

## Phase 3 工业工件实例分割

保留 C++17 SDK 的独立构建路径，在 Python 端为 BOP ID 19、20、22、23、24 训练了 YOLO11s-seg。源文件位于 `python_lab/dataset_tools/`、`python_lab/train_seg/` 和 `python_lab/export_onnx/`。交付同一检查点的 PyTorch 权重、两份 ONNX 和带类别顺序、输入输出契约及 SHA-256 的模型清单。[数据获取](python_lab/dataset_tools/fetch_phase3.py) · [划分与标签](python_lab/dataset_tools/prepare_phase3.py) · [训练](python_lab/train_seg/train.py) · [评测和失效图](python_lab/train_seg/evaluate.py) · [导出](python_lab/export_onnx/export_phase3.py) · [模型清单](models/phase3_model.json)

| 验收项 | 本机实测结果 | 证据 |
| --- | --- | --- |
| 构建与回归 | 全新 MSVC 19.44 x64、C++17、OpenCV 4.10、Release、并发 2。配置 10.551 s，66 步编译／链接 31.944 s，编译告警 0。全新构建 CTest **46/46**，1.01 s，末次回归 **46/46**，0.80 s。Python 编译通过，**9/9** 项回归通过 | [全新编译](reports/phase3/clean-build/build.log) · [全新 CTest](reports/phase3/clean-build/ctest.log) · [末次 CTest](reports/phase3/build/ctest.log) · [Python 编译](reports/phase3/python-compile.log) · [测试](reports/phase3/python-tests.log) |
| 场景隔离 | 2,915 个固定版本源文件。训练 273 图，其中 113 张堆叠实拍、160 张训练侧合成图。验证 63 张独立实拍，测试 113 张独立实拍。三组分别含 1,249、250、400 个可见目标实例。五次单件采集和八个堆叠场景各只归属一个集合，跨集合解码 RGB 重复数为 0。场景 14 全部留在测试侧 | [数据与许可](datasets/README.md) · [源指纹](datasets/phase3_sources.json) · [逐图及所有裁片来源](reports/phase3/split.json) |
| RTX 3050 4 GB 训练 | 512 × 512、batch 4、CUDA AMP 与梯度缩放开启。第 16 轮早停，按验证掩码 AP 选择第 4 轮。整卡初始占用 1.579 GB，2,087 次 NVML 采样峰值 **2.522 GB < 3.2 GB**。PyTorch 分配和保留峰值分别为 702.1、750.8 MB，主机最低可用物理内存 3.029 GB | [逐轮 CSV](reports/phase3/epochs.csv) · [权重与环境](reports/phase3/training.json) · [100 ms 显存采样](reports/phase3/memory.csv) · [资源摘要](reports/phase3/resources.json) |
| 原始可见掩码测试 | 置信度 **0.60** 在验证集确定。测试 **115 TP／154 FP／285 FN**，Precision **42.75%**、Recall **28.75%**、Mask mAP50 **31.03%**、Mask mAP50–95 **19.81%**。匹配实例平均 Mask IoU **82.25%**，以全体真值为分母、漏检计零为 **23.65%**。COCO 官方匹配结果独立复算一致 | [阈值选择](reports/phase3/validation_threshold.json) · [各类别及遮挡指标](reports/phase3/metrics.json) · [独立核验](reports/phase3/verification.json) |
| ONNX | 两份 opset 17 静态图均通过完整算子检查和 Python ORT CPU 双实拍前向。FP32 为 40,458,540 字节，FP16 为 20,267,219 字节。输入 `[1,3,512,512]`，输出 `[1,41,5376]` 与 `[1,32,128,128]`。两份图的 10,068,751 个初始化器元素分别为 FP32 和 FP16 | [导出及数值日志](reports/phase3/export.log) · [算子、类型、形状与摘要](reports/phase3/onnx.json) |
| 离线复评 | 使用交付目录内的 `.pt`、独立输出目录和不可达的 HTTP(S) 代理，在 CPU 上重评全部验证和测试图。两套预测 RLE、两份逐实例 CSV、阈值选择和指标 JSON 共六个文件的 SHA-256 均与首次评测一致 | [复评日志及逐文件比对](reports/phase3/offline-replay.log) |

**失效分析。** 重遮挡命中 **0/30**，部分遮挡 **4/76**，可见率至少 70% 时为 **111/294**。工作点上，类别 20 和 22 分别命中 0/50、0/100。场景 14 帧 000143 的工件 22 被遮挡后，重合最多的候选为工件 24，IoU 仅 0.190。帧 000326 的工件 23 正确匹配，仍有 2,970 个预测像素侵入邻件，其中 2,902 个来自另一个同类实例。测试结果适用于这里的自定义场景划分。生产工位的泛化精度为 `UNTESTED`。[完整分析与两张实拍对照图](docs/phase3_segmentation.md) · [逐实例记录](reports/phase3/test_instances.csv)

**问题与修复。** 四份官方掩码的实际面积比元数据摘要各多 1 像素。已按源指纹核对，逐例保留差异，IoU 用 PNG 真值，可见率用官方字段。另有一个 3 像素训练裁片无法编码成有面积的 YOLO 多边形，标签报告单独计数。验证与测试的所有可见实例保留无损 RLE。独立核验从已写出的标签文本回栅格，与原图逐像素比对。Python 环境将 NumPy／OpenCV 固定为 1.26.4／4.11.0.86，解决 COCO 扩展在 NumPy 2 的数组接口弃用告警。[源标注差异](reports/phase3/source-annotation-check.json) · [多边形质量](reports/phase3/polygon-audit.json) · [依赖锁定](python_lab/train_seg/requirements.txt)

本阶段从项目根目录执行以下命令，原始证据位于 `reports/phase3/`。最后一项核验同时检查验证集选权、资源原始记录和交付文件摘要。[运行脚本](scripts/run_phase3.ps1) · [回归用例](tests/test_phase3.py) · [核验实现](python_lab/train_seg/verify_phase3.py)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase3.ps1 -Jobs 2 -BuildDir build\phase3-final -ReportDir reports\phase3 -AssetDir assets\phase3 -ModelDir models
.cache/phase3-env/Scripts/python -s -m unittest discover -s tests -p test_phase3.py -v
.cache/phase3-env/Scripts/python -s python_lab/train_seg/verify_phase3.py
```

## Phase 2 相机内参与手眼标定

`VisionEngine::calib` 实现了张正友平面标定、五参数径向／切向畸变和逆映射表，自主实现了 Tsai–Lenz 与 Daniilidis 两种 `AX=XB` 解法。两种安装方式均输出完整旋转和平移。另实现了固定内参的机器人／图像联合精化，在眼在手上的 DS1 实拍记录上输出 `T_base_obj`。[SDK](include/vision_engine/calib/calibration.hpp) · [数学推导及源码映射](docs/calibration_math.md) · [命令行](apps/run_handeye_calib.cpp) · [DS1 标定 YAML](config/camera_handeye.yaml)

### 本次验收

| 项目 | 本地结果 | 证据 |
| --- | --- | --- |
| 全新 MSVC 19.44 x64 Release，C++17、OpenCV 4.10.0、并发 2 | 配置 9.045 s，编译／链接 66 步用时 31.355 s，编译告警 0 条。GoogleTest **46/46 通过，0.82 s**，含 12 项标定测试与 34 项既有测试 | [配置](reports/phase2/build/configure.log) · [构建](reports/phase2/build/build.log) · [逐项测试](reports/phase2/build/ctest.log) |
| USDA DS1 棋盘实拍，640 × 480、格长 28.5 mm | 88/88 帧检出，共 4,224 个亚像素角点。70 个拟合停位平均 **0.0932 px**，18 个留出停位平均 **0.0968 px**，二维 RMS 分别为 0.1112、0.1147 px | [原始角点、逐帧姿态与投影](reports/phase2/camera.json) · [实拍数据来源](datasets/README.md) |
| 留出帧内再次拆分角点 | 每图 24 个角点以独立 SciPy 实现求姿，另 24 个角点计分。432 点平均 **0.1112 px**、二维 RMS **0.1314 px**，通过 0.3 px 门槛。NumPy 对投影、25 个逆映射坐标的最大分量差分别为 0.000032、0.000028 px | [独立核验结果](reports/phase2/validation.json) · [实拍去畸变与残差图](assets/phase2/camera_calibration.png) |
| 手眼恢复，已知真值 | 216 组轨迹、两种安装、两种解法，共 432 个求解结果。16 或 32 停位、转轴半顶角 70°、每轴噪声 0.05 mm／0.01° 时，**48/48 小于 0.5 mm**，最差平移 **0.23237 mm**，最差旋转 **0.02314°**。纳入转轴集中与高噪声条件后，最差平移 **23.88 mm** | [逐次 CSV](reports/phase2/noise_trials.csv) · [按工况汇总](reports/phase2/noise_summary.json) · [敏感度图](assets/phase2/handeye_sensitivity.png) |
| 真实 Denso 机器人，18 个留出停位 | 仅用配对位姿求解时，Tsai–Lenz 闭环 RMS 为 9.1771 mm／0.45093°，Daniilidis 为 8.3873 mm／0.46142°。分别从两解精化后，用机器人位姿预测棋盘角点的 RMS 均为 **1.5484 px**，以照片独立求姿检查闭环为 **7.5437 mm／0.57131°** | [原始手眼结果](reports/phase2/handeye.json) · [独立复算和作者估计对照](reports/phase2/validation.json) |
| 光学系到基座系 | DS1 第 0 帧的 `T_base_cam` 与 `T_base_obj` 由 C++ 输出，与 NumPy 矩阵乘积一致。另实测固定相机无机器人位姿输入、移动相机缺少同步位姿报错并保全已有结果 | [实例输出](reports/phase2/base_object.json) · [实测脚本](python_lab/calibration/evaluate_phase2.py) |

**精度边界。** 小于 0.5 mm 的恢复结论适用于表中的已知真值工况。DS1 的闭环描述同一目标在不同停位的一致性。精化外参与数据作者公布的另一种算法估计相差 35.72 mm／0.5498°。实体手眼绝对误差、用户相机与机械臂安装精度、法兰至夹爪中心偏置均为 `UNTESTED`。交付的 YAML 使用 DS1 记录的法兰作为 TCP，取 Tsai–Lenz 解经像素精化后的外参。

**问题与修复。** 无标记棋盘在图像中可出现 180° 角点编号翻转。DS1 用稳定可见的长边向上统一板系。Tsai 的四元数向量／标量参数在外参接近半圈时病态。四个参考旋转覆盖这一位置，按最小奇异值选择对噪声放大最小的参考系，小摆角各向异性回归通过。MSVC 的 Eigen 模板常量分支告警由 C++17 分支改写修复，继续使用 `/W4`。[姿态求解源码](src/calib/handeye.cpp) · [GoogleTest](tests/calibration_test.cpp) · [依赖兼容说明](docs/environment.md)

本次从项目根目录实际执行以下命令，原始构建、测量与绘图输出保存在 `reports/phase2/`，两张图保存在 `assets/phase2/`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase2.ps1 -Jobs 2 -BuildDir build\phase2-acceptance -ReportDir reports\phase2 -AssetDir assets\phase2 -ConfigOut config\camera_handeye.yaml
```

关闭标定模块后，原有构建路径的 34 项测试全部通过，用时 0.49 s。将交付源码和随包数据搬到独立目录，使用全新构建缓存、不可达的 HTTP(S) 代理和本机已安装的 OpenCV，再次通过 46 项测试并跑完全部实测。两次的标定 YAML、手眼结果、噪声 CSV、目标矩阵与两张渲染图均逐字节一致。[原构建路径回归](reports/phase2/without-calibration/ctest.log) · [搬移复现及摘要比对](reports/phase2/relocated.log)

[数据校验日志](reports/phase2/dataset.log) · [终端实测日志](reports/phase2/evaluation.log) · [成图日志](reports/phase2/render.log) · [一键复现脚本](scripts/run_phase2.ps1)

## Phase 1 验收

新增 C++ 采集与 BOP 读取器、CAD 和对称性目录、深度与点云清洗、逐帧／连续回放主程序。已在 T-LESS 场景 14 的真实 PrimeSense 图像上跑通全部环节。[实现与算法](docs/phase1_pointcloud.md) · [数据与署名](datasets/README.md) · [原始回放摘要](reports/phase1/replay.json)

| 实拍帧（仰角） | 工作空间原始点 | 清洗后体素数（分平面前） | 底板内点 / RMS | 最终场景点 | 有点云的实例 |
| --- | ---: | ---: | --- | ---: | ---: |
| 000002（75°） | 386,684 | 45,409 | 21,938 / 1.418 mm | 23,408 | 7/7 |
| 000253（45°） | 344,563 | 57,159 | 32,823 / 1.252 mm | 24,189 | 7/7 |
| 000493（15°） | 87,130 | 9,683 | 支持不足，保留全部体素 | 9,683 | 5/7 |

- **编译与测试**　MSVC 19.44、C++17、Ninja Release、并发 2。随包归档构建 58 步，CTest **34/34 通过，0.53 s**。vcpkg 清单构建 **34/34 通过，0.79 s**。两条路径均通过核心帧冒烟与 Ninja 头文件依赖检查。[默认构建](reports/phase1/build/build.log) · [默认 CTest](reports/phase1/build/ctest.log) · [vcpkg CTest](reports/phase1/vcpkg/ctest.log)
- **独立逐点核验**　验证 36 个输入文件摘要及 5 个 CAD。全部 818,377 个工作区原始点在 PLY 写出精度内与独立反投影逐坐标相同，RGB 逐通道相同。核验 21 个官方掩码、全部工件点云、法向长度和朝向。两个底板与官方世界 Z 轴的夹角分别为 1.07°、0.59°。平面 RMS 是内点到支撑面的距离统计。[逐帧报告](reports/phase1/verification.json)
- **飞点压力测试**　三帧实拍数据在当前门槛下各检出 0 个飞点，实拍数据缺少逐像素飞点真值。追加三个已知缺陷的 CAD 渲染样本，分别检出 17/17、12/12、14/15 个注入飞点，额外检出分别为 0、1、1。合计 43/44 命中，2 个误报，1,210 个注入空洞均未被计为飞点。[种子 1729](reports/phase1/synthetic-1729.json) · [种子 37](reports/phase1/synthetic-37.json) · [种子 2027](reports/phase1/synthetic-2027.json)
- **回放行为**　单帧单实例回放与整段回放产生相同 PLY，移除标注和 CAD 后仍可生成相同的场景点云。一次无效实例请求返回错误，并完整保留上次发布的摘要。[回放验证日志](reports/phase1/replay-modes.log)
- **边界修复**　低仰角样本曾把局部工件表面当成底板，将最低全场景体素支持比例调到 25% 后可主动放弃拟合。同帧有两个可见实例，其最浅的非零深度分别为 1.3139 m 和 2.5794 m，均超出 1.30 m 的有效上限。另在薄边样本上，飞点判据加入单侧突变的同层支持检查，保留窄边。[平面门槛对照](reports/phase1/plane-support-experiment.json) · [薄边修正前的注入测试](reports/phase1/filter-before-seed1729.json) · [参数](config/pipeline_config.yaml) · [边界测试](tests/pointcloud_test.cpp)

首张可视化使用同一帧的实拍 RGB、原始点云和清洗后的点云。统一的观察方向与毫米高度色标便于定位被剥离的底板。[对比图](assets/phase1/scene_000014_frame_000002.png) · [可旋转查看的 PLY](assets/phase1/scene_000014_frame_000002_clean.ply)

## Phase 0 历史验收

原生 Windows x64 Release 已完成环境体检、依赖锁定、SDK 脚手架、GoogleTest、独立进程冒烟与增量构建验证。源码、依赖归档及构建脚本迁入带空格的新目录后，以空构建缓存和不可达的 HTTP(S) 代理完成最终复现。[最终运行条件](reports/phase0/final/conditions.log) · [完整环境记录](reports/phase0/environment.log)

### 本机实测

| 验收项 | 结果 | 原始记录 |
| --- | --- | --- |
| 默认离线构建，MSVC 19.44 x64、Ninja、2 路并发 | 配置 7.558 s，编译和链接 5.812 s。11 个 Ninja 步骤完成，最终构建日志内编译告警 0 条。 | [配置](reports/phase0/final/configure.log) · [构建](reports/phase0/final/build.log) · [项目编译参数](reports/phase0/final/compiler-flags.log) |
| 默认依赖，Eigen 3.4.0／GoogleTest 1.15.2 | CTest **13/13 通过**，0 失败，用时 0.22 s。 | [逐项测试](reports/phase0/final/ctest.log) |
| vcpkg 清单，Eigen 3.4.1／GoogleTest 1.17.0 | 短路径下从端口重新构建，CTest **13/13 通过**，用时 0.31 s。 | [依赖恢复](reports/phase0/vcpkg-short/configure.log) · [构建](reports/phase0/vcpkg-short/build.log) · [测试](reports/phase0/vcpkg-short/ctest.log) |
| 帧所有权 | 2×2 灰度／深度样例发布后保留两个原始存储地址，释放上游句柄后下游仍可读取。冒烟输出 `same_storage=true`。 | [独立程序输出](reports/phase0/final/smoke.log) |
| 增量构建 | 核心目标登记 162 个头文件依赖。只更新时间戳触发 3 个翻译单元重编，随后恢复为无待构建项，CTest 13/13。 | [依赖表](reports/phase0/final/ninja-deps.log) · [变更前后](reports/phase0/incremental.log) |
| 资源限制 | 默认编译并发 2，脚本接受 1–4。请求 5 时在配置前以退出码 1 拒绝。 | [负向实测](reports/phase0/jobs-guard.log) |
| GPU 与 ORT 环境 | PyTorch 2.5.1+cu121 在 RTX 3050 上算得 `1+1=2.0`。C++ 探针载入 ORT 1.22.1，枚举到 Azure 和 CPU EP。 | [GPU 与 SDK](reports/phase0/environment.log) · [原生 DLL 实测](reports/phase0/native-ort.log) |

三个 CTest 测试组分别覆盖 1 项内参矩阵、9 项帧契约和 3 项 RAII 计时器行为。构建时长取脚本记录的墙钟时间，CTest 列使用 CTest 自报总时间。冒烟程序里的一次发布计时仅描述那一帧人工栅格。

### 已处理的问题

- 普通 PowerShell 找不到 MSVC 和 CMake。脚本通过 `vswhere` 定位 VS 并加载 x64 开发环境。[工具链加载](scripts/windows_toolchain.ps1)
- 中文 `/showIncludes` 前缀转码导致 Ninja 初次登记 0 个头文件依赖。统一代码页并验证实际依赖表后，头文件变更会触发重编。[修复前](reports/phase0/release/ninja-before.log) · [修复后](reports/phase0/incremental.log)
- 开启完整 `/W4` 后，Eigen 3.4.0 的逗号初始化和近似比较触发模板常量条件告警 C4127。内参构造改为显式行优先九元素复制，测试逐元素精确比较，保留 `/W4`。[历史告警](reports/phase0/acceptance/build.log) · [最终编译参数](reports/phase0/final/compiler-flags.log)
- vcpkg 的 Eigen 端口提示初始工作区路径超过其 37 字符建议。依赖前缀缩短为 `deps`，并在临时短路径下重编端口通过。[首次恢复](reports/phase0/vcpkg/configure.log) · [短路径复测](reports/phase0/vcpkg-short/configure.log)
- 系统 ORT 1.17.1 先于 PATH 内的 SDK 被加载。将匹配的 DLL 部署到探针目录后，API 22 调用成功。[加载冲突](reports/phase0/native-ort-path.log) · [复测](reports/phase0/native-ort.log)

## 阶段验收总表

| 阶段 | 本地交付状态 | 实测范围 |
| --- | --- | --- |
| 0 · 工程基础 | 完成 | 原生／vcpkg 构建、帧所有权、计时、离线与增量构建。 |
| 1 · 点云 | 完成 | T-LESS 真实三帧和 5 个 CAD。合成注入飞点 43/44 命中，另有 2 个误报。 |
| 2 · 标定 | 完成 | 独立留出角点 0.1112 px。已知真值标称工况手眼恢复 48/48 小于 0.5 mm。 |
| 3 · 分割 | 完成 | 独立测试 113 张、400 个工件。Mask mAP50 为 31.03%，重遮挡目标检出 0/30。 |
| 4 · 原生推理 | 已交付，纯 FP16 严格精度门槛未达 | CPU FP32、CUDA FP32 与前景复核模式 269/269。纯 FP16 相对 PyTorch FP32 为 236/270。 |
| 5 · 六维配准 | 完成 | 两种核受控恢复 54/54。实拍官方掩码召回 7/21，预测掩码 3/21。 |
| 6 · PPF 与鲁棒 ICP | 完成 | PPF + 鲁棒 ICP 受控 27/27，实拍官方掩码 12/21，预测掩码 5/21。含官方 PCL 对照。 |
| 7 · 抓取与通信 | 完成 | 120 个二指扫掠候选独立穷举核对，JSON 与 ASCII 实际 TCP 回环通过。 |
| 8 · 可视化与优化 | 完成 | 工作台、三张高清原生渲染、18 对热态实拍、15 个受控工况、五组整帧扰动、四个后端实测。 |
| 9 · 开源交付 | 完成本地构建与文档验收 | 完整发布目标、算法文档、架构和数据流图、面试指南与一键复现入口见本页顶部。 |

实体 RealSense／Orbbec 与机器人控制柜联调、法兰至指尖安装偏置、现场绝对精度及抓取成功率为 `UNTESTED`。本机验证平台是 Windows x64，Linux 原生构建为 `UNTESTED`。物理盲区、夹紧和搬运阶段超出本次基于观测点云的直线接近实验。[抓取判定范围](docs/grasp_collision.md) · [对称感知配准指标](docs/pose_estimation_math.md)
