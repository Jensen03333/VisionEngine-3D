# 本机环境与复现方案

体检日期为 2026-11-26，时区为 UTC+8。探测覆盖普通 PowerShell 的 PATH、VS 的 x64 开发环境、Windows SDK、NVIDIA 驱动、已登记的 Conda 前缀、常见 SDK 根目录及额外指定的独立 ORT SDK。以下状态描述探测当时的机器。[完整终端记录](../reports/phase0/environment.log)

| 项目 | 本机实测 |
| --- | --- |
| 操作系统与处理器 | Windows 11 企业版 x64，build 26200。i7-12700H，14 核 20 线程。 |
| 内存与 GPU | 两条 8 GiB 内存，系统可见 15.8 GiB。RTX 3050 Laptop，4096 MiB，驱动 610.88，计算能力 8.6。 |
| C++ 工具链 | Visual Studio 2022 Community 17.14，MSVC 19.44.35229，Windows SDK 10.0.26100.0。已登记的独立 Conda 前缀中还有 GCC 16.2.0。检查范围内未发现可用的 Clang C++ 编译器。 |
| 构建与包管理 | VS 内置 CMake／CTest 3.31.6-msvc6、Ninja 1.12.1、vcpkg 2025-11-19。普通 shell 已有 Git 2.56.0、Conda 24.9.2、Python 3.12.7。WSL 仅登记了 Docker Desktop 发行版。 |
| CUDA 与 PyTorch | 驱动报告 CUDA UMD 13.3。PATH 和标准 Toolkit 目录未发现 `nvcc`。`torch_gpu` 中 Python 3.10.20、PyTorch 2.5.1+cu121、CUDA runtime 12.1、cuDNN 90100。真实 GPU 张量试算 `1 + 1 = 2.0`。 |
| OpenCV 与 Eigen | 已登记的独立项目环境提供 OpenCV 4.10.0 C++ 头文件与导入库、Eigen 5.0.1 头文件。`torch_gpu` 中另有 OpenCV Python 4.13.0.92。工程默认从自己的归档取得 Eigen 3.4.0。 |
| YAML 与测试库 | Conda base 中可见 yaml-cpp 0.8.0、GoogleTest 1.11.0 的头文件和导入库。默认构建使用随包 GoogleTest 1.15.2。 |
| PCL 与 Open3D | 所检查的前缀中未发现原生 SDK，登记环境中未发现 Open3D Python 包。两者留到需要基线配准或三维可视化的阶段选装。 |
| ONNX Runtime | Python 1.20.1 和独立原生 SDK 1.22.1 均实际枚举到 Azure、CPU 两个执行提供程序。原生探针编译、链接并调用了 C API 22。CUDA EP 与模型推理为 `UNTESTED`。 |

## 环境选择

本机使用原生 MSVC x64、Ninja 和经校验的源码归档。Phase 0 用到 Eigen 与 GoogleTest，Phase 1 另加 LodePNG 与 yaml-cpp。C++ 编译和 CTest 不依赖 Conda 激活。构建脚本用 `cmake --build … --parallel 2` 控制全局并发，Ninja 的编译任务池上限为 4，测试串行执行。[并发上限实测](../reports/phase0/jobs-guard.log)

需要通过包管理器统一下游 C++ 库时，选用可写的短构建路径，例如 `.\scripts\build.ps1 -UseVcpkg -Jobs 2 -BuildDir D:\ve\b`。清单锁定 registry 提交 `3af1d1e60af2b2abf55760538cd607829029b07a`，对应 Eigen 3.4.1 和 GoogleTest 1.17.0。首次恢复会取得 registry 和工具缓存。短构建路径可避免此版本 Eigen 端口的中间目录长度提示。已安装 SDK 的集成入口为 `-DVE_USE_SYSTEM_DEPS=ON`，并通过 `CMAKE_PREFIX_PATH` 指向同架构的 CMake 包。[项目清单](../vcpkg.json) · [短路径实测](../reports/phase0/vcpkg-short/configure.log) · [vcpkg manifest 文档](https://learn.microsoft.com/en-us/vcpkg/concepts/manifest-mode)

Phase 1 以 LodePNG 解码 8 位颜色及 16 位深度，以 yaml-cpp 解析 BOP JSON 和参数文件。手写 C++ 承担运行时几何计算。辅助核验和成图使用本机 Python 3.12.7、NumPy 1.26.4、Pillow 10.4.0、PyYAML 6.0.1、Requests 2.32.3、Matplotlib 3.9.2。用户目录中另有 NumPy 2.x，与该环境的 Matplotlib 扩展 ABI 不匹配，一键脚本默认通过 Python 的 `-s` 使用同一环境内的包。vcpkg 方案在同机用 Eigen 3.4.1、GoogleTest 1.17.0、yaml-cpp 0.8.0 完成全部 34 项测试。[默认构建](../reports/phase1/build/configure.log) · [vcpkg 复验](../reports/phase1/vcpkg/ctest.log)

训练阶段的整卡采样峰值为 2.522 GB，低于 3.2 GB 门限。部署阶段对目标进程单独采样，四后端最高为前景复核模式的 384.50 MB，低于 800 MB 门限。`nvidia-smi` 的 `memory.used` 包含桌面和其他进程。[训练资源](../reports/phase3/resources.json) · [部署采样](../reports/phase8/inference/summary.json)

## Phase 2 原生标定环境

启用 `-DVE_BUILD_CALIBRATION=ON` 或 `scripts/build.ps1 -Calibration` 后，通过 CMake 配置包链接 OpenCV 的 core、imgproc、calib3d、imgcodecs。Windows 脚本在当前进程内将该 SDK 的 DLL 目录加入 PATH，可通过 `-OpenCVDir` 显式选择。此轮使用已安装的 x64 OpenCV 4.10.0、MSVC 19.44 和两个编译作业，CPU 完成全部标定。SDK 由运行机器提供。一键脚本在原 Python 环境中使用 SciPy 1.13.1 独立求姿和复算，通过 Matplotlib 的 Agg 后端成图。[SDK 发现脚本](../scripts/opencv_toolchain.ps1) · [实际找到的四个模块](../reports/phase2/build/configure.log) · [Python 依赖](../python_lab/calibration/requirements.txt)

标定路径实例化固定尺寸 Eigen 矩阵时，Eigen 3.4.0 的模板常量分支触发 MSVC C4127。对随包版本解压后的八处常量判断改用 C++17 `if constexpr`，并将归约的空尺寸判断等价写为 `size()==0`。原始归档仍按原 SHA-256 校验，项目继续启用 `/W4`。安装版 Eigen 使用其自身源码。全新 Release 构建完成 66 个编译／链接步骤。[兼容修改](../cmake/EigenCxx17.cmake) · [完整构建](../reports/phase2/build/build.log)

## 两个本机工具链问题

1. **增量编译漏跟踪头文件。** 中文 MSVC 输出 `/showIncludes` 时，初次配置得到的本地化前缀发生了错误转码。Ninja 对核心目标登记了 0 个依赖。构建脚本把配置和编译置于同一 UTF-8 代码页，结束时恢复代码页，并在每次构建后查验实际依赖表。修复后记录了 162 个依赖。仅更新公共头文件时间戳就触发 3 个翻译单元重编，第二次检查回到 `no work to do`。[修复前](../reports/phase0/release/ninja-before.log) · [依赖表](../reports/phase0/verified/ninja-deps.log) · [实际增量重编](../reports/phase0/incremental.log)
2. **ORT 头文件与运行时版本错配。** 将 SDK 目录放在 PATH 首位时，探针仍载入 `System32` 的 ORT 1.17.1，只支持到 API 17。体检脚本将 SDK 的 DLL 放在探针可执行文件旁，并打印实际载入路径。复测得到 ORT 1.22.1、API 22 和两个执行提供程序。可用 `-GpuPython` 指定 PyTorch 解释器，用 `-SdkPrefix` 指定含 `include/` 和 `lib/` 的独立 SDK。[默认加载记录](../reports/phase0/native-ort-path.log) · [修复后记录](../reports/phase0/native-ort.log) · [探针源码](../scripts/probe_ort_sdk.cpp)

## 手工运行 CMake

在 VS x64 开发者 PowerShell 中进入工程根目录后执行以下命令。项目基于 CMake 3.20 的预设格式。Linux 下可使用相同的三个预设命令，Linux 构建实测状态为 `UNTESTED`。[CMake 预设格式](https://cmake.org/cmake/help/v3.20/manual/cmake-presets.7.html)

```powershell
chcp 65001
cmake --preset release
cmake --build --preset release
ctest --preset release
```

## 完整发布构建

实测主机为 Windows x64、i7-12700H、16 GB、RTX 3050 Laptop 4 GB。完整发布使用 MSVC 19.44、CMake + Ninja、C++17 Release、OpenCV 4.10、ONNX Runtime GPU 1.20.0、PCL 1.14.1（对照目标）、Open3D C++ 0.19.0（诊断）和 MSVC OpenMP。CUDA 轮次使用 CUDA 12 与 cuDNN 9 的运行库，`run_delivery.ps1` 从指定的 CUDA Python 环境定位 DLL，进程显存单独采样。阶段 0 的 ORT 1.22.1 探针是独立的历史环境体检。[一键入口](../scripts/run_delivery.ps1) · [四后端采样](../reports/phase8/inference/summary.json) · [依赖来源](../third_party/README.md)

从仓库根目录执行 `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_delivery.ps1 -Jobs 2`。脚本优先使用已有的 Python 3.10 CUDA 环境、OpenCV 和缓存的 SDK。缺少 Python／OpenCV 时，通过 conda 建立项目私有环境。`-Python` 指解释器，`-OpenCVDir` 指含 `OpenCVConfig.cmake` 的目录或其安装前缀，`-Open3DDir` 指含 `Open3DTargets.cmake` 的 Windows SDK 目录。渲染需要有可用 OpenGL 驱动的桌面。OpenCV 使用 Qt6 的发行包另需可加载的 `qwindows.dll`，脚本从同一个前缀解析插件目录。[工具链发现](../scripts/opencv_toolchain.ps1) · [原生渲染](diagnostics.md)

`reference` 构建启用 `-BaselineKernels`，`release` 构建启用标定、原生推理的发布模型测试、配准、PCL 对照和可视化。两棵 CMake 构建树相互独立。阶段脚本仍可分别运行标定、训练、推理一致性与配准对照。全量发布命令加载冻结模型，训练复现另见数据划分、超参与显存日志。[训练复现](phase3_segmentation.md) · [推理一致性复验](phase4_inference.md) · [配准精度复验](ppf_and_robust_icp.md)
