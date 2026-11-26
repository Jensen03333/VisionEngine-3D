# 依赖来源与许可证

离线交付目录 `distfiles/` 保存四个上游原始源码压缩包，在线源码构建与离线构建共用同一套 SHA-256 校验。版本和完整摘要见 [基础依赖](../cmake/Dependencies.cmake) 与 [Phase 1 依赖](../cmake/Phase1.cmake)。

| 源码包 | 本阶段用途 | 上游许可 |
| --- | --- | --- |
| `eigen-3.4.0.tar.gz` | `Eigen/Core` 的固定尺寸相机内参矩阵 | 以 MPL-2.0 为主。完整源码含分别授权的文件，各许可文本随包保留。见 [Eigen 3.4.0 许可说明](https://gitlab.com/libeigen/eigen/-/blob/3.4.0/COPYING.README)。 |
| `googletest-1.15.2.tar.gz` | 仅用于编译测试目标 | BSD-3-Clause，见 [GoogleTest 1.15.2 许可证](https://github.com/google/googletest/blob/v1.15.2/LICENSE)。 |
| `lodepng-7b2893e.tar.gz` | BOP 回放的 PNG 解码和测试栅格编码 | zlib 许可，提交 `7b2893e35891c0c85bee5595caafaf3c2044b409`。[带原始许可的上游代码](https://github.com/lvandeve/lodepng/blob/7b2893e35891c0c85bee5595caafaf3c2044b409/lodepng.h) |
| `yaml-cpp-0.8.0.tar.gz` | BOP JSON、引擎参数和工件元数据 | MIT。[上游许可](https://github.com/jbeder/yaml-cpp/blob/0.8.0/LICENSE) |

Phase 2 使用运行机器提供的 OpenCV 4 原生 SDK。本次验收版本为 4.10.0，四个模块为 core、imgproc、calib3d、imgcodecs，项目通过其 CMake 配置包链接。OpenCV 4.10.0 采用 Apache-2.0。[构建入口](../cmake/Phase2.cmake) · [OpenCV 4.10.0 许可证](https://github.com/opencv/opencv/blob/4.10.0/LICENSE)

Eigen 同时用于手眼的等距变换、四元数和线性代数。随包版本在 MSVC 标定构建时对解压出的模板头应用 C++17 常量分支兼容修改。修改与原始源码均可从包内重建，Eigen 原始许可与版权声明随归档提供。[兼容修改全文](../cmake/EigenCxx17.cmake) · [环境与实测](../docs/environment.md)

项目原创代码采用 MIT。Phase 0 的 2×2 栅格由冒烟程序生成。Phase 1 的 T-LESS 图像、CAD 及其选帧和清洗衍生物保留 CC BY 4.0 作者署名与许可。Phase 2 的原始棋盘图像和机器人记录来自 USDA 的公开数据。[项目代码许可](../LICENSE) · [数据出处与改动说明](../datasets/README.md)

## 原生推理、对照与可视化

| 依赖 | 版本和用途 | 来源与许可 |
| --- | --- | --- |
| ONNX Runtime | 1.20.0，C++ API 和匹配的 CPU／CUDA 执行提供程序 | MIT。恢复脚本锁定 wheel 及 C++ SDK 文件摘要。[恢复脚本](../scripts/prepare_phase4_ort.py) · [上游许可](https://github.com/microsoft/onnxruntime/blob/v1.20.0/LICENSE) |
| PCL | 1.14.1，为真实与受控基准提供官方 ICP 对照目标 | BSD，保留 PCL 及随包依赖的许可。脚本固定 PCL、Boost、FLANN、LZ4 的构建与摘要。[恢复脚本](../scripts/prepare_phase6_pcl.py) · [上游许可](https://github.com/PointCloudLibrary/pcl/blob/pcl-1.14.1/LICENSE.txt) |
| Open3D | 0.19.0，使用 C++ Visualizer、点云、网格和原生 OpenGL 视口 | MIT。Windows SDK 按 SHA-256 恢复，运行时同时加载发行包内的 TBB。[恢复脚本](../scripts/prepare_phase8_open3d.py) · [发行包](https://github.com/isl-org/Open3D/releases/tag/v0.19.0) · [上游许可](https://github.com/isl-org/Open3D/blob/v0.19.0/LICENSE) |
| OpenCV | 4.10.0，诊断另用 highgui、imgcodecs 和 imgproc | Apache-2.0。运行机器提供桌面显示后端。[构建入口](../cmake/Phase8.cmake) · [上游许可](https://github.com/opencv/opencv/blob/4.10.0/LICENSE) |

NVIDIA 驱动、CUDA 与 cuDNN 由运行机器／对应发行包提供。Ultralytics 衍生模型及训练权重的许可证随交付物保留，模型文件名带内容指纹，清单记录完整 SHA-256、对象顺序和输入输出约定。[模型清单](../models/phase3_model.json) · [模型许可证](../models/LICENSE-AGPL-3.0.txt)
