# Phase 4 · 从原始像素到工件点云

同一份模型清单驱动 CPU FP32、CUDA FP32 和 CUDA FP16。SDK 接收注册到深度网格的 RGB8 或 Gray8，返回原图坐标下的每实例类别、置信度、连续坐标框和逐像素掩码。加载时核对发布字节数和 SHA-256，再把同一块已校验的内存交给 ORT 建立会话。模型输入、两个输出的名称、数量、标量类型、静态维度以及图内类别顺序均须与清单一致。T-LESS 类别名称中的工件编号还须与 BOP ID 相符。会话持有可复用缓冲区，串行保护同一引擎的并发调用。[SDK](../include/vision_engine/infer/ort_seg_engine.hpp) · [会话及 CUDA 配置](../src/infer/ort_seg_engine.cpp) · [模型清单](../models/phase3_model.json)

## 输入网格

设原图宽高为 \(W,H\)，网络边长 \(S=512\)，缩放率 \(g=S/\max(W,H)\)。有效图宽高为 \(w=\operatorname{roundEven}(Wg),h=\operatorname{roundEven}(Hg)\)，左、上填充分别为 \(\lfloor(S-w)/2\rfloor,\lfloor(S-h)/2\rfloor\)。余下的奇数像素放在右侧或下侧，填充值为 114。目标像素中心 \(u\) 对应源横坐标 \((u+1/2)W/w-1/2\)，纵向同理。在相邻两行、两列上用 11 位定点权重插值，按 8 位线性缩放的舍入顺序写出 RGB 平面，再除以 255。灰度值复制到三个通道。半精度图在归一化之后转换为 IEEE binary16。验证脚本用 OpenCV 与 Ultralytics 独立生成输入，逐元素核对实际进入 C++ 会话的张量。[输入与插值实现](../src/infer/segmentation.cpp) · [独立参考](../python_lab/export_onnx/align_phase4.py)

## 检测与原型掩码

检测头有 5,376 个锚点，每列的前 4 行为中心和宽高，后接 5 个类别概率及 32 个带符号的原型系数。每个锚点取最高类别概率 \(s\)，以 Phase 3 的采集阈值 \(s>0.001\) 选出候选。按置信度降序处理，等分按锚点顺序。对同类框计算连续坐标交并比 \(|A\cap B|/(|A|+|B|-|A\cap B|)\)，大于 0.70 时抑制，最多保留 100 个候选。NMS 后的完整候选数决定裁框舍入方式，只有达到冻结工作点 \(s\geq0.60\) 的候选需要计算掩码。提高工作点会减少输出实例，提高 NMS 阈值会保留更多相邻或重复候选。[筛选及 NMS](../src/infer/segmentation.cpp) · [原始评测口径](phase3_segmentation.md)

把原型展成 \(P\in\mathbb{R}^{32\times(128\cdot128)}\)。第 \(i\) 个候选的系数行向量 \(a_i\) 给出前景 logit 图 \(L_i=\operatorname{reshape}(a_iP)\)。在 128 网格先去掉 letterbox 边界，再以半像素中心和边界复制进行双线性插值。权重 \((1-d_x)(1-d_y),d_x(1-d_y),(1-d_x)d_y,d_xd_y\) 作用于相邻四个 logit。由于单调 sigmoid 在零点等于 0.5，前景可直接取插值结果大于零的像素。C++ 只计算还原后原图框内的像素，框外保持零。空掩码不产生实例。将零阈值提前到插值之前会改变物体边缘。[矩阵乘法、插值与裁剪](../src/infer/segmentation.cpp)

对齐 Phase 3 的原图分辨率 CPU 后处理约定。边界框先反变换并裁到传感器范围。在候选数少于 50 时，框端点按最近偶数舍入，使用左闭右开整数切片。从 50 个起，参考实现对浮点端点直接比较整数坐标，等效于取上整。三个后端共用这套原图后处理。预测回放从同一个只读 RGB-D 帧取深度，执行 Phase 1 的掩码腐蚀、反投影、工作区裁剪、体素、离群点过滤和法向估计。工件点坐标采用米制光学系，X 向右、Y 向下、Z 向前。[匹配参考版本](../python_lab/train_seg/requirements.txt) · [回放入口](../apps/run_vision_pipeline.cpp) · [实例点云](../src/pointcloud/pipeline.cpp)

## FP16 前景复核

`cuda-fp16` 全程使用交付的半精度图。`cuda-fp16-checked` 额外加载同一检查点的 CUDA FP32 图，逐帧记录是否复核。两个模式都保持 0.60 的工作点与 0.70 的 NMS 阈值。[执行路径](../src/infer/ort_seg_engine.cpp)

63 张独立验证图用来测量 FP16、FP32 各锚点的类别概率差和四边坐标差。概率界取全体最大值，向上圆整到 1/2048。对可能到达工作点的锚点，边坐标界取最大误差，向上圆整到半个网络输入像素。与两份模型摘要绑定的发布参数是概率半径 0.02392578125、边坐标半径 0.5 px。每次验收从验证集重新计算这两个参数。[原始逐帧测量](../reports/phase4/validation-margins.csv) · [发布参数](../models/phase4_precision.json) · [校准脚本](../python_lab/export_onnx/calibrate_phase4.py)

置信度和框坐标足以诊断工作点或 NMS 翻转。即便这两项都稳定，原型 logit 接近零的像素仍会翻转。复核模式扫描 NMS 前的全部类别概率，取最大值 \(s_{\max}\)。设验证集概率余量为 \(r_s\)，冻结工作点为 \(t\)。当 \(s_{\max}\ge t-r_s\) 时，用原始归一化输入执行 CUDA FP32 前向，重新解码该帧的全部实例。其余帧在校准余量内满足 \(s_{\max}+r_s<t\)，保留半精度空结果。每帧记录实际分支，两份会话的延迟及常驻显存均计入实测。此余量来自 63 张验证图，在新传感器或分布上的漏检风险仍需通过实拍数据验证。[复核决策](../src/infer/ort_seg_engine.cpp) · [独立三端验证](../python_lab/export_onnx/align_phase4.py)

## 实测口径

- 三端使用完整留出图像清单。PyTorch 从 Phase 3 检查点在 CPU 上做 FP32 参考前向，Python ORT 和 C++ ORT 分别从冻结的 ONNX 图独立执行。半精度另开进程，在 CUDA 上运行同一检查点的 PyTorch FP16 前向。Python 两端使用 Ultralytics 的 NMS 和原图解码，全部 FP32 参考掩码还与 Phase 3 归档逐实例比对。逐帧在筛选前计算框、分数、系数及原型的最大绝对误差，并单独记录全部输入元素的最大误差。[逐帧核验实现](../python_lab/export_onnx/align_phase4.py)
- 一致性按同帧同工件类别做一对一最大总 Mask IoU 匹配。每类分母为两端实例数的较大值，多出的实例记零，双空帧独立统计。严格验收同时要求平均 IoU 超过 0.995，且逐实例 IoU 超过 0.995 的比例大于 99.5%。同版本、同图、同执行配置的 Python ORT 与 C++ ORT 还要逐元素核对输入、检测头和原型头。复核模式在 Python 独立运行两个会话并逐帧核对选择的精度。在全部后端与点云回放完成后，脚本将各项结论写入 `acceptance.json`，任一后端未达标即以非零状态退出。[验收代码](../python_lab/export_onnx/verify_phase4.py) · [阶段记录](../PROJECT_STATUS.md)
- 四个原生进程顺序测量，各预热 6 帧，然后按相同顺序各运行整套实拍图一次。单帧计时从内存中的原始栅格到 CPU 上可用的实例掩码，包含张量打包、同步推理和解码，PNG 读取、保存和点云几何另计。FPS 为 1000 除以每帧总耗时均值。P95、P99 在单帧总耗时上取分位数。另开进程使用 ORT 节点剖析核验卷积的实际执行提供程序。[原生计时程序](../apps/run_seg_benchmark.cpp) · [采样及剖析](../python_lab/export_onnx/verify_phase4.py)
- 在 Windows 上，独立进程用 CUDA 驱动取得设备 0 的 LUID，同时读取该适配器上目标 PID 的 WDDM 本地预算用量和 PDH 专用显存。进程注册前和退出时 WDDM 可能没有条目，CSV 留空，另一路 PDH 独立查询。以 10 ms 为目标周期覆盖进程启动、建图、预热、推理和退出，同时记录整卡 NVML 与可用主存。取两种进程计数器较大峰值检查十进制 800 MB 红线。ORT CUDA arena 限额为 256 MiB，驱动与计算库在该限额之外。CUDA 使用按需扩展、启发式卷积算法和受限工作区。FP32 关闭 TF32，FP16 允许 cuDNN 使用 Tensor Core 执行半精度图。[监控实现](../python_lab/export_onnx/measure_phase4.py) · [ORT 官方 CUDA 配置及版本兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## 复现

Windows x64 需要 Phase 3 的 Python 3.10 环境、已发布模型、现有测试划分，以及 CUDA 12.x 和 cuDNN 9.x 的运行库。脚本从本地 PyTorch 安装发现 DLL 目录，也接受 `-CudaBin`。原生进程只加载 ORT 和所需的计算库。首次准备使用锁定摘要的 Windows CUDA wheel，并从同版 NuGet 提取头文件和导入库。缓存保存在项目的 `.cache`。构建和验收脚本在仓库根目录运行。[依赖准备脚本](../scripts/prepare_phase4_ort.py) · [构建入口](../scripts/run_phase4.ps1)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase4.ps1 -Jobs 2
```

回放入口的 `--backend` 接受 `cpu`、`cuda-fp32`、`cuda-fp16` 和 `cuda-fp16-checked`。以下命令从真实深度和彩色图像产生按预测序号标识的原图掩码与点云，完整场景参数沿用 Phase 1 配置。直接运行 CUDA 可执行文件时，将同一 CUDA/cuDNN DLL 目录加入当前进程的 PATH。

```powershell
.\build\phase4-release\run_vision_pipeline.exe --backend cuda-fp16 --frame 253 --output datasets/generated/phase4
```
