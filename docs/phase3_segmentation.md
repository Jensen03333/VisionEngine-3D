# Phase 3 工业工件实例分割

本阶段用单张 PrimeSense RGB 图像分割项目 CAD 目录中的五类 T-LESS 工件。模型的类别索引 0 至 4 分别对应 BOP ID 19、20、22、23、24。每个可见实例保留独立掩码，两个相同 ID 的零件可以同时出现。恢复到原图后的掩码与点云反投影使用同一像素网格。[工件目录](../config/objects_meta.yaml) · [原始数据与许可](../datasets/README.md)

## 本机留出结果

验证集选出的工作置信度为 **0.60**。下表使用原尺寸可见掩码。模型在独立测试中检出 400 个目标实例中的 115 个。其余 285 个漏检也计入最后一列。COCO 的官方匹配实现独立复算得到相同的 115 TP、154 FP、285 FN。[指标 JSON](../reports/phase3/metrics.json) · [独立核验](../reports/phase3/verification.json)

| 划分 | GT 数 | Precision | Recall | Mask mAP50 | Mask mAP50–95 | 匹配 Mask IoU | 漏检计零 Mask IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 验证 | 250 | 51.67% | 37.20% | 42.83% | 30.99% | 86.16% | 32.05% |
| 测试 | 400 | 42.75% | 28.75% | 31.03% | 19.81% | 82.25% | 23.65% |

| 测试工件 BOP ID | 19 | 20 | 22 | 23 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 匹配数／真值数 | 9/50 | 0/50 | 0/100 | 94/100 | 12/100 |
| 误报数 | 25 | 1 | 11 | 98 | 19 |
| Mask AP50–95 | 10.14% | 7.34% | 0.81% | 55.98% | 24.79% |

类别 23 贡献了 115 次命中中的 94 次，也产生了 98 次误报。13 张纯负例图合计产生 20 次误报。285 次漏检中，147 次有同类掩码达到 IoU 0.50，但分数低于工作点。其余实例中，42 次在工作点有异类掩码达到 IoU 0.50，94 次在工作点缺少 IoU 达 0.10 的同类候选，另有 2 次同类定位的掩码 IoU 不足。分类与置信度是这个小样本模型的主要限制。[原始预测](../reports/phase3/test_predictions.json) · [实例诊断](../reports/phase3/test_instances.csv)

**重遮挡漏检。** 可见率低于 30% 的实例命中 **0/30**，部分遮挡命中 **4/76**，可见率至少 70% 时命中 **111/294**。场景 14 帧 000143 中，工件 22 的实例 2 只剩 2,634 个可见像素，可见率为 26.71%。即使将候选分数下探到 0.001，与真值重合最多的候选也被判为工件 24，分数 0.041，IoU 0.190。调低该帧的置信度门槛仍无法恢复一个 IoU 达 0.50 的正确实例。[逐实例记录](../reports/phase3/test_instances.csv)

![场景 14 帧 000143 的重遮挡零件，绿色为工件 22 的可见真值，青色为重合最多的候选](../assets/phase3/occlusion.png)

**邻件边缘溢出。** 94 个匹配实例的真值边界接近另一零件，其中 88 个出现至少一个像素的邻件溢出。场景 14 帧 000326 的工件 23 实例 4 可见率达 97.10%，预测分数 0.814、IoU 0.790。预测多覆盖 4,318 个像素，其中 2,970 个落在其他已标注零件上，2,902 个来自后方同类实例 5。这帧即使类别与匹配均正确，直接按预测掩码取点仍会混入邻件像素。[原始预测 RLE](../reports/phase3/test_predictions.json) · [图像和标注来源](../reports/phase3/split.json)

![场景 14 帧 000326 两个相邻的工件 23，红色为目标预测侵入其他工件的像素](../assets/phase3/edge_spill.png)

## 数据与独立性

| 划分 | 实拍采集组 | 用途 |
| --- | --- | --- |
| 训练 | 堆叠场景 1、8、13。官方单件训练序列 19、20、22、23、24 | 使用 113 张堆叠实拍。将单件实拍的前景裁片放到无目标类别的场景 1 实拍背景上，按遮挡顺序更新可见区域，再加入 160 张合成图。 |
| 验证 | 堆叠场景 4、10 | 63 张实拍。按验证掩码 AP 选权重，再按验证集微平均 F1 选工作置信度。 |
| 测试 | 堆叠场景 12、14、19 | 113 张实拍。场景 14 包含 Phase 1 的三个视角，场景 19 含目标类 24 与干扰工件，场景 12 提供纯负例。 |

这是针对五种已知工件的**自定义跨场景实验**。堆叠实拍来自 BOP 发布的 `test_primesense_bop19`，其中三个场景在本实验内用于训练。分数只适用于上表划分。场景号和采集系列共同组成身份，例如单件训练序列 19 和堆叠测试场景 19 来自两次独立采集。工件类别在三组间共享，测试单位是新的场景。

固定数据清单记录每张图所用的全部相机序列、原始 RGB 路径、解码 RGB 像素 SHA-256、训练标签 SHA-256 及原始掩码标注摘要。程序逐项检查场景归属、合成裁片和背景的来源，拒绝跨集合相同像素、重复图像列表及失配标签。源 ZIP 按固定版本读取，每个成员验证 CRC 和长度，整个子集以有序路径和逐文件 SHA-256 再作指纹校验。[下载与源校验](../python_lab/dataset_tools/fetch_phase3.py) · [数据构建及复验](../python_lab/dataset_tools/prepare_phase3.py) · [分割清单](../reports/phase3/split.json)

以 `scene_gt.json` 的实例序号读取 `mask_visib`。用官方 `px_count_visib` 复核像素数，用 `visib_fract` 分析遮挡。面积为零的掩码没有可见像素。YOLO 训练标签需要单个多边形点列，`polygon` 将各孔洞与离散轮廓的闭合游走用往返边连接，并逐实例记录重栅格化 IoU 的分布摘要。极小掩码若没有非零面积轮廓，计入不可表达数量。验证工作点、最终测试 AP 和诊断直接使用原尺寸二值掩码的无损 COCO RLE，包含所有至少一个可见像素的目标。

全量核验找到 4 个 PNG，其可见面积比官方摘要各多 1 像素。所有源文件均通过固定指纹检查。训练侧有一个 3 像素的合成实例无法形成有面积的训练多边形。训练／验证／测试标签重栅格化平均 IoU 为 0.99174、0.99494、0.99393。测试集中最差的实例仅有 28 个可见像素，分成 3 块，多边形 IoU 为 0.45161。独立评分保留了这 28 个像素。[原数据差异](../reports/phase3/source-annotation-check.json) · [逐集合轮廓核验](../reports/phase3/polygon-audit.json)

## 模型、训练与显存

使用 COCO 预训练 YOLO11s-seg，固定前十个模块，优化后续特征融合、检测与掩码头。令原型平面为 $P_k(u,v)$，实例系数为 $a_{ik}$，则每个位置的前景概率为 $\sigma(\sum_{k=1}^{32} a_{ik}P_k(u,v))$。训练在目标框内计算逐像素二元交叉熵，按目标框面积归一化，与分类、框回归和分布焦点损失共同优化。模型的三个检测步长为 8、16、32。提高输入边长能保留较细的间隙，同时增加特征图和激活的显存开销。[上游固定版本分割头](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/nn/modules/head.py) · [训练损失](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/utils/loss.py)

默认输入 512 × 512、batch 4，AdamW，最多 36 轮，验证掩码 AP 连续 12 轮无改善时早停。随机种子为 1729。关闭整集 RAM 缓存，数据加载进程数为 0，验证 batch 同样限为 4。CUDA autocast 与梯度缩放必须实际启用。参考模型 `yolo11n.pt` 仅供上游 AMP 数值自检，实际训练权重来自 `yolo11s-seg.pt`，两个输入检查点均校验 SHA-256。[训练实现](../python_lab/train_seg/train.py) · [官方预训练权重与许可](https://huggingface.co/Ultralytics/YOLO11/tree/8b8ac7d1fae7468f85dbf89670dd66f41f485aab)

将红线按十进制解释为 3,200,000,000 字节。在训练开始前根据桌面占用设定 PyTorch 分配器硬上限，为驱动和其他分配预留空间。NVML 线程每 100 ms 采样整卡显存，同时记录主机可用物理内存和进程工作集。每个训练和验证批次检查采样最高值，训练结束再次检查。PyTorch 另记录已分配、已保留内存的运行时高水位。整卡采样峰值包含当时的 Windows 桌面，采样间隔内的瞬时变化无法由 NVML 日志分辨。[原始采样](../reports/phase3/memory.csv) · [资源摘要](../reports/phase3/resources.json) · [逐轮损失与验证值](../reports/phase3/epochs.csv)

本机使用 PyTorch 2.5.1+cu121、cuDNN 9.1、Ultralytics 8.3.228。训练在第 16 轮早停，最终交付第 4 轮权重。上游验证器按多边形标签计的最高 Mask AP50–95 为 0.33056，第 16 轮为 0.26799。工作点和留出结果使用前述全分辨率评测。训练循环最后一行累计 197.21 秒。整个采样窗口 224.19 秒，初始整卡占用 1.579 GB，2,087 次采样最高 2.522 GB。PyTorch 分配／保留峰值为 702.1／750.8 MB，主机最低可用物理内存为 3.029 GB。[权重选择与环境](../reports/phase3/training.json) · [终端日志](../reports/phase3/train.log)

## 指标与失效归因

在全部测试图（含纯负例）上，以置信度 0.001 收集候选。类别感知 NMS 的框 IoU 阈值为 0.7，每图最多 100 个候选。每个预测掩码恢复到 720 × 540 再与原始真值比较。COCO 的分割 AP 使用每类别 101 点插值精度。mAP50 的 IoU 阈值是 0.50，mAP50–95 对 0.50 至 0.95 的十个阈值以及有真值的类别取均值。测试使用独立验证选定的权重与工作置信度。[官方 COCO 评测实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [项目评测与诊断](../python_lab/train_seg/evaluate.py)

工作点按置信度由高到低处理，预测只可匹配一个同类、尚未匹配且 IoU ≥ 0.50 的真值。定义 $J(P,G)=|P\cap G|/|P\cup G|$，$P_r=TP/(TP+FP)$，$R=TP/(TP+FN)$。在验证集扫描 0.05 至 0.95 的 19 个置信度，选择 F1 最大者，并列取较高阈值。报告提供匹配实例平均 IoU，也提供漏检记零、按所有可见真值计的平均 IoU。后者会反映漏检代价。[验证阈值扫描](../reports/phase3/validation_threshold.json) · [完整指标](../reports/phase3/metrics.json)

重遮挡、部分遮挡和较完整三个区间分别为可见率 $[0,0.3)$、$[0.3,0.7)$ 和 $[0.7,1]$。自动诊断在工作点检查错类高重叠、实例竞争、置信度不足、掩码 IoU 不足，以及缺少同类定位。邻件溢出以 $|(P\setminus G)\cap(\bigcup_{j\ne i}G_j)|$ 像素计，覆盖其余所有已标注零件。以原图 3 像素切比雪夫邻域判定真值边界接近。示例选取重遮挡漏检中可见面积最大者、边界接近的匹配实例中侵入邻件像素最多者。图中绿色是真值边界，青色是预测边界，红色是侵入另一零件的预测像素，橙色是其余多分的像素。诊断名称描述图像上可复核的现象。[逐实例记录](../reports/phase3/test_instances.csv) · [原始预测 RLE](../reports/phase3/test_predictions.json)

## ONNX 交付与复现

同一已选检查点导出 FP32 和原生 FP16 静态 ONNX，opset 17、batch 1。输入为居中补边至正方形、填充值 114、线性缩放、RGB 通道、除以 255 的 NCHW 张量。第一输出依次含输入像素坐标的中心点和框宽高、五类概率、32 个掩码系数，第二输出为 32 个原型平面。图保留原始双输出，供 Phase 4 接入 C++ 后处理。每份图检查完整算子和类型约束、输入输出维度、权重实际精度，并在 Python ORT CPU 上对一张真负例和一张正例运行。运行检查输出形状、有限值、概率范围及原型响应，记录两种精度的张量差异。按内容摘要命名模型，通过后一次更新发布清单。[模型清单](../models/phase3_model.json) · [导出与检查](../python_lab/export_onnx/export_phase3.py) · [本机算子和前向记录](../reports/phase3/onnx.json)

两份图各有 391 个节点，输入 `[1,3,512,512]`，输出 `[1,41,5376]` 和 `[1,32,128,128]`。10,068,751 个初始化器元素分别全部为 FLOAT 或 FLOAT16。FP32 文件为 40,458,540 字节，FP16 文件为 20,267,219 字节。两张验图的两种精度输出间，最高类别概率绝对差 0.004224，最高框分量绝对差 1.909 输入像素。C++ 后处理、三端一致率和 CUDA EP 部署显存属于 Phase 4，状态为 `UNTESTED`。[图检查与输出摘要](../reports/phase3/onnx.json)

准备 Python 3.10 的独立环境，安装 CUDA 12.1 版本的 PyTorch 与其余固定依赖。有现成的兼容 GPU 环境时，可基于该解释器创建项目内 `--system-site-packages` 虚拟环境以复用 CUDA 库。本机依赖包和宿主 MSVC/OpenCV SDK 分别管理。

```powershell
python -m venv .cache/phase3-env
.cache/phase3-env/Scripts/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.cache/phase3-env/Scripts/python -m pip install -r python_lab/train_seg/requirements.txt
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase3.ps1 -Jobs 2
```

Windows 脚本校验数据、运行 Python 回归测试和启用标定模块的完整 C++ 回归、训练、评测并导出。默认新运行产物位于 `build/phase3-release/evaluation/`。可传 `-Python`、`-OpenCVDir`、`-Archives`，或通过 `-ReportDir`、`-AssetDir`、`-ModelDir` 选择交付目录。首次联网仅用于固定版本的公开数据和初始模型。原始子集及两个权重已缓存时可离线复跑。[一键运行](../scripts/run_phase3.ps1) · [依赖清单](../python_lab/train_seg/requirements.txt)

已有交付权重时，可直接用 Python 在 CPU 上重评。也可从固定的预测文件独立复算工作点。后一个命令从 COCO 的匹配记录还原 TP、FP、FN 及漏检记零的 Mask IoU，同时校验训练选权、原始显存序列和交付权重摘要。[独立核验实现](../python_lab/train_seg/verify_phase3.py)

```powershell
$release = Get-Content models/phase3_model.json -Raw | ConvertFrom-Json
.cache/phase3-env/Scripts/python -s python_lab/train_seg/evaluate.py --checkpoint (Join-Path models $release.checkpoint)
.cache/phase3-env/Scripts/python -s python_lab/train_seg/verify_phase3.py
```
