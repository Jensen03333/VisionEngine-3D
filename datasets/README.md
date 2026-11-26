# 实例分割、标定与点云数据来源

## Phase 3 T-LESS 实例分割

使用同一固定版本的两个 BOP T-LESS 归档。单件训练序列 19、20、22、23、24 提供带掩码的真实工件外观。按帧号排序，每 17 帧取一帧，共 309 个单件视角。BOP19 的 8 个堆叠采集场景按整场分配，纯负例场景 1、4、12 每四个已发布视角取一张，其余所选场景取全部 50 张。场景 14 全部留作测试。此划分用于五种工件的自定义实验。[数据发布版本](https://huggingface.co/datasets/bop-benchmark/tless/tree/5fd309a04476a842d93abfb584fba9ee7caecdf1) · [采集划分与评测口径](../docs/phase3_segmentation.md)

原始数据位于 `raw/tless_phase3/`，含 RGB、可见实例 PNG、位姿／可见性条目与逐文件哈希，2,915 个归档成员均可从固定源重建。生成目录 `generated/phase3/` 包含各组独立的图像清单、YOLO 多边形标签、原分辨率 COCO RLE、图片来源和划分审计。训练的 160 张合成图仅使用训练侧实拍背景和单件裁片，应用平面仿射变换、亮度扰动和堆叠遮挡。分割数据和诊断图沿用下文 T-LESS 作者署名与 CC BY 4.0 许可。[源指纹](phase3_sources.json) · [逐图来源与标签质量](../reports/phase3/split.json)

```powershell
python -s python_lab/dataset_tools/fetch_phase3.py
# 使用本地官方 ZIP
python -s python_lab/dataset_tools/fetch_phase3.py --archives D:/bop/archives
```

## Phase 2 实拍棋盘与机器人位姿

采用 Amy Tabb 发布的 USDA DS1。采集设备为 Sony XCD IEEEb 640 × 480 相机和 Denso VS-6577GM-B 机器人，8 列 × 6 行内角点，格宽和格高均为 28.5 mm。公开数据包包含原始图像、棋盘说明、机器人位姿和设备说明。美国政府数据目录将该数据列为美国公共领域。[USDA 数据与作者署名](https://doi.org/10.15482/USDA.ADC/1340592) · [政府目录许可说明](https://catalog.data.gov/dataset/data-from-solving-the-robot-world-hand-eyes-calibration-problem-with-iterative-methods)

`raw/phase2_ds1/` 中的 88 张 PNG 按原编号 `0…87` 与 `robot_cali.txt` 配对。机器人文件记录 `T_tcp_base`，平移以毫米表示。读入时换算为米并取逆得到 `T_base_tcp`。DS1 采集中的竖直棋盘朝向稳定，将八角点长边的正向约定为图像向上，逐帧消除无标记棋盘可能出现的 180° 序号翻转。此约定仅适用于这种安装，自有棋盘需在各帧维持统一的板系。每五张的第一个编号 `0,5,…,85` 在拟合前预留，其余 70 张用于拟合。

另附同一数据的作者估计表 `reference_camera.txt` 与 `reference_axzb.txt`，用来独立对照。从原图计算的主结果仅以图像和机器人记录为输入。两表取自固定版本的 OpenCV 测试数据。93 个文件逐一校验 SHA-256。复现包包含这些原始输入，去畸变图片、残差图和统计表由项目脚本生成。[逐文件清单与划分](phase2_manifest.json) · [对照表来源与坐标说明](https://github.com/opencv/opencv_extra/blob/dd1fbd0717ef4d83f86899b4144fdd9bc0364a5f/testdata/cv/robot_world_hand_eye_calibration/README.md)

```powershell
python -s -B python_lab/dataset_tools/fetch_phase2.py
# 指定已有的官方原始归档
python -s -B python_lab/dataset_tools/fetch_phase2.py --archive D:/datasets/DS1.zip
```

实拍测量与已知真值轨迹分别记录在 `reports/phase2/handeye.json` 和 `reports/phase2/noise_trials.csv`。后者的每行含生成种子、安装方式、停位数、转轴范围、测量标准差、求解方法和与预设外参的误差。[复现与验收](../docs/calibration_math.md)

## Phase 1 T-LESS 实拍与 CAD

这套验收数据来自 T-LESS 的真实 PrimeSense CARMINE 1.09 结构光相机。选用 BOP19 测试子集场景 14 的三个仰角，可在相同场景比较工作台可见面积、遮挡和有效深度的变化。后续划分训练集时应隔离整个测试场景。[T-LESS 作者项目页](https://cmp.felk.cvut.cz/t-less/) · [BOP 数据格式](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md)

| 数据 | 选择 |
| --- | --- |
| 图像 | `test_primesense/000014` 的 `000002`、`000253`、`000493`，720 × 540。每帧含 RGB、16 位单通道深度与 7 个官方可见实例掩码。 |
| CAD | 原始三角网格 `19、20、22、23、24`。物体系尺寸和位姿平移在 BOP 中以毫米记，进入 SDK 后换算为米。 |
| 标注 | 保留所选帧的全部相机、位姿和可见性条目。`scene_gt.json` 的实例下标对应 `mask_visib/{frame}_{gt_index}.png`。 |
| 来源 | BOP 官方仓库 `bop-benchmark/tless`，修订 `5fd309a04476a842d93abfb584fba9ee7caecdf1`。原始压缩包为 `tless_test_primesense_bop19.zip` 和 `tless_models.zip`。[固定版本](https://huggingface.co/datasets/bop-benchmark/tless/tree/5fd309a04476a842d93abfb584fba9ee7caecdf1) |

`raw/tless_phase1/` 有 36 个清单文件，共 4,908,372 字节。PNG 和 CAD 保留归档成员的原始内容，四份 JSON 仅摘录所选记录并重排缩进。`phase1_manifest.json` 记录交付字节的 SHA-256。随交付包附上该小子集。源码仓库按 `.gitignore` 排除原始数据，可运行以下命令恢复。远程读取采用 HTTPS 字节范围请求，另支持已有官方 ZIP 的目录。随后重复执行会在本地验证已有文件。[逐文件摘要](phase1_manifest.json) · [下载脚本](../python_lab/dataset_tools/fetch_phase1.py) · [从空目录下载并校验 SHA-256的日志](../reports/phase1/fetch-roundtrip.log)

```powershell
python -s -B python_lab/dataset_tools/fetch_phase1.py
# 使用已有压缩包时
python -s -B python_lab/dataset_tools/fetch_phase1.py --archives D:/bop/archives
```

`generated/` 存放本机回放生成的 PLY、飞点二值图和摘要。`assets/phase1/` 中的图包括实拍 RGB 和从同一帧计算的点云。合成测试以模型 19 为基础，经三角形深度缓冲渲染、光照变化、遮挡、加噪、空洞和飞点注入得到，位于独立目录，并带种子及缺陷真值。

**数据署名**　T. Hodaň, P. Haluza, Š. Obdržálek, J. Matas, M. Lourakis, X. Zabulis. *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*. IEEE WACV, 2017. 数据、CAD 及本项目随附的选帧、点云与图像衍生成果按 CC BY 4.0 提供。复用时保留作者、来源、许可及改动说明。[原作与许可声明](https://cmp.felk.cvut.cz/t-less/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
