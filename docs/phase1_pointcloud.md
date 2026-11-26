# Phase 1　从深度图到场景与工件点云

## 输入、数据所有权与单位

`BopGrabber` 按数值顺序回放 `scene_camera.json` 中的稀疏 ID。每帧读取自己的 `cam_K` 和 `depth_scale`，校验 RGB8／Gray8 与单通道 16 位 PNG 共用同一栅格。BOP 相机条目没有采集时刻，SDK 用 `has_capture_time=false` 标记。`BufferedGrabber` 用容量为两帧的队列预取，将只读共享帧移交给下游。读盘失败时先交付队列中的有效帧，再传播异常。实时源可通过回调交付同一类型的已对齐帧。[采集接口](../include/vision_engine/core/camera_grabber.hpp) · [异步回放](../src/core/buffered_grabber.cpp) · [BOP 读取器](../src/io/bop.cpp)

设原始刻度为 $d$，BOP 的 $s$ 为毫米／刻度，则 $Z=d\,s/1000$ 米。对于像素中心 $(u,v)$，设 $f_x,f_y,c_x,c_y$ 和倾斜项 $k=K_{01}$ 来自该帧。由 $Z[u,v,1]^T=K[X,Y,Z]^T$ 得

$$
y_n=(v-c_y)/f_y,\quad x_n=(u-c_x-k\,y_n)/f_x,\qquad p_C=(Zx_n,Zy_n,Z).
$$

右手光学系 X 向右、Y 向下、Z 向前。工件真值使用 $p_C=R_{C\leftarrow O}p_O+t_{C\leftarrow O}$，旋转为行优先矩阵，平移以米表示。真值和可见掩码按 `(frame_id, gt_index)` 对齐，可区分同类工件。法向和工作台拟合只使用几何输入。模型包围盒是沿官方 CAD 坐标轴逐轴取极值得到的紧包围盒，`bounds_min_m` 和 `bounds_size_m` 分别记录下角点和尺寸。模型 22 为非对称件，19、20、23 带离散对称变换，24 绕模型 Z 轴连续对称。连续轴上的点由 `offset_m` 给出。[工件元数据](../config/objects_meta.yaml) · [CAD 读取](../src/io/mesh.cpp)

## 深度清洗与掩码

1. 深度转换后排除非有限值、零和配置量程外的值。保留无测量标记，后续不会对空洞生成三维点。
2. 对每个有效中心像素，将 3×3 邻域按深度差分为同层（$|\Delta z|\leq\tau$）、较近、较远三组。与同层相邻点不足，且同时跨越近远两层时，判为混合回波。另一种拒绝情形是中心完全孤立，且至少三个异层有效邻点支持这个判断。完整邻域的默认同层门槛为 2 个邻点。图像边界的同层门槛按在界邻域数向上取整缩放。一次判决始终读取同一幅输入图，避免遍历方向影响结果。`flying.pgm` 中 255 标记本步剔除的位置。
3. 在保留下来的像素上作归一化保边双边滤波。权重为 $w_{ij}=\exp[-\|u_i-u_j\|^2/(2\sigma_s^2)-(z_i-z_j)^2/(2\sigma_r^2)]$，输出 $\sum_jw_{ij}z_j/\sum_jw_{ij}$。超出跳变阈值的邻点和空洞不参与。当前半径 2 px，空间标准差 1.25 px，深度标准差 4 mm，跳变阈值 15 mm。细薄零件需要特别关注邻域支持数和边缘真值误删。
4. 实例分支将**官方可见掩码**用半径 1 px 的方形结构元腐蚀，图像外视为 0。在同一帧已清洗的深度中仅反投影腐蚀后的位置。增加腐蚀半径会扩大边界保护区，也可能清空仅剩薄边的遮挡目标。[深度与掩码实现](../src/pointcloud/rgbd.cpp) · [单元测试](../tests/pointcloud_test.cpp)

## 场景几何

| 算子 | 规则与参数影响 |
| --- | --- |
| 工作空间 | 相机系内闭区间直通，当前 X 为 ±0.32 m，Y 为 ±0.26 m，Z 为 0.35–1.15 m。传感器清洗量程另设 0.30–1.30 m。导出独立 `raw.ply` 保留原测量在工作空间内的彩色点。 |
| 体素 | 哈希键为 $(\lfloor X/l\rfloor,\lfloor Y/l\rfloor,\lfloor Z/l\rfloor)$，$l=2.5$ mm。按体素聚合位置和 RGB，输出质心和平均色，顺序由该体素第一次出现决定。增大边长会损失窄槽和尖角。 |
| RANSAC 平面 | 用三点叉积求单位法向，按固定方向先验定向并门控（50°），以 $\lvert n^Tp+b\rvert\leq3$ mm 计内点，比较内点数及残差。220 次采样，随机种子 1729。最优候选用内点中心化散布矩阵做正交最小二乘细化。内点同时达到 100 个及体素数的 25% 才删除支撑面带内的点。遮挡或低视角下可返回 `detected=false`，此时保留场景几何。 |
| 半径离群点过滤 | 自建三维中位数 KD 树执行精确球邻域查询，8 mm 内至少需要 4 个**其他**点。树以分割面到查询点的距离剪枝，同时用有界堆保留最近候选。增大要求会进一步侵蚀稀疏边缘。 |
| 法向 | 在 12 mm 球内取最多 18 个近邻（包括查询点），Welford 方法累积中心化散布矩阵 $S=\sum_i(p_i-\bar p)(p_i-\bar p)^T$。使 $\sum_i[n^T(p_i-\bar p)]^2$ 最小且 $\|n\|=1$ 的解，是 $S$ 最小特征值对应的单位特征向量。对称 Jacobi 旋转求解，剔除点数不足、重合或共线的邻域。若 $n^T(0-p)<0$ 则翻转法向，使其朝向相机。 |

实例分支独立执行工作空间、体素、离群点及法向处理，保留平面状工件。场景 `clean.ply` 用于观察清洗结果。完整工位障碍几何可从单独保留的 `raw.ply` 读取。PLY 为 little-endian binary，每顶点 27 字节，依序为 float32 的 `x,y,z,nx,ny,nz` 和 uint8 的 `red,green,blue`。原始点云的法向栏为零。`summary.json` 在整次回放成功后发布，`cloud_directory` 指向与本次摘要配套的一代点云。[场景与实例管线](../src/pointcloud/pipeline.cpp) · [体素与平面](../src/pointcloud/geometry.cpp) · [邻域查询](../src/pointcloud/spatial.cpp) · [散布矩阵](../src/pointcloud/scatter.hpp)

## 如何判读验收

- 独立 Python 程序解码原始 PNG，以 NumPy 反演每一条有效光线，比较整个工作空间的 PLY 坐标和 RGB，检查实例像素数、腐蚀结果、单位法向及朝向。官方世界系 Z 轴及原点仅在结束后用于检查两个已拟合平面的角度和距离。针对这三帧设置了回归预期，结果用于这个固定子集。[独立核验](../python_lab/dataset_tools/verify_phase1.py) · [逐帧报告](../reports/phase1/verification.json)
- 帧 `000493` 视角为 15°。把最低支持比例设为 12% 时，一块局部表面取得 1,452 个内点，其法向与参考世界 Z 轴相差 37.07°。提高到 25% 后，该帧输出无可靠底板。两个可见实例的测得深度全部超出配置量程，摘要明确标记 `no_usable_depth`，导出零顶点 PLY。其余空实例原因还包括腐蚀后为空、工作区外及近邻不足。[单参数对照实测](../reports/phase1/plane-support-experiment.json)
- 对飞点算子单独使用模型 19 生成可控样本。三角形按透视正确的逆深度插值并进行深度测试，叠加真实网格自遮挡、显式前景遮挡片、光照变化、高斯深度噪声和边缘空洞。记录注入的飞点真值，按像素比对 C++ 的 `flying.pgm`。测试帧和合成帧通过同一个 C++ 读取器。真实 T-LESS 的逐像素飞点真值缺失，真实帧只报告剔除数量。[生成器与判定](../python_lab/dataset_tools/synthetic_scene.py) · [当前阶段验收](../PROJECT_STATUS.md)

复现入口为 `scripts/run_phase1.ps1`，输入、输出及单帧命令见 [README](../README.md)。参数单位和默认值见 [pipeline_config.yaml](../config/pipeline_config.yaml)。
