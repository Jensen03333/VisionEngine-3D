# Phase 5–6 工件配准与姿态误差

输入是工件局部系的米制 CAD 和相机光学系的实例点云。输出 `T_cam_obj` 满足 $x_C=R_{CO}p_O+t_{CO}$，旋转为右手主动旋转。JSON 按行写出 $4\times4$ 矩阵，平移单位为米，误差和 RMSE 单位为毫米。`IPoseEstimator::estimate` 只接收有向场景点云，`RobustIcp::refine` 接收模型、场景和初值。回放按工件 ID 缓存 CAD 采样和粗配准模型。PPF 在读取首帧前完成全部模型索引。官方掩码回放使用标注提供的实例 ID，推理回放使用检测器输出的 ID。位姿真值仅供估计完成后计算误差。[SDK 契约](../include/vision_engine/pose/registration.hpp) · [回放调用顺序](../apps/pose_replay.cpp#L47)

## CAD 采样、法向与 FPFH

三角形按面积分配样本，CAD 细分特别密的曲面也按物理面积计权。将累计面积等分为 10,000 个区间，每个区间抽一个位置来选三角形。取两个独立均匀数 $u,v$，在三角形 $(a,b,c)$ 上生成 $a+\sqrt{u}(1-v)(b-a)+\sqrt{u}v(c-a)$。平方根补偿从顶点到对边的面积增长。零面积三角形没有抽样区间。模型法向取按网格绕序计算的单位叉积，要求 CAD 面朝外且绕序一致。场景沿用反投影后朝向相机的 PCA 法向。体素内平均位置和单位法向，并丢弃方向相消的体素。[CAD 采样](../src/pose/model.cpp#L106) · [有向体素](../src/pointcloud/geometry.cpp#L78)

对邻近有向点 $(p_i,n_i),(p_j,n_j)$，取 $d=(p_j-p_i)/\|p_j-p_i\|$，选择 $|n\cdot d|$ 较大的一端为源。交换端点时反转 $d$。记相应法向为 $u=n_s$ 和 $n_t$，建立 Darboux 标架 $v=(d\times u)/\|d\times u\|,\ w=u\times v$。三个角特征为

$$
\alpha=v^\top n_t,\qquad \phi=u^\top d,\qquad
\theta=\operatorname{atan2}(w^\top n_t,u^\top n_t).
$$

刚体运动保留点对距离、点积及有向叉积，故这些量对同时施加的刚体运动不变。重合点和标架退化的点对跳过。将 $\alpha,\phi,\theta/\pi$ 各自均匀量化到 11 个区间，至少有三个有效点对才形成 SPFH。每组直方图单独归一化。设 $h_i$ 为中心点的 SPFH，$a_{ij}=1/\|p_i-p_j\|$，本实现的 33 维描述子为

$$
f_i=\tfrac12\left(h_i+
            \frac{\sum_{j\in N_i}a_{ij} h_j}{\sum_{j\in N_i}a_{ij}}\right).
$$

邻居须有有效 SPFH。仅保留 4 mm 体素级、18 mm 半径内最近的 64 个邻点。特征半径过小会使平面和稀疏边缘缺少区分度，过大则会混入孔洞另一侧或遮挡边界。两遍精确 KD 树查询复用邻域缓冲，每点只持久保存定长直方图。各组归一化和距离加权规则由上式给出。[角特征与两遍直方图](../src/pose/fpfh.cpp#L12) · [PCL 的 FPFH 原理](https://pointclouds.org/documentation/tutorials/fpfh_estimation.html)

## 从描述子到全局粗位姿

在 33 维空间按平方欧氏距离查找最近描述子，单次扫描同时取得两个匹配方向。固定种子的 RANSAC 在双向互为最近邻、场景到模型及模型到场景的匹配中抽取三对点。每条对应边均须满足 $\min(l_m,l_s)/\max(l_m,l_s)\geq0.85$，且短边至少为 1.5 个体素。几乎共线的三角形也会被剔除。分别用首边作 $e_1$，用单位叉积作 $e_3$，取 $e_2=e_3\times e_1$ 构造两个右手正交基。三对点给出的假设为

$$
R=E_sE_m^\top,\qquad t=\bar s-R\bar m .
$$

每一方向独立以 7 mm 欧氏门限和 60° 法向门限检索空间支持。该方向的得分为 $\sum_{\rm inliers}(1-d_i^2/\tau^2)/N$。用两个方向得分的调和平均数排序，兼顾整件 CAD 的可见部分与实测实例覆盖程度。采样验证后在全部体素上复核前 8 个候选，要求双方至少各 6 个内点且模型覆盖率至少 10%。每次尝试最多抽 5,000 个三元组。提高边长比使剪枝更严格，也会拒绝部分受噪声扰动的真匹配。局部面近似重复时，多种全局姿态可以取得接近的支持度。`consensus` 表示几何共识成立，真实姿态误差还需外部真值评估。[特征匹配](../src/pose/fpfh_ransac.cpp#L14) · [三角形预筛与变换](../src/pose/fpfh_ransac.cpp#L66) · [采样与全量验候选](../src/pose/fpfh_ransac.cpp#L119)

## PPF 哈希、滚转票与位姿聚类

令 $d=p_2-p_1$、$u=d/\|d\|$。对有序单位法向 $n_1,n_2$，以 $F=(\|d\|,\arccos(n_1^\top u),\arccos(n_2^\top u),\arccos(n_1^\top n_2))$ 为键。刚体变换下 $d'=Rd$ 且 $R^\top R=I$，故四项不变。以 4 mm 和 $2\pi/30$ 为步长量化后，将每个键映射到一组模型参考点下标和方位角 $\alpha_m$。模型按物理面积采样，索引只依赖 CAD 与配置。[点对量化](../src/pose/ppf.cpp#L77) · [离线索引](../src/pose/ppf.cpp#L183)

构造正交标架 $B=[n,y,n\times y]$，定义 $l=B^\top d$ 及 $\alpha=\operatorname{atan2}(l_z,l_y)$。参考点和法向对齐后余下的自由度是绕局部 $+X$ 的转动，角度为 $\phi=\alpha_s-\alpha_m$。对场景参考点 $s$ 的每个伙伴查同键模型点对，在 $(i,\operatorname{round}(\phi/\Delta\theta)\bmod B_\theta)$ 累加。峰 $(m,\phi)$ 所对应的完整位姿为

$$
R=B_sR_x(\phi)B_m^\top,\qquad t=s-Rm.
$$

每个参考点独立投票。以 $D(i,j)=\max(\|t_i-t_j\|/\tau_t, 2\arccos|q_i^\top q_j|/\tau_R)$ 执行完全链接层次聚类，簇间距离取所有跨簇峰对的最大值。簇内对不同参考点的峰按票数求平移均值与同半球四元数均值，再对模型和场景方向分别检验空间距离与法向一致性。按双向支持与独立参考点数排序，将首选位姿交给下节的 ICP。[二维霍夫投票](../src/pose/ppf.cpp#L208) · [聚类](../src/pose/ppf.cpp#L106) · [验证与排序](../src/pose/ppf.cpp#L307) · [超参数、源码映射与三种 ICP 对比](ppf_and_robust_icp.md)

## 点到平面残差与六维更新

令 $x=Rp+t$，$q$ 是 $x$ 在目标层的最近邻，$n$ 为 $q$ 的单位法向，残差为 $r=n^\top(x-q)$。在当前变换后的模型中心 $c$ 建立局部增量坐标。左乘扰动的一阶展开为 $x'\simeq x+\omega\times(x-c)+v$，故

$$
r'\simeq r + J\xi,\qquad J=[((x-c)\times n)^\top,\ n^\top],\quad
\xi=[\omega^\top,v^\top]^\top.
$$

令 $L$ 为该层模型点距自身质心的 RMS 半径。代码将 $J$ 的前三项除以 $L$，解得 $[L\omega,v]$ 后还原 $\omega$，使旋转与平移列处在可比较的尺度。对当前对应关系做迭代重加权最小二乘，逐对累积

$$
H=\sum_i w_iJ_i^\top J_i,\quad g=\sum_i w_iJ_i^\top r_i,\qquad H\Delta=-g .
$$

只累积 $6\times6$ 对称矩阵的下三角，用带主元的 `Eigen::LDLT` 求解。相对最小主元须超过最大主元的 $10^{-8}$。例如同一平面上的点只能约束法向平移及两个转动，另外三维缺乏观测，SDK 返回 `degenerate`。增大样本数无法恢复缺失的运动约束。[对应点门控](../src/pose/robust_icp.cpp#L33) · [雅可比、规约与 LDLT](../src/pose/robust_icp.cpp#L58)

设 $\Omega=[\omega]_\times,\ \theta=\|\omega\|$。增量的旋转为 $\exp(\Omega)$，平移为 $Vv$，其中

$$
V=I+\frac{1-\cos\theta}{\theta^2}\Omega+
       \frac{\theta-\sin\theta}{\theta^3}\Omega^2,\qquad
T'=\operatorname{Trans}(c)\exp(\widehat{\xi})\operatorname{Trans}(-c)T .
$$

小角度时两个系数分别用 $1/2-\theta^2/24$ 和 $1/6-\theta^2/120$ 避免相消。每一步在固定对应和权重上检查真实增量后的二次成本，必要时步长逐次减半到 $1/128$。下一次迭代重新搜索对应。平移与旋转增量同时小于配置容差才判收敛。粗层耗尽迭代预算时允许后续层继续尝试，最细层必须收敛才能发布矩阵。[指数映射](../src/core/rigid_transform.cpp#L14) · [回溯](../src/pose/robust_icp.cpp#L89) · [多尺度循环与返回状态](../src/pose/robust_icp.cpp#L114)

### 鲁棒核与尺度

取 $u=|r|/k$，权重来自 $w=\rho'(r)/r$，在 $r=0$ 按连续极限取 1。

| 核 | 损失 $\rho(r)$ | 权重 $w$ |
| --- | --- | --- |
| Huber | $u\leq1$ 时为 $r^2/2$，其余取 $k(|r|-k/2)$ | $u\leq1$ 时为 1，其余为 $1/u$ |
| Tukey | $u<1$ 时为 $k^2[1-(1-u^2)^3]/6$，其余为 $k^2/6$ | $u<1$ 时为 $(1-u^2)^2$，其余为 0 |

Huber 保留大残差的有限影响。Tukey 在截断点完全排除该对应，初值误差过大时也会失去真实支持。默认三级体素边长为 5、3、1.5 mm，最近邻半径为 16、9、4 mm，核尺度为 6、3、1.2 mm。每级最多接受 40、35、35 次更新。法向夹角门限为 60°，至少 12 个正权重对应，且占该层源体素至少 6%。平移与转角容差分别为 0.015 mm、0.0005 rad。缩小末层门限可抑制相邻面的误配，也会增加稀疏目标的拒绝率。[核函数](../src/pose/robust_icp.cpp#L23) · [配置](../config/pipeline_config.yaml) · [Open3D 的鲁棒核与 IRLS 推导](https://www.open3d.org/docs/release/tutorial/t_pipelines/t_robust_kernel.html)

在返回位姿的对应关系上计算 `fitness`、`rmse_mm` 与 `plane_rmse_mm`。若 $I$ 为空，两项 RMSE 写为 `null`。对于精配准，$I$ 已通过距离、法向与正权重三道门槛。误差统计对保留下来的点等权。

$$
\mathrm{fitness}=|I|/N_m,\quad
\mathrm{RMSE}_{3D}=10^3\sqrt{\sum_{i\in I}\|x_i-q_i\|^2/|I|},\quad
\mathrm{RMSE}_{\perp}=10^3\sqrt{\sum_{i\in I}r_i^2/|I|}.
$$

低点面残差也可能来自工件的另一个相似面。无共识、约束退化、支持不足、迭代耗尽或回溯失败时，输出含状态和可用的诊断量，`T_cam_obj` 为空。[结果统计](../src/pose/model.cpp#L22) · [穷举近邻独立核验](../tests/pose_test.cpp#L250)

## ADD、ADD-S 与召回率

对全部原始 CAD 顶点 $M$，估计位姿为 $\hat T$，真值为 $T$。依据 `objects_meta.yaml`，工件 22 使用 ADD，19、20、23 的离散对称性及 24 的连续对称性均使用 ADD-S。

$$
\mathrm{ADD}=\frac1{|M|}\sum_{p\in M}\|\hat T p-Tp\|,\qquad
\mathrm{ADD\text{-}S}=\frac1{|M|}\sum_{p\in M}\min_{q\in M}\|Tp-\hat Tq\|.
$$

ADD-S 与 BOP 工具包 ADI 选择同一查询方向，在估计位姿的顶点上建树，由真值顶点发起最近邻查询。两个指标均使用欧氏距离均值。直径 $d$ 和各坐标在比较前统一为米，以严格 $e<0.1d$ 计命中。召回率分母为本组全部真值实例，空点云、未出位姿、未匹配预测和超门限均计零。连续对称件的离散 CAD 采样密度会影响 ADD-S。另报以毫米计的原点平移误差和完整旋转的测地角，以保留绕对称轴的实际数值差异。角度计算先对通过刚性校验的旋转做近正交矩阵极分解修正，CAD 距离使用输入矩阵的原始坐标。[C++ 评估器](../src/pose/metrics.cpp#L6) · [工件目录](../config/objects_meta.yaml) · [BOP 官方参考实现](https://github.com/thodan/bop_toolkit/blob/master/bop_toolkit_lib/pose_error.py)

## 复现与实测范围

从项目根目录运行。全量脚本沿用前序阶段的 OpenCV、ORT 和 Python 环境，走两路 MSVC Release 编译与串行 CTest，核对 36 个 BOP 输入文件，并运行所有 Python 单测。只构建几何模块时，`scripts/build.ps1 -Pose -Jobs 2` 仅用工程已有的离线依赖。`--pose` 可与官方实例掩码或 `--backend cpu` 的预测掩码配合使用。粗／精耗时覆盖各自 C++ 调用，CAD 首次加载与 FPFH 准备单列，真值评估、落盘、分割和深度清洗均在配准计时区间外。[构建目标](../cmake/Phase5.cmake) · [验收脚本](../scripts/run_phase5.ps1)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_phase5.ps1 -Jobs 2 -BuildDir build\phase5-acceptance
.\build\phase5-acceptance\run_vision_pipeline.exe --pose --backend cpu --frame 2 --output datasets\generated\pose-preview
```

受控试验使用非对称 CAD 22。模型与观测分别独立采样，施加已知六维初值扰动。相机空间连续裁切 0%、35%、60%，在光轴方向添加 0、0.35、0.8 mm 标准差的高斯噪声，每八个保留点另加一个有 6–12 mm 偏移的干扰点。受控观测法向来自 CAD 面。三颗种子、九种工况、两种核共 54 次。每例要求收敛、平移误差小于 0.5 mm、原始转角误差小于 1° 且 ADD 小于 $0.1d$。真实回放从单视角深度估计法向。三帧真实基线的位姿初值全部由 FPFH + RANSAC 提供。[受控生成器](../apps/benchmark_scene.hpp#L26) · [完整逐次输出](../reports/phase5/controlled.jsonl) · [真实实例输出](../reports/phase5/real-replay.json)

Python 独立读取 CAD 和 BOP 真值，用 NumPy 变换每个顶点，用 SciPy 单独计算角度和最近邻距离。预测路径从仅含 RGB、深度及相机表的目录读取图像，用同类掩码 IoU 至少 0.5 做一对一匹配。另将一个已收敛实例的真值平移替换为 $(1,2,3)$ m，重新运行原生入口，核对两阶段估计矩阵及评价误差。实测数据、分遮挡率召回、误差与延迟统计均由脚本生成。[独立核验](../python_lab/pose/evaluate_phase5.py#L66) · [验收与分组统计](../reports/phase5/acceptance.json) · [阶段记录](../PROJECT_STATUS.md)
