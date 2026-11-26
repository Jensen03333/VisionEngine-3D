# 有向点对投票与鲁棒六维配准

`PpfEstimator` 接收工件局部系的有向 CAD 点云，以实例在光学相机系的有向点云查询模型索引。其输出满足 $x_C=R_{CO}p_O+t_{CO}$，$R\in SO(3)$，$t$ 的单位为米。生产回放选用 `--pose-engine ppf`。采集第一帧前完成目录中各工件的索引，在本进程的后续帧之间共享。未指定引擎的 `--pose` 沿用 FPFH + RANSAC。两个引擎均可与官方掩码、分割器的预测掩码以及同一个鲁棒 ICP 配合。[公开接口](../include/vision_engine/pose/registration.hpp) · [索引准备](../apps/pose_replay.cpp#L17) · [精配准入口](../apps/pose_replay.cpp#L47)

## CAD 索引与四维特征

对三角网格按面积分层采样 10,000 个点，面绕序给出外向法向。对场景使用光学系深度及相机朝向的 PCA 法向。两者在各自坐标系中独立体素化，平均单位法向后归一化。体素按位置排序，超过预算时等间距取序列各段的中点。默认模型和场景各最多 600 点。对有序点对 $(p_1,n_1),(p_2,n_2)$，令 $d=p_2-p_1,\ u=d/\|d\|$。有向点对特征为

$$
F=(\|d\|,\arccos(n_1^\top u),\arccos(n_2^\top u),\arccos(n_1^\top n_2)).
$$

平移在相减时消去，旋转将三个方向同时左乘 $R$。因为 $R^\top R=I$，距离与三个点积均保持不变。反交换点顺序会改变 $u$ 的方向，故两个有序点对分别建表。数值实现先将余弦夹到 $[-1,1]$。距离以 $\Delta d=4$ mm、角度以 $\Delta\theta=2\pi/30$ 取最近整格。三个角格各占 7 bit，与受检的距离格拼成唯一的整数键。距离格小于 2 或点对在参考法平面上的投影长度小于等于 $10^{-6}\|d\|$ 时跳过投票。后者无法稳定定义滚转角。[面积采样](../src/pose/model.cpp#L106) · [纯几何特征](../src/pose/ppf.cpp#L174) · [量化及键编码](../src/pose/ppf.cpp#L77) · [Drost 等，CVPR 2010](https://campar.in.tum.de/pub/drost2010CVPR/drost2010CVPR.pdf)

以单位参考法向 $n$ 为局部 $+X$。取与其最不平行的坐标轴 $a$，令 $y=(a-(n^\top a)n)/\|a-(n^\top a)n\|$，$z=n\times y$，$B=[n,y,z]$。对 $l=B^\top d$，定义 $\alpha=\operatorname{atan2}(l_z,l_y)$。模型哈希桶保存模型参考点下标与 $\alpha_m$，角值以浮点格单位保存，两角相减后才将滚转量化。一个 $\leq600$ 点的模型最多有 359,400 个有序非自点对。[规范标架](../src/pose/ppf.cpp#L24) · [模型哈希表](../src/pose/ppf.cpp#L183)

## 场景霍夫峰与三维位姿层次聚类

参考法向对齐以后，只剩沿局部 $X$ 轴的转动自由度，因此同一四维键为模型参考点 $i$ 和滚转角 $\phi=\alpha_s-\alpha_m$ 投一票。二维累加器的格为 $(i,\operatorname{round}(\phi/\Delta\theta)\bmod B_\theta)$。同一场景伙伴对同一个格最多贡献一票，限制重复平面点对在一个参考点处放大支持。在线默认稀疏取 48 个场景参考点，参考构建分给两个工作线程，优化构建分给四个 OpenMP 工作者。连续投票数组与去重数组由各线程私有，每个参考点的结果写入独立槽，随后按参考点顺序归并。每个峰至少有三个不同伙伴支持，每个参考点最多取四峰，同时抑制该模型参考点两侧各两个相邻滚转格。[线程局部投票与峰值](../src/pose/ppf.cpp#L208) · [并行归并](../src/pose/ppf.cpp#L280)

给定模型参考点 $m$ 与场景参考点 $s$，$B_s^\top R B_m$ 固定 $+X$ 且把模型方位转到场景方位，因此

$$
R=B_sR_x(\phi)B_m^\top,\qquad t=s-Rm .
$$

局部切向轴选择的变化同时改变 $\alpha$ 与 $B$，在上述重建中抵消。滚转的正负边界通过圆周取模相邻。每个峰是完整的刚体假设。对两个峰，以 $q_i,q_j$ 表示单位四元数，用双覆盖修正后的测地角构造距离

$$
D(i,j)=\max\left(\frac{\|t_i-t_j\|}{\tau_t},\frac{2\arccos|q_i^\top q_j|}{\tau_R}\right).
$$

从单峰簇出发，依次合并距离最小且 $D\leq1$ 的两簇。簇距使用完全链接 $D(A,B)=\max_{i\in A,j\in B}D(i,j)$，保证簇内任意两峰都满足 12 mm、25° 的两个门限。对每个簇，同一场景参考点只保留票数最高的峰，至少两个独立参考点才能产生候选。平移取票数加权平均，四元数按与最高峰同半球对齐后加权求和再归一化。离散对称件可保留多个相差半周的位姿。[位姿重建](../src/pose/ppf.cpp#L249) · [完全链接聚类](../src/pose/ppf.cpp#L106) · [簇中心与排序](../src/pose/ppf.cpp#L307)

两个方向分别用精确 KD 树检索最近邻，在 7 mm 距离和 60° 法向门限内验证。模型和场景方向均至少需要六个内点，覆盖率分别至少为 8% 与 25%。对每个方向 $X$，以该方向全部点为分母计算 $Q_X=|X|^{-1}\sum_{i\in I_X}(1-d_i^2/\tau^2)(1+\cos\theta_i)/2$。按 $\sqrt{Q_mQ_s}(1+N_{\rm ref,support}/N_{\rm ref,tested})$ 排序。这是相对排序分数。SDK 可读取全部通过验证的候选和支持数，回放只将首选传入精配准。增大角格或距离格会增加桶内歧义，减小步长则使噪声将真实点对分散到邻格。扩大聚类门限可能合并有几何意义的不同解。600 个模型点与 30 个角格时，投票及去重数组每线程约 141 KiB，四工作者合计约 563 KiB，模型哈希表和聚类距离矩阵另计。[双向验证](../src/pose/ppf.cpp#L143) · [配置和资源上限](../src/pose/ppf.cpp#L164) · [最高分候选](../src/pose/ppf.cpp#L348)

## 三种精配准及对称评价

三种 ICP 共享按米定义的 5、3、1.5 mm 体素金字塔、16、9、4 mm 对应距离门限以及 40、35、35 次迭代预算。每一级分别体素化完整 CAD 与实例点云。距离门限使无对应的模型表面不进入目标函数。最终模型内点占比和三维／点面 RMSE 均在返回位姿重算。[金字塔与最终支持](../src/pose/point_icp.cpp#L58) · [鲁棒 ICP](../src/pose/robust_icp.cpp#L114)

* **标准点到点。** 对当前源位置 $x_i$ 和最近目标 $y_i$，最小化 $\sum_i\|Ax_i+b-y_i\|^2$。对 $b$ 求导得 $b=\bar y-A\bar x$。中心化交叉协方差 $H=\sum_i(x_i-\bar x)(y_i-\bar y)^\top=U\Sigma V^\top$ 将问题化为最大化 $\mathrm{tr}(AH)$，从而 $A=V\,\mathrm{diag}(1,1,\det(VU^\top))U^\top$。对近似共线的点集用第二奇异值拒绝无法约束的转动。[手写对应与 Kabsch 更新](../src/pose/point_icp.cpp#L30)
* **PCL 官方点到点。** PCL 1.14.1 的 `pcl::IterativeClosestPoint<PointXYZ,PointXYZ>::align` 接收同一米制点集与同一初值。PCL 内部为浮点 ICP，距离和转角收敛参数按平移阈值平方与角度余弦传入。另保留官方默认 MSE 判据。每层检查返回矩阵的正交性，移除浮点累积产生的微小旋转漂移。报告主列 `pcl` 采用库的 `hasConverged()` 并检查项目最低几何支持。`pcl_strict` 对同一次调用另行统计，最细层按迭代上限终止时拒绝发布该位姿。两列共用一次计时。[适配器](../apps/pcl_icp.cpp#L20) · [同次调用的两种记录](../apps/run_phase6_comparison.cpp#L105) · [PCL 官方收敛条件](https://pointclouds.org/documentation/classpcl_1_1registration_1_1_default_convergence_criteria.html)
* **手写鲁棒点到平面。** 令 $r_i=n_i^\top(x_i-y_i)$，在当前模型中心 $c$ 左乘小增量 $\xi=(\omega,v)$。展开 $r'_i\simeq r_i+J_i\xi$，其中 $J_i=[((x_i-c)\times n_i)^\top,\ n_i^\top]$。用 Huber 或 Tukey 的 $w_i=\rho'(r_i)/r_i$ 累加 $H=\sum w_iJ_i^\top J_i,\ g=\sum w_iJ_i^\top r_i$，以 LDLT 求 $H\Delta=-g$。通过主元检查与回溯后按 $T'=\mathrm{Trans}(c)\exp(\widehat\Delta)\mathrm{Trans}(-c)T$ 更新。对比使用 Huber。核阈值依次为 6、3、1.2 mm。[残差与法方程](../src/pose/robust_icp.cpp#L33) · [指数映射、权重及完整推导](pose_estimation_math.md#点到平面残差与六维更新)

非对称件的对应顶点有身份，取 $\mathrm{ADD}=|M|^{-1}\sum_p\|Tp-\hat Tp\|$。对称件上等价转动会改变顶点身份，取 $\mathrm{ADD\text{-}S}=|M|^{-1}\sum_p\min_q\|Tp-\hat Tq\|$，查询从真值顶点指向估计顶点。严格小于目录直径的 10% 才命中。所有真值实例都进入召回分母，误差中位数仅取有返回位姿的实例。完整旋转误差使用 $SO(3)$ 测地角，故对称件可能同时有低 ADD-S 与接近 180° 的原始角误差。[C++ 评估](../src/pose/metrics.cpp#L6) · [SciPy 独立重算](../python_lab/pose/evaluate_phase5.py#L66)

## 余弦量化与分块规约

角格原定义为 $k=\lfloor\arccos(c)/\Delta+1/2\rfloor$。在 $[0,\pi]$ 内余弦单调下降，预存半格门限 $t_j=\cos((j+1/2)\Delta)$ 后，离开边界时，求 $k$ 等价于数出比 $c$ 大的门限个数。实现对降序门限二分查找，落在任一门限 $10^{-13}$ 内时回到原始反余弦与舍入，保留端点、半格和环角行为。每个工作者保留自己的计数、去重和暂存缓冲，切换参考点时复用存储。[量化与投票](../src/pose/ppf.cpp#L58) · [PPF 单测](../tests/pose_test.cpp)

对第 $b$ 块已通过距离与法向门限的对应点，以 $j_i$ 为列雅可比、$w_i$ 为当前 IRLS 权重。累加 $H_b=\sum_{i\in b}w_i j_i j_i^\top$ 和 $g_b=\sum_{i\in b}w_i j_i r_i$，再按块号累加出 $H,g$，解 $H\delta=-g$。只写各自的 21 个下三角元素与 6 维右端项，避免逐点加锁。浮点加法在改变分块时不能保证结合律，因此核对每一帧的完整候选矩阵、剔除结果与最终报文。支持点计数使用整数。[每块正规方程](../src/pose/robust_icp.cpp#L58) · [合并与秩检查](../src/pose/robust_icp.cpp#L75) · [优化实测](benchmark_optimization.md)

## 配对实测与复现

```powershell
.\scripts\run_phase6.ps1 -Jobs 2 -BuildDir build/phase6-signoff
.\build\phase6-signoff\run_vision_pipeline.exe --pose-engine ppf --backend cpu --frame 253 --output build/ppf-preview
```

真实试验使用 T-LESS PrimeSense 场景 14 的帧 2、253、493。一个实例只清洗一次，两个粗引擎各产生一个初值，各自的三种精配准共享该初值。脚本以原始顶点和 BOP 位姿独立核验每个可评分矩阵，按目录对称类别以及可见率分层。每帧配准时间为帧内各实例所选粗精路径的实测耗时之和，包含失败的尝试。建索引、掩码、点云预处理、指标计算和绘图分别位于这段时间之外。另一路从仅含 RGB、深度和相机参数的目录运行预测，按同类掩码 IoU 至少 0.5 一对一匹配。[原生比较入口](../apps/run_phase6_comparison.cpp#L56) · [全部逐例位姿与计时](../reports/phase6/comparison.jsonl) · [分组报告](../reports/phase6/acceptance.json)

受控试验使用非对称工件 22 的独立面积采样，沿相机 $x$ 单侧裁去 0%、35%、60%，沿 $z$ 加标准差为 0、0.35、0.8 mm 的高斯噪声，每八个可见样本加入一个偏移 6–12 mm 的干扰点。每种组合使用三个种子。此处法向来自 CAD 面，裁切率表示采样点的删除比例。对这 27 个观测同时运行全局初值比较和共同已知扰动初值的三种 ICP，后者能单独测量精配准的恢复能力。图中真实相机内参将各条链的最终网格投影回原图，黄色叉标出未返回位姿的可见实例。数据署名沿用 T-LESS 作者及 CC BY 4.0。[受控生成](../apps/benchmark_scene.hpp#L26) · [逐组汇总与实测界限](../PROJECT_STATUS.md) · [真实回放渲染](../assets/phase6/tless_registration.png) · [数据来源与许可](../datasets/README.md)

