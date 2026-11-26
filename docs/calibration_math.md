# 相机内参与手眼标定

本模块从平面棋盘图像估计内参与五项畸变，从同步的机器人位姿和棋盘观测估计相机外参。SDK 的长度单位是米，图像坐标单位是像素。所有位姿都输出完整的右手 $SE(3)$ 齐次矩阵。DS1 示例使用作者记录的机器人法兰作为工具参考系。[C++ SDK](../include/vision_engine/calib/calibration.hpp) · [命令行入口](../apps/run_handeye_calib.cpp) · [实测配置](../config/camera_handeye.yaml)

## 1. 从平面单应矩阵恢复内参

以棋盘的一枚内角点为原点，列、行方向为平面 $X,Y$，格长为 $d$，角点为 $P_{ij}=(id,jd,0,1)^\mathsf T$。在无畸变针孔模型中，齐次像点满足

$$
s\,\tilde u=K[r_1\ r_2\ t]\begin{bmatrix}X\\Y\\1\end{bmatrix}
=H\begin{bmatrix}X\\Y\\1\end{bmatrix}.
$$

实现用 `findChessboardCornersSB` 取得亚像素角点。每帧分别将棋盘坐标和图像坐标移至质心并缩放，使平均半径为 $\sqrt2$，以 $u\times HP=0$ 的两个独立标量方程建立 DLT 线性系统。取最小奇异值对应的右奇异向量，反归一化得到 $H$。跨帧求内参前还对整个像面施加统一的中心平移和尺度变换，求出内参后再恢复像素单位。DLT 的第八个奇异值低于首个的 $10^{-8}$ 时拒绝该帧。[相机求解源码](../src/calib/camera.cpp) · [Zhang 原文](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) · [OpenCV 标定接口](https://github.com/opencv/opencv/blob/4.10.0/modules/calib3d/include/opencv2/calib3d.hpp)

令 $B=K^{-\mathsf T}K^{-1}$。由 $r_1^\mathsf T r_2=0$ 和两者等长，每个单应矩阵的前两列提供两个约束。

$$
h_1^\mathsf T B h_2=0,\qquad h_1^\mathsf T B h_1-h_2^\mathsf T B h_2=0 .
$$

此模块采用零斜切的像素坐标，$B_{12}=0$。堆叠各帧约束对 $(B_{11},B_{22},B_{13},B_{23},B_{33})$ 作 SVD，尺度任意。在统一归一化的像面中有

$$
c_x=-B_{13}/B_{11},\quad c_y=-B_{23}/B_{22},\quad
\lambda=B_{33}+B_{13}c_x+B_{23}c_y,\quad
f_x=\sqrt{\lambda/B_{11}},\quad f_y=\sqrt{\lambda/B_{22}}.
$$

至少需要三帧，且平面法向应有足够的变化。若约束矩阵的第四个奇异值小于首个的 $10^{-5}$，多张近乎相同朝向的照片仍不能确定内参，程序返回退化错误。以线性内参为初值，OpenCV 联合优化 $f_x,f_y,c_x,c_y$、五个畸变系数与每帧六自由度外参。非线性迭代使用 QR，最多 70 次，收敛容差 $10^{-11}$。

### 畸变、去畸变与误差

在光学系 $p=(X,Y,Z)$ 取 $x=X/Z,\ y=Y/Z,\ r^2=x^2+y^2$。令 $L=1+k_1r^2+k_2r^4+k_3r^6$，Brown 模型给出

$$
x_d=xL+2p_1xy+p_2(r^2+2x^2),\qquad
y_d=yL+p_1(r^2+2y^2)+2p_2xy .
$$

预测像点 $\hat u=(f_xx_d+c_x,\ f_yy_d+c_y)$。磁盘中的系数按 `[k1,k2,p1,p2,k3]` 排列。去畸变使用逆向采样，从输出图中每个理想像素出发，经 $K^{-1}$ 取光线，用上述模型寻找原始图上的采样位置。`initUndistortRectifyMap` 一次生成两张浮点表，`remap` 逐帧双线性插值。输出沿用原图尺寸和 $K$，越界处填零。独立 NumPy 实现逐角点比较正投影，并抽查 25 个映射表坐标。[实现与映射表](../src/calib/camera.cpp) · [独立核验](../python_lab/calibration/evaluate_phase2.py)

对每个点计算 $e_j=\|\hat u_j-u_j\|_2$。报告的平均误差为 $\sum_j e_j/N$，二维 RMS 为 $\sqrt{\sum_j e_j^2/N}$。留出图求姿时固定训练所得 $K,D$。更严格的交叉核验把每张留出图按棋盘行列奇偶分成各 24 个角点，只用其中一组通过 SciPy 优化姿态，用另一组的 432 个点计分。该分组不会让同一个观测既参与求姿又用来对自身评分。[逐帧角点与外参](../reports/phase2/camera.json) · [误差复算](../reports/phase2/validation.json)

## 2. 运动链与光学轴

记 $T_{a,b}$ 为将列向量从 $b$ 系变换到 $a$ 系的矩阵，磁盘采用行优先 16 个数。每次停位的同步观测为 $G_i=T_{\mathrm{base,tcp},i}$ 与 $C_i=T_{\mathrm{cam,target},i}$。两种装法均满足 $H_iXC_i=Y$。

| 安装方式 | $H_i$ | 待估计 $X$ | 同一次采集中恒定的 $Y$ | 输出目标位姿 |
| --- | --- | --- | --- | --- |
| 眼在手上，棋盘固定在环境中 | $G_i$ | $T_{\rm tcp,cam}$ | $T_{\rm base,target}$ | $T_{\rm base,obj}=G_i X T_{\rm cam,obj}$ |
| 眼在手外，棋盘随工具运动 | $G_i^{-1}$ | $T_{\rm base,cam}$ | $T_{\rm tcp,target}$ | $T_{\rm base,obj}=X T_{\rm cam,obj}$ |

消去停位 $i,j$ 间的常量 $Y$，有 $A_{ji}X=XB_{ji}$，其中 $A_{ji}=H_j^{-1}H_i,\ B_{ji}=C_j C_i^{-1}$。眼在手上的目标变换需要同一时刻的机器人位姿。眼在手外的固定相机在输出目标位姿时直接使用已标定的 $T_{\rm base,cam}$。

光学系为 X 右、Y 下、Z 前，基座系为 X 前、Y 左、Z 上。若两坐标系的“前”和“上”在物理空间分别对齐，那么光学 X、Y、Z 三个基向量在基座中的坐标依次为 $(0,-1,0)$、$(0,0,-1)$、$(1,0,0)$。任意实际安装的方向已由测得的外参给出。测试将三个光学基向量和偏置点分别代入变换，还检查了非交换旋转的乘法次序。输入必须有限，底行为 $(0,0,0,1)$，且 $\|R^\mathsf T R-I\|_F$ 与 $|\det R-1|$ 均在 $10^{-5}$ 内。容许文本记录中的小量舍入，再归一化四元数。镜像矩阵会报错。[闭环与变换](../src/calib/handeye.cpp) · [坐标与回归测试](../tests/calibration_test.cpp)

## 3. 两种手眼解法

**Tsai–Lenz 两步法。** 假定两个运动的单位四元数代表取标量非负，向量部分为 $a,b$。令 $u=q_{X,v}/q_{X,w}$，由四元数乘法的向量部分得到 $[a+b]_\times u=b-a$。所有相对运动联立求最小二乘，再归一化 $(1,u)$。平移通过下式联立求解。

$$
(R_A-I)t_X=R_X t_B-t_A .
$$

当外参旋转接近半圈时，$q_{X,w}$ 接近零。实现分别在原坐标系和绕三个坐标轴转半圈的参考系中求解，然后变回原系。在具有满秩的候选中选择**最小奇异值最大**的系统。噪声放大上界与 $1/\sigma_{\min}$ 成正比，只比较条件数可能选中各个奇异值都很小的系统。小摆角带噪观测和接近 $180°$ 的真实旋转参数均有回归测试。[实现](../src/calib/handeye.cpp) · [Tsai 与 Lenz 原文](https://doi.org/10.1109/70.34770)

**Daniilidis 对偶四元数。** 用 $\hat q=r+\varepsilon d$ 表示运动，其中 $d=\tfrac12(0,t)r$，$\varepsilon^2=0$，$r^\mathsf T r=1$，$r^\mathsf T d=0$。设 $V(a,b)=[a_v-b_v,\ (a_w-b_w)I+[a_v+b_v]_\times]$。由 $\hat A\hat X=\hat X\hat B$ 的实部与对偶部向量方程，每对运动贡献

$$
\begin{bmatrix}V(a,b)&0\\V(d_a,d_b)&V(a,b)\end{bmatrix}
\begin{bmatrix}r_X\\d_X\end{bmatrix}=0 .
$$

堆叠后取末两个右奇异向量的线性组合，用 $r_X^\mathsf T d_X=0$ 求角参数的两个候选根，选择实部范数较大的根并归一化。去除数值残留的平行分量后，$t_X=2\,\mathrm{vec}(d_Xr_X^*)$。若有效秩小于六或单位约束没有实根，程序返回诊断。两种求解器分别输出外参、运动对数量和激励指标，并以 GoogleTest 对照 OpenCV 的独立实现。[实现](../src/calib/handeye.cpp) · [Daniilidis 原文](https://doi.org/10.1177/02783649922066213)

**姿态数和可观测性。** 少于三次停位直接报错。至多 128 次停位使用全部相对运动。更长记录使用距离为 $1,2,4,\dots$ 的停位对以控制内存。角度过小（四元数向量范数低于 0.001）或太接近半圈（标量低于 0.015）的相对运动被剔除，后者源于符号分支对噪声敏感。对堆叠的 $R_A-I$ 计算 $\rho=\sigma_{\min}/\sigma_{\max}$，低于 $10^{-4}$ 时拒绝平移求解。纯平移和单转轴运动不能确定完整外参。即使 $\rho$ 刚好能过门槛，转轴过于集中仍会放大误差，实测分组保留了这种情况。[退化测试](../tests/calibration_test.cpp) · [噪声试验逐次结果](../reports/phase2/noise_trials.csv)

## 4. 利用实拍角点精化外参

当有原始角点时，还可用两种闭式解分别初始化 $X$，以训练帧的闭环均值初始化 $Y$。均值平移取算术平均，均值旋转取 $\sum_i q_iq_i^\mathsf T$ 的最大特征向量。固定内参与畸变，用训练集最小化

$$
\sum_{i,j}\left\|\pi(K,D,\ X^{-1}H_i^{-1}Y P_j)-u_{ij}\right\|^2 .
$$

$X,Y$ 都按右扰动 $T\exp(\delta\xi)$ 更新。写 $C_i=X^{-1}H_i^{-1}Y$、$p=C_iP_j$，扰动先旋转后三维平移，则
$\partial p/\partial\xi_X=([p]_\times,-I)$，
$\partial p/\partial\xi_Y=(-R_{C_i}[P_j]_\times,R_{C_i})$。
乘上透视除法及 Brown 模型的解析雅可比后得到每个点的 $2\times12$ 导数。LM 加对角阻尼，在初始雅可比满秩且角点位于相机前方时进行迭代，只接受降低平方和的步长。两个初值独立优化后均保留结果。留出帧的像素预测只读取该帧的机器人位姿，评估时再与实测角点比对。[精化器](../src/calib/refinement.cpp) · [机器人留出帧结果](../reports/phase2/handeye.json)

## 5. 误差如何复现与解释

- **实拍内参。** USDA DS1 的 88 次停位中，编号 $0,5,\ldots,85$ 的 18 帧预先留出。70 帧拟合平均 0.0932 px，18 帧各自求姿的平均为 0.0968 px，留出角点交叉评分为 0.1112 px。后两种评估都固定训练得到的内参。这是同一次真实采集的留出验证。[数据出处与棋盘定向](../datasets/README.md) · [相机标定图](../assets/phase2/camera_calibration.png)
- **实拍手眼。** 用 $X,Y$ 和记录的机器人位姿直接预测 18 幅图的角点，精化后的 RMS 为 1.5484 px。单独从照片求得 $C_i$，再检查 $H_iXC_i$ 相对训练所得 $Y$ 的平移和旋转，RMS 为 7.5437 mm 和 0.57131°。数据作者也公布了算法估计值，可作对照。DS1 缺少独立计量的相机法兰真值，实体手眼绝对精度为 `UNTESTED`。配置文件仅代表 DS1 的 Sony／Denso 安装。[留出结果和对照估计](../reports/phase2/validation.json) · [作者数据说明](https://doi.org/10.15482/USDA.ADC/1340592)
- **已知真值试验。** 两种安装各生成 8、16、32 停位的嵌套轨迹。转轴在半顶角 6° 或 70° 的圆锥内按立体角均匀抽样，转角幅值 20°–65°、符号随机，检查棋盘范围落入相机视野。对机器人和视觉位姿分别加入独立的逐轴高斯平移和旋转向量噪声。三档标准差为零、0.05 mm／0.01°、0.35 mm／0.08°。已知 $X$ 仅供 Python 计算恢复误差，C++ 接收两路带噪观测。平移误差为 $1000\|\hat t-t\|_2$，旋转误差为 $\hat R^\mathsf T R$ 的最短旋转角。种子 1701–1706、216 组输入、两解法共 432 个结果。约定的 70° 圆锥、16/32 停位、标称噪声条件下 48/48 小于 0.5 mm，最大 0.2324 mm／0.02314°。把弱姿态与压力档也纳入，最差平移误差达 23.88 mm。[生成器与独立真值核验](../python_lab/calibration/evaluate_phase2.py) · [分组汇总](../reports/phase2/noise_summary.json) · [噪声敏感度图](../assets/phase2/handeye_sensitivity.png)
