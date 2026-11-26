# 读懂三张 RGB-D 诊断图

工作台共用引导会话的预测、配准与碰撞结果。Open3D 0.19 的 C++ Visualizer 绘制真实点云与三角网格，OpenCV 组织两块对照视口、坐标轴、色标、线框和文本。离线导出同样创建本地 OpenGL 上下文。交付示例来自 T-LESS 场景 14 的帧 000002。[工作台实现](../src/viz/diagnostics.cpp) · [Open3D Visualizer API](https://www.open3d.org/docs/release/cpp_api/classopen3d_1_1visualization_1_1_visualizer.html)

## 分割如何对齐原图

左视口是输入的 RGB。右视口使用 C++ 下载并解码的原图尺寸掩码，依实例颜色与原像素混合，再叠加类别、框及置信度。两侧采用同样的图像比例。预处理、前向和解码时间取同一帧的引擎计时。框边或薄件轮廓异常时，可以沿 letterbox 尺寸、裁切与逆缩放逐步回查。[分割面板](../src/viz/diagnostics.cpp#L56) · [解码推导](phase4_inference.md) · [高清原图](../assets/phase8/segmentation.png)

## 热力图度量的距离

设工件的 CAD 表面采样集为 $M$，已收敛位姿为 $T_{CO}$，实例的可见观测点为 $q_C$。每个观测点的颜色取决于观测点到最近 CAD 采样的距离。

$$d_{\rm mm}(q)=1000\min_{p\in M}\|T_{CO}^{-1}q_C-p\|_2.$$

刚体变换保持距离，将观测点变回模型系后可以在模型点上建一次 KD 树。底层查询返回平方距离，取平方根再乘 1000 得到毫米。0–1 mm 在深蓝和翠绿间线性插值，1–3 mm 在翠绿和红色间线性插值，3 mm 以上用红色。统计均值与最近秩 P95 保留原距离。地图随实例点密度和 CAD 采样密度变化。ICP 优化的是经对应和法向筛选后的有符号点到切平面残差。直接比较两种数值时应先看取样集合与度量方向。[残差与色标](../src/viz/diagnostics.cpp#L336) · [5 mm 非恒等变换回归](../tests/viz_test.cpp)

左图的金色是观测表面，青色是已变换的 CAD。右图只给观测点着色，因此遮挡背面不会产生虚构误差。默认显示最佳抓取的实例，无正状态时选第一件已收敛工件。帧 2 的工件 23 有 1,999 个观测点，均值 2.78 mm、P95 16.01 mm，图中的红区可以对应检查与相邻零件混接的可能性。仅凭热力图无法区分深度异常、掩码外溢和位姿拟合偏差。[双视口绘制](../src/viz/diagnostics.cpp#L220) · [高清热力图](../assets/phase8/residuals.png)

## 红绿夹爪如何选取

程序捕获同一相机视角的场景点云与叠加 CAD 网格的两次绘制，以 0.55／0.45 合成，并投影工件坐标轴。线框从 `tool_boxes` 的三组终点几何推算八个角点，经 `T_cam_base T_base_tcp` 变换后，与视口使用同一针孔投影。绿色取排名最高的可用候选。红色优先展示同一实例的碰撞候选。HUD 的命中数覆盖整段直线接近路径，因而终点看似留有空隙的候选仍可能被剔除。显示用的点云可抽样，碰撞引擎查询完整有效深度。[投影与三盒](../src/viz/diagnostics.cpp#L191) · [候选选择与图层](../src/viz/diagnostics.cpp#L274) · [扫掠体推导](grasp_collision.md)

本帧实际使用 386,684 个障碍点，接受的开口为 48.459 mm，观测净距 4.73 mm。红色示例有 261 个障碍点落入带保护余量的扫掠体。没有正候选、剔除候选或收敛实例时，对应视口会说明缺失原因。相机看不到的空间仍然是未知区域。[夹爪场景](../assets/phase8/guidance.png) · [逐候选矩阵、碰撞计数与原始报文](../reports/phase8/render/guidance.jsonl)

## 交互与复现

按仓库根目录的一键命令完成原生构建后，在 PowerShell 运行下列命令。发布程序默认从项目根目录读取配置与数据。

```powershell
. .\scripts\opencv_toolchain.ps1
$opencv = Enter-VisionOpenCV
.\build\delivery\release\run_vision_pipeline.exe --frame 2 --backend cpu --workbench --diagnostics build\view --output build\view
```

`0` 总览，`1/2/3` 单独查看分割、残差或夹爪，`A/D` 为水平绕转，`W/S` 为俯仰，`+/-` 缩放，`Esc` 关闭。仅指定 `--diagnostics 目录` 会导出三张 1920 × 1080 PNG 并退出。连续帧会按帧号分目录保存。验收脚本检查分辨率、各视口内容方差、两条指定颜色的线框及 SHA-256。实际交互窗口支持定时关闭的冒烟运行。[交互实现](../src/viz/diagnostics.cpp#L363) · [图像核验](../python_lab/pose/optimization_report.py) · [发布时的图像摘要](../reports/phase8/acceptance.json)
