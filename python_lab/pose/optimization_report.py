"""Validate paired native observations and build a Markdown report directly from the raw samples."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def summary(values):
    return {"mean": float(np.mean(values)), "p95": float(np.percentile(values,95)),
            "p99": float(np.percentile(values,99)), "fps": float(1000/np.mean(values))}


def compare(real, controlled):
    a,b=real
    assert len(a)==len(b) and len(a)>=3 and Counter(r["frame"] for r in a)==Counter(r["frame"] for r in b)
    assert set(r["frame"] for r in a)=={2,253,493}
    max_delta=0.
    for u,v in zip(a,b):
        assert (u["frame"],u["obstacle_points"],u["packet"])==(v["frame"],v["obstacle_points"],v["packet"])
        assert u["ascii"]==v["ascii"]
        assert len(u["candidates"])==len(v["candidates"]) and len(u["instances"])==len(v["instances"])
        for c,d in zip(u["candidates"],v["candidates"]):
            for key in ("object_id","instance","seed","hits"):
                assert c[key]==d[key]
            max_delta=max(max_delta,float(np.max(np.abs(np.subtract(c["T_base_tcp"],d["T_base_tcp"])))))
            assert abs(c["clearance_m"]-d["clearance_m"])<1e-9
            for key in ("opening_m","score","factors"):
                np.testing.assert_allclose(c[key],d[key],rtol=0,atol=1e-9)
        for i,j in zip(u["instances"],v["instances"]):
            for stage in ("coarse","fine"):
                x,y=i[stage],j[stage]
                if x is None or y is None:
                    assert x is None and y is None
                    continue
                assert x["status"]==y["status"] and x["inliers"]==y["inliers"]
                assert (x["T_cam_obj"] is None)==(y["T_cam_obj"] is None)
                if x["T_cam_obj"] is not None:
                    np.testing.assert_allclose(x["T_cam_obj"],y["T_cam_obj"],rtol=0,atol=1e-8)
    assert max_delta<1e-8
    names={"unoccluded","heavy_occlusion","strong_noise","missing_depth","bin_corner"}
    assert len(controlled[0])==len(controlled[1])==15
    assert {(r["condition"],r["seed"]) for r in controlled[0]}=={(n,s) for n in names for s in (37,811,2027)}
    for u,v in zip(*controlled):
        for key in ("condition","seed","points","obstacles","pca_normals","blocked","candidates"):
            assert u[key]==v[key]
        assert u["estimate"]["status"]==v["estimate"]["status"]
        if u["estimate"]["T_cam_obj"] is not None:
            np.testing.assert_allclose(u["estimate"]["T_cam_obj"],v["estimate"]["T_cam_obj"],atol=1e-8,rtol=0)
    return max_delta


def verify_images(assets):
    hashes={}
    for name in ("segmentation","residuals","guidance"):
        path=assets/(name+".png")
        with Image.open(path) as im:
            assert im.size==(1920,1080)
            img=np.asarray(im.convert("RGB"))
        for left in (52,974):
            panel=img[241:907,left:left+894]
            assert np.max(panel.std(axis=(0,1)))>14, f"Empty {name} viewport"
        if name=="guidance":
            for left,color in [(52,[67,239,98]),(974,[255,65,71])]:
                assert np.count_nonzero(np.all(img[241:907,left:left+894]==color,axis=-1))>200
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def generate(reports,assets,out):
    both=[rows(reports/(name+".jsonl")) for name in ("before","after")]
    real=[[r for r in group if "frame" in r] for group in both]
    controlled=[[r for r in group if r.get("kind")=="controlled"] for group in both]
    spatial=[[r for r in group if r.get("kind")=="spatial"] for group in both]
    delta=compare(real,controlled)
    hashes=verify_images(assets)
    backends=read(reports/"inference/summary.json")
    stress=read(reports/"stress/conditions.json")
    timings=[{k:summary([r["ms"][k] for r in rs]) for k in rs[0]["ms"]} for rs in real]
    ratio=timings[0]["total"]["mean"]/timings[1]["total"]["mean"]
    out.parent.mkdir(exist_ok=True,parents=True)
    link=lambda path:os.path.relpath(path,out.parent).replace("\\","/")
    root=Path(__file__).resolve().parents[2]
    audit=root/"reports/phase4/self-audit"
    strict=link(audit/"acceptance.json")
    host=backends["host"]
    device=backends["backends"]["cuda-fp32"]["memory"]
    report=[
        "# 配准与抓取全链路性能实测", "",
        f"同三帧 T-LESS 实拍 RGB-D，完成热身后各循环 {len(real[0])//3} 次。图像进入内存到两种抓取报文完成的平均墙钟耗时从 "
        f"**{timings[0]['total']['mean']:.2f} ms** 变为 **{timings[1]['total']['mean']:.2f} ms**，实测 **{ratio:.2f}×**。"
        f"全部 {len(real[0])} 对实拍输出的十字段报文和逐候选碰撞计数相同，候选矩阵的最大逐元素绝对差为 {delta:.3g}。"
        f" [优化前逐帧与逐候选数据]({link(reports/'before.jsonl')}) · [优化后]({link(reports/'after.jsonl')})", "",
        "## 测量口径", "",
        f"{host['system']} {host['arch']} {host['build_type']}、{host['compiler']} {host['compiler_version']}、{host['generator']}，"
        f"{host['cpu']}、可用寻址主存 {host['visible_ram_gib']:.1f} GiB、{device['gpu']}（驱动 {device['driver']}）。"
        "真实链使用 CUDA FP32、512 × 512、batch 1，PPF 的五个 CAD 索引在首帧前准备。每个进程先完整运行三帧预热。"
        "每帧从同步分割开始计 steady_clock 墙钟，包含双边深度滤波、全视场原始点反投影、实例滤波/PCA 法向、"
        "PPF、鲁棒 ICP、扫掠查询与报文格式化。PNG 读取、CAD/ORT 初始化、诊断绘图、文件和网络写入单列在计时边界之外。"
        "采样是同三帧的重复测量，分位数用线性插值，FPS 为 1000 / 平均毫秒。无位姿的帧同样计入。", "",
        "原基线已启用双线程 std::async PPF 和 KD 树。优化版在独立连续分块上并行执行双边滤波、PCA 和 ICP 对应查询，"
        "每块预留点对和近邻缓冲，独立累加 6×6、6×1 后按块号归约。PPF 改用四个 OpenMP 工作者、每线程复用投票表、"
        "余弦阈值量化和一近邻专用检索。两版使用相同 CAD、体素、步长、内点和停止门限。"
        "交付开关 VE_PARALLEL_KERNELS=OFF 可重跑标量几何、双工作者 PPF 参考路径。", "",
        "## 实拍阶段分解", "",
        "| 阶段 | 优化前均值 ms | 优化后均值 ms | 前/后 | 优化后 P95 ms |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for k,label in zip(("preprocess","forward","decode","depth","cloud","ppf","icp","grasp","total"),
                       ("图像预处理","ORT 前向","掩码解码","深度清洗","反投影、滤波与法向","PPF 粗配准","鲁棒 ICP","碰撞、打分与报文","端到端墙钟")):
        a,b=(s[k] for s in timings)
        report.append(f"| {label} | {a['mean']:.2f} | {b['mean']:.2f} | {a['mean']/b['mean']:.2f}× | {b['p95']:.2f} |")
    report+=["","各阶段独立计时，端到端覆盖对象构造和阶段切换。分解列求和与墙钟可有差额。","",
             "| 实拍热循环 | 均值 ms | P95 ms | P99 ms | FPS |","| --- | ---: | ---: | ---: | ---: |"]
    for tag,s in zip(("优化前","优化后"),timings):
        t=s["total"]
        report.append(f"| {tag} | {t['mean']:.2f} | {t['p95']:.2f} | {t['p99']:.2f} | {t['fps']:.2f} |")
    forward=[np.array([r["ms"]["forward"] for r in rs]) for rs in real]
    report+=["",f"两次运行使用同一份 ORT 图。前向耗时中位数 {np.median(forward[0]):.2f} → {np.median(forward[1]):.2f} ms，"
             f"单帧最大值 {max(forward[0]):.2f} → {max(forward[1]):.2f} ms。端到端比值包含这部分运行波动。"
             "C++ 热点的收益可分别读取法向、PPF 和 ICP 栏。"]
    report+=["","### 原始逐帧墙钟", "", "| 轮 | BOP 帧 | 优化前 ms | 优化后 ms | 精配准返回 | 通过 / 剔除 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i,(a,b) in enumerate(zip(*real)):
        hits=sum(c["hits"]!=0 for c in b["candidates"])
        fine=sum(bool(x["fine"] and x["fine"]["T_cam_obj"]) for x in b["instances"])
        report.append(f"| {i//3+1} | {a['frame']} | {a['ms']['total']:.4f} | {b['ms']['total']:.4f} | {fine} | {len(b['candidates'])-hits} / {hits} |")
    report+=["","## 三种精度与前景复核","","独立原生进程，每种后端先预热 6 帧，再跑相同 113 张留出图，"
             "计时覆盖预处理、同步前向及 CPU 可用掩码。显存为目标进程从创建到退出的 WDDM/PDH 本地显存采样峰值，"
             "单位为十进制 MB。表内逐实例一致数沿用同一冻结模型的 Phase 4 三端对齐实验。"
             f" [本轮设备和采样摘要]({link(reports/'inference/summary.json')}) · [逐实例一致率]({strict})",
             "","| 后端 | 均值 / P95 / P99 ms | FPS | 进程峰值 MB | IoU > 0.995 | 原始记录 |","| --- | ---: | ---: | ---: | ---: | --- |"]
    for name,v in backends["backends"].items():
        records=link(reports/f"inference/{name}-frames.jsonl")
        mem=link(reports/f"inference/{name}-memory.csv")
        alignment=(read(audit/"checked-test.json") if name=="cuda-fp16-checked"
                   else read(audit/f"{name}-alignment.json")["pairs"]["torch_cpp"])
        report.append(f"| {name} | {v['mean_ms']:.2f} / {v['p95_ms']:.2f} / {v['p99_ms']:.2f} | {v['fps']:.2f} | "
                      f"{v['memory']['pid_local_peak_bytes']/1e6:.2f} | {alignment['instances_iou_over_995']}/{alignment['instance_slots']} | "
                      f"[113 帧]({records}) · [显存 CSV]({mem}) |")
    report+=["","## 五类工况，三颗种子","","工件 22 的独立 CAD 表面采样，共 15 个已知真值观测。无遮挡表示无人工裁切，"
             "各组保留邻近干扰点。重遮挡连续裁掉 65%，强噪声沿光轴加入 σ=2 mm 高斯扰动，深度缺失组删除贯穿指定投影区域的点，"
             "箱角组增加相距目标外沿 1 mm 的两面有限点墙。几何压力测试沿用 CAD 法向以隔离变量，PCA 法向另行独立计时，"
             "实拍生产链实际使用重估法向。一次封闭表面采样可能覆盖相机不可见背面，本组 15 个工况都记录了夹爪被剔除的结果。","",
             "| 工况 | 种子 | 目标输入 / 障碍点 | 法向 前→后 ms | PPF 前→后 ms | ICP 前→后 ms | 平移 mm / 转角 ° / ADD mm | 排除 / 总数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a,b in zip(*controlled):
        e=b["estimate"]["error"]
        error=f"{e['translation_mm']:.4f} / {e['rotation_deg']:.4f} / {e['distance_mm']:.4f}" if e else b["estimate"]["status"]
        stages=[f"{a[key]:.3f} → {b[key]:.3f}" for key in ("normals_ms","ppf_ms","icp_ms")]
        report.append(f"| {a['condition']} | {a['seed']} | {a['points']} / {a['obstacles']} | "+" | ".join(stages)+
                      f" | {error} | {b['blocked']} / {b['candidates']} |")
    report+=["","### 实拍 RGB-D 扰动回放","","另对实拍帧 2 的工件 23（标注下标 5）施加可复现的输入扰动。原始图有自然遮挡。"
             "遮挡块覆盖目标掩码横向 65% 分位，噪声 σ=3 mm，缺失为目标中部连续深度孔，死角由基座系两面墙作深度缓冲合成。"
             "程序读取 RGB、深度和相机表，修改目标只用于制造缺陷。计数覆盖整帧所有检测。此处每工况单帧，首帧含首次 CUDA 前向开销。"
             f" [缺陷参数与读数]({link(reports/'stress/conditions.json')}) · [原生输出]({link(reports/'stress/guidance.jsonl')})","",
             "| 工况 | 改变的深度像素 | 检出 | 候选 / 碰撞 | 状态 / 工件 | 墙钟 ms |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    for s in stress:
        report.append(f"| {s['condition']} | {s['changed_depth_pixels']} | {s['instances']} | {s['candidates']} / {s['blocked']} | "
                      f"{s['status']} / {s['object_id']} | {s['ms']['total']:.3f} |")
    report+=["","## 空间索引","","每颗种子 10,000 个 CAD 表面点、384 个相同探针，核对每个查询的最近邻平方距离。"
             "下列优化版同时列出建树成本，单次场景内重复使用索引。","","| 种子 | 穷举 ms | 建树 ms | 查询 ms | 穷举 /（建树 + 查询） |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for s in spatial[1]:
        report.append(f"| {s['seed']} | {s['brute_ms']:.4f} | {s['build_ms']:.4f} | {s['query_ms']:.4f} | "
                      f"{s['brute_ms']/(s['build_ms']+s['query_ms']):.2f}× |")
    pose_path=reports/"pose/acceptance.json"
    if not pose_path.exists():
        pose_path=root/"reports/phase6/acceptance.json"
    pose=read(pose_path)
    guidance_path=reports/"grasp/acceptance.json"
    if not guidance_path.exists():
        guidance_path=root/"reports/phase7/acceptance.json"
    frames=read(guidance_path)["frames"]
    report+=["","## 准确率与适用范围","",
             "T-LESS 场景 14 实拍三帧。按目录对称性选择 ADD 或 ADD-S，以 0.1 倍模型直径为阈值。"
             "全体目标作召回分母，含漏检与未收敛实例。误差中位数在返回位姿的实例上统计。"
             f" [逐例精度与分组]({link(pose_path)})","",
             "| 官方可见掩码 | 返回位姿 | 通过 / 实例 | 平移中位 mm | ADD 或 ADD-S 中位 mm |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for engine,label in (("fpfh+pcl","FPFH + RANSAC → 官方 PCL ICP"),("ppf+point","PPF → 点到点 ICP"),
                         ("ppf+pcl","PPF → 官方 PCL ICP"),("ppf+robust","PPF → 鲁棒点到平面 ICP")):
        result=pose["official_masks"][engine]
        report.append(f"| {label} | {result['poses']} | {result['passed']}/{result['total']} | "
                      f"{result['translation_mm']['median']:.3f} | {result['distance_mm']['median']:.3f} |")
    pred=pose["predicted_masks"]
    report+=["",f"使用预测掩码，PPF → 鲁棒 ICP 达标 {pred['passed']}/{pred['ground_truth']}。"
             f"三帧实际引导有 {sum(f['status']==1 for f in frames)} 帧发出正状态。"
             "重复回放只用于延迟统计。实体工位成功抓取率为 UNTESTED。"
             f" [协议回环]({link(guidance_path)})",""]
    out.write_text("\n".join(report),encoding="utf-8")
    metrics={"paired_frames":len(real[0]),"controlled_cases":len(controlled[0]),"candidate_matrix_max_delta":delta,
             "wall_mean_speedup":ratio,"before":timings[0],"after":timings[1],"png_sha256":hashes}
    (reports/"acceptance.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:metrics[k] for k in ("paired_frames","controlled_cases","wall_mean_speedup","candidate_matrix_max_delta")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    generate(a.reports.resolve(),a.assets.resolve(),a.out.resolve())
