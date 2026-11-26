"""Plot the measured camera residuals and reproducible hand-eye trials from the native run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

INK, BLUE, TEAL, ORANGE, GRID = "#173149", "#32779B", "#188479", "#C15E37", "#D9E3E7"
families = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(
    (name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC") if name in families), None
)
if FONT:
    plt.rcParams["font.family"] = [FONT, "DejaVu Sans"]


def t(cn, en):
    return cn if FONT else en


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def polish(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)


def camera(reports, assets):
    c = read(reports / "camera.json")
    qa = read(reports / "validation.json")["camera"]
    view = next(v for v in c["views"] if v["id"] == c["preview_id"])
    candidates = [
        np.asarray(Image.open(reports / c[x]).convert("RGB"))
        for x in ("preview_observed", "preview_undistorted")
    ]
    measured = np.array(view["observed_px"])
    err = np.array(view["projected_px"]) - measured
    fig = plt.figure(figsize=(13.6, 8.4), facecolor="white")
    fig.text(
        0.055,
        0.941,
        t("棋盘格标定与真实图像残差", "Checkerboard calibration on real captures"),
        fontsize=24,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.897,
        t(
            "USDA DS1   /   Sony XCD   ·   Denso VS-6577GM-B   ·   640 × 480 像素",
            "USDA DS1   /   Sony XCD   ·   Denso VS-6577GM-B   ·   640 × 480 px",
        ),
        fontsize=11,
        color=INK,
    )
    top = [fig.add_axes([l, 0.438, 0.281, 0.335]) for l in (0.055, 0.362, 0.669)]
    titles = [
        t("实拍与亚像素角点", "Observed subpixel corners"),
        t("查表去畸变", "Rectified image"),
        t("棋盘局部重投影偏差", "Corner reprojection residuals"),
    ]
    subs = [
        t(f"留出帧 {view['id']}，48 个角点", f"Holdout view {view['id']}, 48 corners"),
        t("输出内参与原图相同", "Same output intrinsics"),
        t("箭头从实测指向重投影，位移放大 45 倍", "Observed to projected displacement, 45×"),
    ]
    for i, ax in enumerate(top):
        ax.imshow(candidates[1] if i == 1 else candidates[0])
        ax.set_axis_off()
        left = (0.055, 0.362, 0.669)[i]
        fig.text(left, 0.832, titles[i], fontsize=15, color=INK, weight="bold")
        fig.text(left, 0.795, subs[i], fontsize=9.5, color=INK)
    top[0].scatter(*measured.T, s=5, facecolor=TEAL, edgecolor="white", linewidth=0.35)
    zoom = top[2]
    zoom.scatter(*measured.T, s=9, c="#FBF9E6", edgecolor=INK, linewidth=0.55)
    zoom.quiver(
        measured[:, 0],
        measured[:, 1],
        err[:, 0] * 45,
        err[:, 1] * 45,
        angles="xy",
        scale_units="xy",
        scale=1,
        color="#DC582E",
        width=0.006,
        headwidth=3.3,
    )
    zoom.set_xlim(measured[:, 0].min() - 13, measured[:, 0].max() + 13)
    zoom.set_ylim(measured[:, 1].max() + 13, measured[:, 1].min() - 13)
    ax = fig.add_axes([0.092, 0.125, 0.843, 0.224])
    for role, color, marker, label in (
        ("fit", BLUE, "o", t("拟合帧", "Fit frames")),
        ("holdout", ORANGE, "D", t("留出帧", "Held-out frames")),
    ):
        group = [v for v in c["views"] if v["role"] == role]
        ax.scatter(
            [int(v["id"]) for v in group],
            [v["mean_px"] for v in group],
            c=color,
            marker=marker,
            s=21,
            label=label,
            zorder=3,
        )
    ax.axhline(0.3, ls="--", color=ORANGE, lw=1, alpha=0.65, label=t("验收线 0.30 px", "0.30 px target"))
    polish(ax)
    ax.set_xlim(-2, 89)
    ax.set_ylim(0, 0.34)
    ax.set_xlabel(t("机器人采样编号", "Robot stop ID"), color=INK)
    ax.set_ylabel(t("平均误差（px）", "Mean error (px)"), color=INK)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.035), ncol=3, frameon=False, fontsize=9)
    fig.text(
        0.055,
        0.380,
        t("逐帧平均重投影误差", "Mean Euclidean reprojection error by capture"),
        fontsize=14,
        weight="bold",
        color=INK,
    )
    cn = f"拟合 {qa['fit']['mean_px']:.3f} px   ·   留出 {qa['holdout']['mean_px']:.3f} px   ·   留出帧独立角点 {qa['disjoint_holdout']['mean_px']:.3f} px"
    en = f"Fit {qa['fit']['mean_px']:.3f} px   ·   Holdout {qa['holdout']['mean_px']:.3f} px   ·   Disjoint corners {qa['disjoint_holdout']['mean_px']:.3f} px"
    fig.text(0.055, 0.029, t(cn, en), fontsize=11, color=INK)
    fig.savefig(assets / "camera_calibration.png", dpi=152, facecolor="white")
    plt.close(fig)


def handeye(reports, assets):
    with (reports / "noise_trials.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.subplots_adjust(left=0.092, right=0.955, bottom=0.15, top=0.78, wspace=0.25, hspace=0.28)
    fig.text(
        0.055,
        0.938,
        t("采样姿态对手眼标定的影响", "Hand-eye sensitivity to motion diversity"),
        fontsize=24,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.885,
        t(
            "受控高斯噪声   /   每轴 0.05 mm、0.01°   ·   各点为 6 个种子的中位数",
            "Controlled Gaussian noise   /   0.05 mm and 0.01° per axis   ·   medians over 6 seeds",
        ),
        fontsize=11,
        color=INK,
    )
    for col, (mode, heading) in enumerate(
        [("eye_in_hand", t("眼在手上", "Eye in hand")), ("eye_to_hand", t("眼在手外", "Eye to hand"))]
    ):
        axes[0, col].set_title(heading, fontsize=15, weight="bold", color=INK, pad=9)
        for row, metric in enumerate(["translation_mm", "rotation_deg"]):
            ax = axes[row, col]
            for cone, color in [(70, TEAL), (6, ORANGE)]:
                for method, ls, marker in [("tsai_lenz", "-", "o"), ("daniilidis", "--", "s")]:
                    ns = (8, 16, 32)
                    medians = []
                    for n in ns:
                        group = [
                            float(v[metric])
                            for v in rows
                            if v["mount"] == mode
                            and v["level"] == "nominal"
                            and int(v["cone_deg"]) == cone
                            and int(v["n"]) == n
                            and v["method"] == method
                        ]
                        medians.append(np.median(group))
                    ax.plot(
                        ns,
                        medians,
                        color=color,
                        ls=ls,
                        marker=marker,
                        ms=6,
                        lw=1.8,
                        markerfacecolor="white" if ls == "--" else color,
                    )
            if row == 0:
                ax.axhline(0.5, color="#64798B", linestyle=":", lw=1)
            ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            ax.set_xticks([8, 16, 32], ["8", "16", "32"])
            ax.set_xlim(7, 36)
            polish(ax)
            if row == 1:
                ax.set_xlabel(t("采样位姿数", "Number of stops"), color=INK)
            ax.set_ylabel(
                (
                    t("平移误差（mm）", "Translation error (mm)")
                    if row == 0
                    else t("旋转误差（°）", "Rotation error (deg)")
                ),
                color=INK,
            )
    for row in range(2):
        lo = min(axes[row, i].get_ylim()[0] for i in range(2))
        hi = max(axes[row, i].get_ylim()[1] for i in range(2))
        for i in range(2):
            axes[row, i].set_ylim(lo, hi)
    handles = [
        Line2D([], [], color=TEAL, lw=3, label=t("转轴分散 70°", "Wide axes 70°")),
        Line2D([], [], color=ORANGE, lw=3, label=t("转轴集中 6°", "Narrow axes 6°")),
        Line2D([], [], color=INK, marker="o", label="Tsai–Lenz"),
        Line2D([], [], color=INK, ls="--", marker="s", mfc="white", label="Daniilidis"),
        Line2D([], [], color="#64798B", ls=":", label=t("平移验收线 0.5 mm", "0.5 mm target")),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.51, 0.016), frameon=False, fontsize=10
    )
    fig.savefig(assets / "handeye_sensitivity.png", dpi=152, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reports", "assets"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    camera(args.reports, args.assets)
    handeye(args.reports, args.assets)
    print("Rendered camera_calibration.png and handeye_sensitivity.png from the measured outputs.")
