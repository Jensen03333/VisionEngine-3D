"""Render matched orthographic views of the actual sensor and cleaned point clouds."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
import numpy as np
from PIL import Image

from phase1_cloud import read_cloud

ROOT = Path(__file__).resolve().parents[2]
INK = "#153047"
SLATE = "#44596C"
FIELD = "#E8EFF2"


def unit(x):
    return x / np.linalg.norm(x)


def basis(normal):
    up = unit(normal)
    right = unit(np.array([1.0, 0, 0]) - up * up[0])
    away = np.cross(up, right)
    right = unit(0.985 * right + 0.17 * away)
    away = np.cross(up, right)
    return np.stack([right, 0.83 * away + 0.56 * up, 0.56 * away - 0.83 * up])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT / "datasets/raw/tless_phase1")
    p.add_argument("--replay", type=Path, default=ROOT / "datasets/generated/phase1")
    p.add_argument("--output", type=Path, default=ROOT / "assets/phase1")
    p.add_argument("--frame", type=int, default=2)
    args = p.parse_args()
    info = json.loads((args.replay / "summary.json").read_text())
    frame = next(f for f in info["frames"] if f["frame_id"] == args.frame)
    if not frame["plane"]["detected"]:
        raise ValueError("Height above support requires a detected plane")
    manifest = json.loads((ROOT / "datasets/phase1_manifest.json").read_text())
    name = f"{args.frame:06d}"
    scene = Path(manifest["scene"])
    base = args.replay / info["cloud_directory"] / name
    raw, clean = [read_cloud(base / (key + ".ply"))["xyz"].astype(np.float64) for key in ("raw", "clean")]
    n = np.array(frame["plane"]["normal"])
    origin = -frame["plane"]["offset_m"] * n
    axes = basis(n)
    proj = [(points - origin) @ axes.T for points in (raw, clean)]
    heights = [(points @ n + frame["plane"]["offset_m"]) * 1000 for points in (raw, clean)]
    xlim = (proj[0][:, 0].min() - 0.012, proj[0][:, 0].max() + 0.012)
    ylim = (proj[0][:, 1].min() - 0.018, proj[0][:, 1].max() + 0.018)
    # A fixed scale gives the two panels and future rerenders the same physical interpretation.
    palette = LinearSegmentedColormap.from_list("surface_height",
        ["#273F5D", "#356C92", "#388FA1", "#58AAA4", "#A8C593", "#E5CB81", "#F5AF58"])
    scale = Normalize(0, 110, clip=True)
    families = {font.name for font in font_manager.fontManager.ttflist}
    font = next((family for family in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC")
                 if family in families), None)
    if font:
        plt.rcParams["font.family"] = [font, "DejaVu Sans"]
    def label(chinese, english):
        return chinese if font else english
    fig = plt.figure(figsize=(14, 5.8), facecolor="white")
    fig.text(0.035, 0.928, label("从 RGB-D 深度图到清洗后的场景点云", "From RGB-D to a clean scene cloud"),
             color=INK, fontsize=26, weight="bold")
    fig.text(0.037, 0.861, label(f"T-LESS  /  PrimeSense 结构光相机     ·     场景 {scene.name}     ·     帧 {name}",
             f"T-LESS  /  PrimeSense structured light     ·     Scene {scene.name}     ·     Frame {name}"),
             fontsize=11, color=SLATE)
    positions = [(0.035,0.244,0.292,0.475), (0.355,0.244,0.292,0.475), (0.675,0.244,0.292,0.475)]
    titles = label(["相机实拍 RGB", "原始场景点云", "清洗后场景点云"], ["Sensor RGB", "Raw scene cloud", "Clean scene cloud"])
    subtitles = label([f"{frame['width']} × {frame['height']} 像素，彩色与深度已对齐",
                       f"工作空间内的 {len(raw):,} 个测量点", f"{len(clean):,} 个带定向法向的点"],
                      [f"{frame['width']} × {frame['height']} registered pixels", f"{len(raw):,} workspace points",
                       f"{len(clean):,} points with oriented normals"])
    for index, (left, bottom, width, height) in enumerate(positions):
        fig.text(left, 0.778, titles[index], fontsize=15.5, weight="bold", color=INK)
        fig.text(left, 0.733, subtitles[index], fontsize=10, color=SLATE)
        ax = fig.add_axes([left, bottom, width, height])
        ax.set_facecolor(FIELD)
        if index == 0:
            with Image.open(args.dataset / scene / "rgb" / (name + ".png")) as rgb:
                ax.imshow(rgb)
            ax.set_aspect("equal", adjustable="datalim")
        else:
            points = proj[index-1]
            order = np.argsort(points[:, 2])[::-1]  # far to near, same virtual viewpoint for both panels
            ax.scatter(points[order, 0], points[order, 1], c=heights[index-1][order], s=0.53 if index==1 else 1.45,
                       cmap=palette, norm=scale, linewidths=0, edgecolors="none", marker="o", rasterized=True)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#D5DFE6")
    fig.add_artist(plt.Line2D([0.035, 0.967], [0.199, 0.199], color="#D5DFE6", linewidth=0.8, transform=fig.transFigure))
    fig.text(0.035, 0.137, label("支撑平面拟合", "Support plane"), fontsize=11, color=INK, weight="bold")
    fig.text(0.035, 0.086, label(f"{frame['plane']['inliers']:,} 个体素内点    ·    残差 RMS {frame['plane']['rms_m']*1000:.2f} mm",
             f"{frame['plane']['inliers']:,} voxel inliers    ·    {frame['plane']['rms_m']*1000:.2f} mm RMS"),
             fontsize=10.5, color=SLATE)
    fig.text(0.468, 0.136, label("相对支撑平面的高度（mm）", "Height above fitted plane (mm)"),
             fontsize=11, color=INK, weight="bold")
    cax = fig.add_axes([0.468, 0.095, 0.475, 0.015])
    bar = fig.colorbar(ScalarMappable(norm=scale, cmap=palette), cax=cax, orientation="horizontal", ticks=[0,30,60,90,110])
    bar.set_ticklabels(["≤ 0", "30", "60", "90", "≥ 110"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=9, colors=SLATE, length=0, pad=4)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"scene_{scene.name}_frame_{name}"
    out = args.output / (stem + ".png")
    fig.savefig(out, dpi=152, facecolor="white", metadata={"Title": "T-LESS RGB-D point cloud cleaning",
        "Description": f"T-LESS, Hodaň et al., CC BY 4.0. Scene {scene.name}, frame {name}. RGB and derived point clouds."})
    plt.close(fig)
    shutil.copyfile(base / "clean.ply", args.output / (stem + "_clean.ply"))
    print(f"Exported {out.name} and {len(clean):,} cleaned vertices.")


if __name__ == "__main__":
    main()
