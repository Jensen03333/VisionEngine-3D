"""Compare actual graph I/O and original-grid masks; the reference decoder is Ultralytics on CPU."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from pycocotools import mask as coco
from scipy.optimize import linear_sum_assignment
import torch
import torchvision  # Ultralytics uses torchvision.ops.nms when this module is loaded, as in Phase 3.
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms, ops
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from prepare_phase3 import read_json, rle, save_json

from phase4_metrics import GROUPS, mask_metrics, passes_mask_gate, passes_native_parity


def binary_instances(head, proto, shape, release):
    # Ultralytics NMS converts xywh in place, so keep the raw graph output intact.
    data = torch.from_numpy(head.copy())
    objs = release["objects"]
    det = nms.non_max_suppression(
        data, conf_thres=0.001, iou_thres=release["nms_iou"], max_det=release["max_det"], nc=len(objs)
    )[0]
    if not len(det) or not (det[:, 4] >= release["validation_confidence"]).any():
        return []
    side = proto.shape[-1] * 4
    boxes = ops.scale_boxes((side, side), det[:, :4], shape)
    masks = ops.process_mask_native(torch.from_numpy(proto[0]), det[:, 6:], boxes, shape).numpy()
    return [
        dict(object_id=objs[int(d[5])], score=float(d[4]), box=d[:4].tolist(), mask=rle(m))
        for d, m in zip(det, masks)
        if d[4] >= release["validation_confidence"] and m.any()
    ]


def match(a, b):
    rows = []
    for obj in sorted({x["object_id"] for x in a + b}):
        left = [x for x in a if x["object_id"] == obj]
        right = [x for x in b if x["object_id"] == obj]
        if left and right:
            ious = coco.iou([x["mask"] for x in left], [x["mask"] for x in right], [0] * len(right))
            ii, jj = linear_sum_assignment(-ious)
            for i, j in zip(ii, jj):
                rows.append((obj, float(ious[i, j]), False))
        rows.extend((obj, 0.0, True) for _ in range(abs(len(left) - len(right))))
    return rows


def tensor_differences(a, b, classes):
    delta = np.abs(a[0] - b[0])[0]
    return [
        float(delta[:4].max()),
        float(delta[4 : 4 + classes].max()),
        float(delta[4 + classes :].max()),
        float(np.max(np.abs(a[1] - b[1]))),
    ]


def reference(model_file, half=False):
    model = YOLO(str(model_file)).model.float().fuse(verbose=False).eval()
    if half:
        model = model.cuda().half()

    def forward(x):
        tensor = torch.from_numpy(x)
        if half:
            tensor = tensor.cuda().half()
        with torch.inference_mode():
            det, auxiliary = model(tensor)
            return [t.detach().float().cpu().numpy() for t in (det, auxiliary[-1])]

    return forward


def model_input(bgr):
    letter = LetterBox((512, 512), auto=False)(image=bgr)
    return np.ascontiguousarray(letter[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def native_mask(path, shape):
    mask = np.fromfile(path, dtype="u1").reshape(shape)
    if mask.max() != 1:
        raise ValueError(f"Invalid native mask: {path}")
    return rle(mask)


def ort_session(manifest, release, backend):
    half = backend == "cuda-fp16"
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    cuda = dict(device_id=0, gpu_mem_limit=268435456, arena_extend_strategy="kSameAsRequested",
                cudnn_conv_algo_search="HEURISTIC", cudnn_conv_use_max_workspace=0, use_tf32=int(half),
                do_copy_in_default_stream=1)
    wanted = "CPUExecutionProvider" if backend == "cpu" else "CUDAExecutionProvider"
    providers = [wanted] if backend == "cpu" else [(wanted, cuda), "CPUExecutionProvider"]
    graph = manifest.parent / release["graphs"]["fp16" if half else "fp32"]["file"]
    session = ort.InferenceSession(str(graph), sess_options=options, providers=providers)
    if session.get_providers()[0] != wanted or ort.__version__ != "1.20.0":
        raise RuntimeError(f"Unexpected ORT provider or version: {session.get_providers()}, {ort.__version__}")
    session.disable_fallback()
    return session


def checked_masks(args, release):
    doc = read_json(args.dataset / f"{args.split}_masks.json")
    published = defaultdict(list)
    for p in read_json(ROOT / f"reports/phase3/{args.split}_predictions.json"):
        if p["score"] >= release["validation_confidence"]:
            published[p["image_id"]].append(dict(object_id=p["category_id"], mask=p["segmentation"]))
    images = {Path(i["file_name"]).name: i for i in doc["images"]}
    paths = (args.dataset / f"{args.split}.txt").read_text().splitlines()
    rows = [json.loads(s) for s in args.rows.read_text().splitlines()]
    if len(paths) != len(rows) or len(rows) != len(images):
        raise ValueError("Incomplete boundary-check replay")
    refs, ort_native, torch_ort = [], [], []
    reviewed = 0
    input_error, raw_error = 0.0, np.zeros(len(GROUPS))
    policy = read_json(args.manifest.parent / "phase4_precision.json")
    fp16 = ort_session(args.manifest, release, "cuda-fp16")
    fp32 = ort_session(args.manifest, release, "cuda-fp32")
    with (args.reports / f"checked-{args.split}-iou.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "reviewed", "object_id", "iou", "unmatched"])
        for i, (name, row) in enumerate(zip(paths, rows)):
            im = images[Path(name).name]
            if row["index"] != i:
                raise ValueError("Frame order mismatch")
            bgr = cv2.imread(str(args.dataset / name))
            if bgr is None:
                raise FileNotFoundError(name)
            x = model_input(bgr)
            packed = x.astype("f2")
            raw = fp16.run(None, {"images": packed})
            classes = len(release["objects"])
            scores = raw[0][0, 4:4 + classes].astype("f4")
            expected = bool(scores.max() >= np.float32(policy["confidence"]) - np.float32(policy["score_radius"]))
            if expected != row["fp32_reviewed"]:
                raise ValueError(f"Independent ORT review decision differs at {name}")
            if expected:
                packed = x
                raw = fp32.run(None, {"images": packed})
            raw = [v.astype("f4", copy=False) for v in raw]
            captured = [np.fromfile(args.dump / f"{i}.{key}", dtype="<f4").reshape(v.shape)
                        for key, v in zip(("input", "head", "proto"), [packed, *raw])]
            if not all(np.isfinite(v).all() for v in [*captured, *raw]):
                raise ValueError(f"Non-finite checked graph I/O at {name}")
            input_error = max(input_error, float(np.max(np.abs(captured[0] - packed))))
            raw_error = np.maximum(raw_error, tensor_differences(raw, captured[1:], classes))
            python_masks = binary_instances(*raw, bgr.shape[:2], release)
            pred = []
            for j, det in enumerate(row["instances"]):
                mask = native_mask(args.dump / f"{i}_{j}.mask", (im["height"], im["width"]))
                pred.append(dict(object_id=det["object_id"], mask=mask))
            reviewed += row["fp32_reviewed"]
            pairs = match(published[im["id"]], pred)
            refs.extend(pairs)
            ort_native.extend(match(python_masks, pred))
            torch_ort.extend(match(published[im["id"]], python_masks))
            for obj, v, missing in pairs:
                writer.writerow([Path(name).stem, int(row["fp32_reviewed"]), obj, v, int(missing)])
    data = dict(
        split=args.split,
        frames=len(paths),
        reviewed_frames=reviewed,
        **mask_metrics(refs),
        python_ort_cpp=dict(**mask_metrics(ort_native), max_abs=dict(zip(GROUPS, raw_error.tolist()))),
        torch_python_ort=mask_metrics(torch_ort),
        input_max_abs=input_error,
    )
    data["strict_gate_passed"] = (passes_mask_gate(data) and passes_mask_gate(data["torch_python_ort"])
                                  and passes_native_parity(input_error, data["python_ort_cpp"]))
    save_json(args.reports / f"checked-{args.split}.json", data)
    print(json.dumps(data, indent=2))
    if not data["strict_gate_passed"]:
        raise ValueError("Checked deployment missed three-runtime instance or tensor parity")


def nms_trace(head, release):
    # Higher-confidence anchors are invariant to the lower proposal floor in greedily sorted NMS.
    h = head[0]
    n = len(release["objects"])
    categories = h[4 : 4 + n].argmax(axis=0)
    scores = h[4 : 4 + n].max(axis=0)
    centers = h[:2].T
    half = h[2:4].T * 0.5
    boxes = np.column_stack((centers - half, centers + half))
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)

    def overlap(a, b):
        intersect = np.prod(
            np.maximum(0, np.minimum(boxes[a, 2:], boxes[b, 2:]) - np.maximum(boxes[a, :2], boxes[b, :2]))
        )
        return float(intersect / (area[a] + area[b] - intersect))

    kept, exclude = [], {}
    for a in np.argsort(-scores, kind="stable"):
        if scores[a] < release["validation_confidence"]:
            break
        blocker = next(
            (b for b in kept if categories[a] == categories[b] and overlap(a, b) > release["nms_iou"]), None
        )
        if blocker is None:
            kept.append(int(a))
            if len(kept) == release["max_det"]:
                break
        else:
            exclude[int(a)] = int(blocker)
    return set(kept), exclude, overlap


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "dataset", "rows", "dump", "reports"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--backend", choices=("cpu", "cuda-fp32", "cuda-fp16", "cuda-fp16-checked"), required=True)
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--write-torch-fp16", action="store_true")
    args = p.parse_args()
    release = read_json(args.manifest)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.backend == "cuda-fp16-checked":
        checked_masks(args, release)
        return
    half = args.backend == "cuda-fp16"
    paths = [args.dataset / s for s in (args.dataset / "test.txt").read_text().splitlines()]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.write_torch_fp16:
        if not half:
            raise ValueError("FP16 checkpoint reference requires the half deployment")
        model = reference(args.manifest.parent / release["checkpoint"], half=True)
        for i, path in enumerate(paths):
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise FileNotFoundError(path)
            for suffix, data in zip(("head", "proto"), model(model_input(bgr))):
                data.astype("<f2").tofile(args.dump / f"{i}.torch16.{suffix}")
        print(f"Captured {len(paths)} real PyTorch CUDA FP16 forwards")
        return
    session = ort_session(args.manifest, release, args.backend)
    pt = reference(args.manifest.parent / release["checkpoint"])
    # CUDA FP16 versus the original FP32 checkpoint measures the deployment precision change as well.
    dataset = read_json(args.dataset / "test_masks.json")
    by_name = {Path(im["file_name"]).name: im for im in dataset["images"]}
    cpp_rows = [json.loads(s) for s in args.rows.read_text().splitlines()]
    if len(cpp_rows) != len(paths) or len(paths) != len(by_name):
        raise ValueError("Incomplete held-out replay")
    historical = defaultdict(list)
    for row in read_json(ROOT / "reports/phase3/test_predictions.json"):
        if row["score"] >= release["validation_confidence"]:
            historical[row["image_id"]].append(dict(object_id=row["category_id"], mask=row["segmentation"]))
    pair_rows, frame_rows, boundary_cases = [], [], []
    empties = defaultdict(int)
    for i, (path, row) in enumerate(zip(paths, cpp_rows)):
        if row["index"] != i:
            raise ValueError("Native frame order mismatch")
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        shape = bgr.shape[:2]
        x = model_input(bgr)
        packed = x.astype(np.float16) if half else x

        def raw(suffix, dims):
            return np.fromfile(args.dump / f"{i}.{suffix}", dtype="<f4").reshape(dims)

        input_diff = float(np.max(np.abs(raw("input", x.shape) - packed.astype(np.float32))))
        if not np.isfinite(input_diff):
            raise ValueError(f"Non-finite native input at {path}")
        torch_raw = pt(x)
        ort_raw = [v.astype(np.float32, copy=False) for v in session.run(None, {"images": packed})]
        native_raw = [raw("head", ort_raw[0].shape), raw("proto", ort_raw[1].shape)]
        if not all(np.isfinite(v).all() for engine in (torch_raw, ort_raw, native_raw) for v in engine):
            raise ValueError(f"Non-finite output at {path}")
        torch_masks = binary_instances(*torch_raw, shape, release)
        ort_masks = binary_instances(*ort_raw, shape, release)
        native_masks = []
        for j, d in enumerate(row["instances"]):
            native_masks.append(dict(**d, mask=native_mask(args.dump / f"{i}_{j}.mask", shape)))
        key = path.stem
        if half and sorted(d["object_id"] for d in native_masks) != sorted(
            d["object_id"] for d in torch_masks
        ):
            single, drop32, iou32 = nms_trace(torch_raw[0], release)
            half_kept, drop16, iou16 = nms_trace(native_raw[0], release)
            for anchor in sorted(single ^ half_kept):
                blocker = (drop16 if anchor in single else drop32).get(anchor)
                if blocker is not None:
                    boundary_cases.append(
                        dict(
                            image=key,
                            anchor=anchor,
                            other_anchor=blocker,
                            fp32_kept=anchor in single,
                            fp16_kept=anchor in half_kept,
                            fp32_box_iou=iou32(anchor, blocker),
                            fp16_box_iou=iou16(anchor, blocker),
                        )
                    )
        pairs = [
            ("torch_python_ort", torch_masks, ort_masks, torch_raw, ort_raw),
            ("torch_cpp", torch_masks, native_masks, torch_raw, native_raw),
            ("python_ort_cpp", ort_masks, native_masks, ort_raw, native_raw),
        ]
        if half:
            pt16 = [
                np.fromfile(args.dump / f"{i}.torch16.{suffix}", dtype="<f2").reshape(t.shape).astype("f4")
                for suffix, t in zip(("head", "proto"), ort_raw)
            ]
            if not all(np.isfinite(t).all() for t in pt16):
                raise ValueError("Non-finite PyTorch CUDA FP16 reference")
            m16 = binary_instances(*pt16, shape, release)
            pairs.extend(
                [
                    ("torch_fp32_fp16", torch_masks, m16, torch_raw, pt16),
                    ("torch_fp16_cpp", m16, native_masks, pt16, native_raw),
                    ("torch_fp16_python_ort", m16, ort_masks, pt16, ort_raw),
                ]
            )
        for name, left, right, a, b in pairs:
            diffs = tensor_differences(a, b, len(release["objects"]))
            frame_rows.append([key, name, len(left), len(right), input_diff, *diffs])
            empty = not left and not right
            empties[name] += int(empty)
            pair_rows.extend([key, name, obj, v, int(missing)] for obj, v, missing in match(left, right))
        history = historical[by_name[path.name]["id"]]
        pair_rows.extend(
            [key, "phase3_torch", obj, v, int(missing)] for obj, v, missing in match(history, torch_masks)
        )
        empties["phase3_torch"] += int(not history and not torch_masks)

    def write_csv(name, header, rows):
        with (args.reports / f"{args.backend}-{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    write_csv("tensors", ["image", "pair", "left", "right", "input_max_abs", *GROUPS], frame_rows)
    write_csv("instance-iou", ["image", "pair", "object_id", "iou", "unmatched"], pair_rows)
    results = {}
    for name in sorted(empties):
        masks = [r for r in pair_rows if r[1] == name]
        entry = dict(**mask_metrics([r[2:] for r in masks]), empty_frames=empties[name])
        raw_rows = [r for r in frame_rows if r[1] == name]
        if raw_rows:
            entry["max_abs"] = dict(zip(GROUPS, np.max([r[5:] for r in raw_rows], axis=0).tolist()))
        results[name] = entry
    stats = dict(
        backend=args.backend,
        python_ort=ort.__version__,
        torch=torch.__version__,
        torch_device="cpu",
        torch_precision="fp32",
        providers=session.get_providers(),
        test_frames=len(paths),
        input_max_abs=max(r[4] for r in frame_rows),
        pairs=results,
        boundary_cases=boundary_cases,
    )
    comparable = ("torch_fp16_cpp", "torch_fp16_python_ort") if half else ("torch_cpp", "torch_python_ort")
    stats["same_precision_gate_passed"] = all(
        passes_mask_gate(results[k]) for k in (*comparable, "python_ort_cpp", "phase3_torch")
    )
    stats["original_fp32_gate_passed"] = passes_mask_gate(results["torch_cpp"])
    stats["native_parity_passed"] = passes_native_parity(stats["input_max_abs"], results["python_ort_cpp"])
    save_json(args.reports / f"{args.backend}-alignment.json", stats)
    print(json.dumps(stats, indent=2), flush=True)
    if not stats["native_parity_passed"] or results["phase3_torch"]["min_iou"] != 1:
        raise ValueError("Native graph tensor/mask parity or archived reference reproduction failed")


if __name__ == "__main__":
    main()
