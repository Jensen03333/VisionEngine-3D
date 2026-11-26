"""Score one frozen checkpoint against original visible BOP masks; diagnose held-out instances."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from pycocotools import mask as cm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from fetch_phase3 import OBJECTS, digest
from prepare_phase3 import DEFAULT_OUT, NAMES, read_json, rle, save_json, verify_prepared

FLOOR = .001
NMS_IOU = .7
MAX_DET = 100
VISIBILITY = ("heavy", "partial", "clear")


def visibility(fraction):
    return VISIBILITY[0 if fraction < .3 else 1 if fraction < .7 else 2]


def group_by_image(rows):
    grouped = defaultdict(list)
    for a in rows:
        grouped[a["image_id"]].append(a)
    return grouped


def overlap(preds, truth):
    if not preds or not truth:
        return np.zeros((len(preds), len(truth)), dtype=float)
    return cm.iou([p["segmentation"] for p in preds], [g["segmentation"] for g in truth], [0]*len(truth))


def assign(preds, truth, ious, confidence):
    """Confidence-order, class-aware, one-to-one matches at inclusive mask IoU 0.50."""
    matches = {}
    accepted = 0
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["score"]):
        p = preds[pi]
        if p["score"] < confidence:
            break
        accepted += 1
        candidates = [j for j, g in enumerate(truth) if j not in matches and
                      g["category_id"] == p["category_id"] and ious[pi, j] >= .5]
        if candidates:
            gi = max(candidates, key=lambda j: ious[pi, j])
            matches[gi] = pi
    return matches, accepted


def pr(tp, predictions, gt):
    precision = tp/predictions if predictions else 0.
    recall = tp/gt if gt else 0.
    return dict(tp=tp, fp=predictions-tp, fn=gt-tp, precision=precision, recall=recall,
                f1=2*tp/(predictions+gt) if predictions+gt else 0.)


def frames(doc, predictions):
    ground, detected = group_by_image(doc["annotations"]), group_by_image(predictions)
    return [(im, ground[im["id"]], detected[im["id"]], overlap(detected[im["id"]], ground[im["id"]]))
            for im in doc["images"]]


def choose_threshold(validation):
    sweep = []
    for level in range(5, 100, 5):
        threshold = level/100
        tp = total = gt_count = 0
        for _, gt, pred, ious in validation:
            match, count = assign(pred, gt, ious, threshold)
            tp += len(match)
            total += count
            gt_count += len(gt)
        sweep.append(dict(confidence=threshold, **pr(tp, total, gt_count)))
    return max(sweep, key=lambda item: (item["f1"], item["confidence"]))["confidence"], sweep


def predict(model, dataset, doc, side):
    result = []
    for im in doc["images"]:
        image = cv2.imread(str(dataset / im["file_name"]))
        if image is None or image.shape[:2] != (im["height"], im["width"]):
            raise ValueError(f"Missing or invalid test image {im['file_name']}")
        det = model.predict(image, device="cpu", half=False, imgsz=side, rect=False, retina_masks=True,
                            conf=FLOOR, iou=NMS_IOU, max_det=MAX_DET, verbose=False)[0]
        if det.masks is None:
            if len(det.boxes):
                raise ValueError("Segmentation head did not produce masks")
            continue
        masks = det.masks.data.cpu().numpy()
        if masks.shape != (len(det.boxes), im["height"], im["width"]):
            raise ValueError("Prediction masks do not align with the original sensor grid")
        for cls, score, mask in zip(det.boxes.cls.tolist(), det.boxes.conf.tolist(), masks):
            result.append(dict(image_id=im["id"], category_id=OBJECTS[int(cls)], score=score,
                               segmentation=rle(mask != 0)))
    return result


def average_precision(doc, predictions):
    ground = COCO()
    ground.dataset = doc
    ground.createIndex()
    if predictions:
        dt = ground.loadRes([p.copy() for p in predictions])
    else:
        dt = COCO()
        dt.dataset = dict(images=doc["images"], categories=doc["categories"], annotations=[])
        dt.createIndex()
    ev = COCOeval(ground, dt, "segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    precision = ev.eval["precision"][:, :, :, 0, -1]
    by_class = {}
    for k, obj in enumerate(ev.params.catIds):
        arr = precision[:, :, k]
        valid = arr[arr >= 0]
        by_class[int(obj)] = float(valid.mean()) if valid.size else None
    return dict(mask_mAP50_95=float(ev.stats[0]), mask_mAP50=float(ev.stats[1]),
                mask_mAP75=float(ev.stats[2]), mask_AP50_95_by_object=by_class)


def diagnostics(doc, evaluated, threshold, report, split):
    rows, tp, predictions, gt_count = [], 0, 0, 0
    distractors = group_by_image(doc["distractors"])
    for im, truth, preds, ious in evaluated:
        matches, count = assign(preds, truth, ious, threshold)
        tp += len(matches)
        predictions += count
        gt_count += len(truth)
        # BOP allows overlap at depth discontinuities. Count spill only outside this instance's GT.
        masks = [cm.decode(a["segmentation"]).astype(bool) for a in truth + distractors[im["id"]]]
        occupied = np.sum(masks, axis=0, dtype=np.uint16) if masks else None
        for gi, g in enumerate(truth):
            pi = matches.get(gi)
            same = [j for j, p in enumerate(preds) if p["category_id"] == g["category_id"]]
            eligible = [j for j in same if preds[j]["score"] >= threshold]
            wrong = [j for j, p in enumerate(preds) if p["category_id"] != g["category_id"]
                     and p["score"] >= threshold and ious[j, gi] >= .5]
            if pi is not None:
                reason = "matched"
            elif wrong:
                reason = "wrong_class_overlap"
            elif any(ious[j, gi] >= .5 for j in eligible):
                reason = "assigned_to_another_instance"
            elif any(ious[j, gi] >= .5 for j in same):
                reason = "below_confidence"
            elif any(ious[j, gi] >= .1 for j in eligible):
                reason = "low_mask_iou"
            else:
                reason = "no_localized_same_class"
            best = max(range(len(preds)), key=lambda j: ious[j, gi], default=None)
            mask = masks[gi]
            neighboring = (occupied - mask) > 0
            contact = bool(np.any(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) & neighboring))
            spill = fp = predicted_area = 0
            if pi is not None:
                pm = cm.decode(preds[pi]["segmentation"]).astype(bool)
                extra = pm & ~mask
                predicted_area, fp, spill = int(pm.sum()), int(extra.sum()), int((extra & neighboring).sum())
            rows.append(dict(image_id=im["id"], frame=Path(im["file_name"]).stem, gt_index=g["gt_index"],
                             object_id=g["category_id"], visibility=g["visib_fract"], bin=visibility(g["visib_fract"]),
                             area=g["area"], reason=reason, match_pred_index=pi, best_overlap_pred_index=best,
                             best_any_iou=float(ious[best, gi]) if best is not None else 0.,
                             matched_iou=float(ious[pi, gi]) if pi is not None else 0.,
                             score=preds[pi]["score"] if pi is not None else None, contact_3px=int(contact),
                             pred_area=predicted_area, excess_px=fp, neighbor_spill_px=spill,
                             neighbor_spill_fraction=spill/predicted_area if predicted_area else 0.))
    with (report/f"{split}_instances.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    bins = {}
    for label in VISIBILITY:
        group = [r for r in rows if r["bin"] == label]
        hits = sum(r["reason"] == "matched" for r in group)
        bins[label] = dict(gt=len(group), matched=hits, recall=hits/len(group) if group else None)
    touching = [r for r in rows if r["reason"] == "matched" and r["contact_3px"]]
    total_iou = sum(r["matched_iou"] for r in rows)
    metrics = dict(**pr(tp, predictions, gt_count), gt=gt_count, predictions=predictions,
                   mask_iou_matched=total_iou/tp if tp else None, mask_iou_gt_zero_misses=total_iou/gt_count,
                   visibility=bins, matched_touching=len(touching),
                   touching_with_neighbor_spill=sum(r["neighbor_spill_px"] > 0 for r in touching),
                   touching_neighbor_spill_px=sum(r["neighbor_spill_px"] for r in touching))
    return metrics, rows


def failure_image(case, evaluated, doc, dataset, path, title, threshold):
    im, truth, preds, _ = next(f for f in evaluated if f[0]["id"] == case["image_id"])
    g = next(t for t in truth if t["gt_index"] == case["gt_index"])
    base = cv2.imread(str(dataset / im["file_name"]))
    mask = cm.decode(g["segmentation"]).astype(bool)
    pred_index = case["match_pred_index"]
    matched = pred_index is not None
    if pred_index is None:
        pred_index = case["best_overlap_pred_index"] if case["best_any_iou"] >= .1 else None
    pred = preds[pred_index] if pred_index is not None else None
    pm = cm.decode(pred["segmentation"]).astype(bool) if pred else np.zeros_like(mask)
    other = np.zeros_like(mask)
    for target in truth + [a for a in doc["distractors"] if a["image_id"] == im["id"]]:
        if target["gt_index"] != g["gt_index"]:
            other |= cm.decode(target["segmentation"]).astype(bool)
    overlay = base.copy()
    if matched:
        for region, color in ((pm & ~mask, (5, 175, 255)), (pm & ~mask & other, (50, 45, 245))):
            overlay[region] = .28 * base[region] + .72 * np.array(color)
    else:
        overlay[mask] = .68 * base[mask] + .32 * np.array((85, 240, 100))
    for region, color in ((pm, (255, 180, 30)), (mask, (85, 240, 100))):
        cont, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cont, -1, color, 1, cv2.LINE_AA)
    x, y, w, h = g["bbox"]
    pad = max(24, int(.65*max(w, h)))
    roi = np.s_[max(0,y-pad):min(mask.shape[0],y+h+pad), max(0,x-pad):min(mask.shape[1],x+w+pad)]
    def panel(image):
        crop = image[roi]
        s = min(400/crop.shape[1], 330/crop.shape[0])
        resized = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        pane = np.full((330, 400, 3), 32, np.uint8)
        oh, ow = resized.shape[:2]
        pane[(330-oh)//2:(330-oh)//2+oh, (400-ow)//2:(400-ow)//2+ow] = resized
        return pane
    canvas = np.full((473, 824, 3), 32, np.uint8)
    canvas[56:386, 8:408], canvas[56:386, 416:816] = panel(base), panel(overlay)
    def caption(line, x0, y0, scale=.5):
        cv2.putText(canvas, line, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, scale, (232, 237, 239), 1, cv2.LINE_AA)

    caption(title, 10, 27, .68)
    caption("RGB crop", 10, 49)
    caption("Ground truth and matched mask" if matched else "Ground truth and closest candidate", 418, 49)
    caption(f"{case['frame']}   GT object {case['object_id']}, instance {case['gt_index']}   "
            f"visible fraction {case['visibility']:.3f}", 10, 408)
    if matched:
        caption(f"Matched score {case['score']:.3f}   IoU {case['matched_iou']:.3f}   "
                f"neighbor spill {case['neighbor_spill_px']} px", 10, 432)
        legend = [("GT", (85, 240, 100)), ("prediction", (255, 180, 30)),
                  ("spill onto adjacent part", (50, 45, 245)), ("other excess", (5, 175, 255))]
    else:
        evidence = (f"Closest object {pred['category_id']}, score {pred['score']:.3f}, "
                    f"IoU {case['best_any_iou']:.3f}" if pred else "No overlapping candidate")
        caption(f"{evidence}   Operating threshold {threshold:.2f}", 10, 432)
        legend = [("visible GT", (85, 240, 100)), ("closest candidate", (255, 180, 30))]
    x0 = 10
    for label, color in legend:
        cv2.rectangle(canvas, (x0, 447), (x0+13, 459), color, -1)
        caption(label, x0+20, 459)
        x0 += 39 + cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0]
    if not cv2.imwrite(str(path), canvas):
        raise OSError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--reports", type=Path, default=ROOT / "reports/phase3")
    p.add_argument("--assets", type=Path, default=ROOT / "assets/phase3")
    p.add_argument("--checkpoint", type=Path, help="Published .pt for evaluating without the build cache")
    args = p.parse_args()
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    args.assets.mkdir(parents=True, exist_ok=True)
    training = read_json(args.reports / "training.json")
    if verify_prepared(args.dataset, ("val", "test")) != training["split_sha256"]:
        raise ValueError("Evaluation dataset differs from the training split manifest")
    checkpoint = args.checkpoint or args.reports / training["best_checkpoint"]
    if digest(checkpoint) != training["checkpoint_sha256"]:
        raise ValueError("Training/checkpoint mismatch")
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != NAMES:
        raise ValueError("Checkpoint class mapping differs from the CAD catalog")
    result = dict(checkpoint_sha256=training["checkpoint_sha256"], imgsz=training["imgsz"],
                  confidence_floor=FLOOR, nms_iou=NMS_IOU, max_det=MAX_DET, evaluation_device="cpu_fp32")
    for split in ("val", "test"):
        doc = read_json(args.dataset / f"{split}_masks.json")
        predictions = predict(model, args.dataset, doc, training["imgsz"])
        save_json(args.reports / f"{split}_predictions.json", predictions)
        evaluated = frames(doc, predictions)
        if split == "val":
            threshold, sweep = choose_threshold(evaluated)
            result["confidence"] = threshold
            save_json(args.reports/"validation_threshold.json", dict(selected=threshold, sweep=sweep))
        metrics, rows = diagnostics(doc, evaluated, threshold, args.reports, split)
        result[split] = dict(**average_precision(doc, predictions), **metrics)
        if split == "test":
            cases = {}
            missed = [r for r in rows if r["bin"] == "heavy" and r["reason"] != "matched"]
            spilled = [r for r in rows if r["contact_3px"] and r["neighbor_spill_px"] > 0]
            if missed:
                cases["occlusion"] = max(missed, key=lambda r: r["area"])
            if spilled:
                cases["edge_spill"] = max(spilled, key=lambda r: r["neighbor_spill_px"])
            for name, case in cases.items():
                title = "Heavy occlusion | missed instance" if name == "occlusion" else "Touching parts | mask spill"
                failure_image(case, evaluated, doc, args.dataset, args.assets/f"{name}.png", title, threshold)
            result["cases"] = cases
        print(split, result[split], flush=True)
    save_json(args.reports/"metrics.json", result)


if __name__ == "__main__":
    main()
