"""Independently replay the held-out operating point and verify published evidence."""
import argparse
import csv
import json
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
from prepare_phase3 import DEFAULT_OUT, polygon, read_json, save_json


def audit_saved_labels(dataset, split, expected):
    doc = read_json(dataset/f"{split}_masks.json")
    grouped = {}
    for ann in doc["annotations"]:
        grouped.setdefault(ann["image_id"], []).append(ann)
    worst, scores, skipped = None, [], []
    for im in doc["images"]:
        name = Path(im["file_name"]).stem
        lines = (dataset/"labels"/split/f"{name}.txt").read_text().splitlines()
        annotations = grouped.get(im["id"], [])
        cursor = 0
        for ann in annotations:
            gt = np.ascontiguousarray(cm.decode(ann["segmentation"]))
            row = dict(file=im["file_name"], obj=ann["category_id"], gt_index=ann["gt_index"], area=ann["area"])
            if len(lines) < len(annotations) and polygon(gt) is None:
                skipped.append(row)
                continue
            values = np.fromstring(lines[cursor], sep=" ")
            cursor += 1
            if values[0] != OBJECTS.index(ann["category_id"]):
                raise ValueError(f"Changed polygon class order in {name}")
            points = np.rint(values[1:].reshape(-1, 2) * [im["width"], im["height"]]).astype(np.int32)
            raster = cv2.fillPoly(np.zeros_like(gt), [points], 1)
            score = float(np.count_nonzero(gt & raster)/np.count_nonzero(gt | raster))
            scores.append(score)
            if worst is None or score < worst["iou"]:
                worst = dict(**row, iou=score, components=cv2.connectedComponents(gt)[0]-1)
        if cursor != len(lines):
            raise ValueError(f"Unmatched polygon in {name}")
    if (len(skipped) != expected["polygon_unrepresentable"] or
            not np.isclose(np.mean(scores), expected["polygon_mean_iou"], rtol=0, atol=1e-10)):
        raise ValueError(f"Serialized polygons differ from the dataset report for {split}")
    return dict(worst=worst, median=float(np.median(scores)), q01=float(np.quantile(scores,.01)),
                unrepresentable=skipped)


def coco_operating_point(doc, predictions, confidence):
    gt = COCO()
    gt.dataset = doc
    gt.createIndex()
    if predictions:
        det = gt.loadRes(predictions)
    else:
        det = COCO()
        det.dataset = {**doc, "annotations": []}
        det.createIndex()
    ev = COCOeval(gt, det, "segm")
    ev.params.areaRng = [ev.params.areaRng[0]]
    ev.params.areaRngLbl = ["all"]
    ev.params.iouThrs = np.array([.5])
    ev.evaluate()
    tp = positives = detected = 0
    sum_iou = 0.
    for entry in ev.evalImgs:
        if entry is None:
            continue
        positives += np.count_nonzero(~np.asarray(entry["gtIgnore"], dtype=bool))
        for i, score in enumerate(entry["dtScores"]):
            if score < confidence or entry["dtIgnore"][0, i]:
                continue
            detected += 1
            truth_id = int(entry["dtMatches"][0, i])
            if truth_id:
                tp += 1
                pred_mask = det.anns[entry["dtIds"][i]]["segmentation"]
                truth_mask = gt.anns[truth_id]["segmentation"]
                sum_iou += cm.iou([pred_mask], [truth_mask], [0])[0, 0]
    return dict(tp=tp, fp=detected-tp, fn=int(positives)-tp,
                mask_iou_gt_zero_misses=float(sum_iou/positives))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=ROOT / "reports/phase3")
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    args = p.parse_args()
    reports = args.reports
    train = read_json(reports/"training.json")
    release = read_json(args.models/"phase3_model.json")
    export = read_json(reports/"onnx.json")
    scores = read_json(reports/"metrics.json")
    hashes = {train["checkpoint_sha256"], release["checkpoint_sha256"], export["checkpoint_sha256"],
              scores["checkpoint_sha256"], digest(args.models/release["checkpoint"])}
    if len(hashes) != 1 or train["split_sha256"] != digest(reports/"split.json"):
        raise ValueError("Training, scoring and release provenance differs")
    for key in ("fp32", "fp16"):
        graph = release["graphs"][key]
        if graph != export["graphs"][key] or digest(args.models/graph["file"]) != graph["sha256"]:
            raise ValueError(f"Incorrect published {key} graph")
    with (reports/"epochs.csv").open(encoding="utf8") as stream:
        curves = list(csv.DictReader(stream))
    ap = [float(row["metrics/mAP50-95(M)"]) for row in curves]
    if (not train["amp"] or not train["scaler"] or len(ap) != train["epochs"] or
            abs(ap[train["best_epoch"]-1] - max(ap)) > 2e-6 or
            abs(max(ap) - train["best_val_mask_ap"]) > 2e-6):
        raise ValueError("Validation weight selection or AMP evidence mismatch")
    usage = read_json(reports/"resources.json")
    with (reports/"memory.csv").open() as stream:
        memory = [int(row["device_used_bytes"]) for row in csv.DictReader(stream)]
    if (not memory or max(memory) != usage["nvml_peak_bytes"] or len(memory) != usage["samples"]
            or max(memory) >= 3_200_000_000 or not 1 <= train["batch"] <= 8 or train["imgsz"] > 640):
        raise ValueError("Resource evidence exceeds project limits or is incomplete")
    threshold = read_json(reports/"validation_threshold.json")["selected"]
    if scores["confidence"] != threshold or release["validation_confidence"] != threshold:
        raise ValueError("Test and release confidence differs from the validation operating point")
    reproduced = coco_operating_point(read_json(args.dataset/"test_masks.json"),
                                      read_json(reports/"test_predictions.json"), threshold)
    for key, value in reproduced.items():
        if not np.isclose(value, scores["test"][key], rtol=0, atol=1e-10):
            raise ValueError(f"Independent COCO match replay differs for {key}")
    split = read_json(reports/"split.json")
    polygons = {key: audit_saved_labels(args.dataset, key, counts) for key, counts in split["counts"].items()}
    save_json(reports/"polygon-audit.json", polygons)
    save_json(reports/"source-annotation-check.json", split["source_area_discrepancies"])
    result = dict(status="PASS", identical_checkpoint_sha256=hashes.pop(), verified_graphs=2,
                  best_epoch=train["best_epoch"], samples=len(memory), device_peak_bytes=max(memory),
                  test_confidence=threshold, independent_test=reproduced)
    save_json(reports/"verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
