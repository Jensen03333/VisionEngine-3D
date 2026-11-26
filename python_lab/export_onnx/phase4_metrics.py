"""Precision gates shared by the real-data alignment runner and its unit tests."""
import numpy as np

GROUPS = ("box_px", "score", "coefficient", "prototype")
TARGET = 0.995


def mask_metrics(matches):
    if not matches:
        raise ValueError("No foreground comparisons")
    values = np.array([v for _, v, _ in matches])
    if not (np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()):
        raise ValueError("Invalid mask IoU")
    passed = int(np.count_nonzero(values > TARGET))
    return dict(
        instance_slots=len(values),
        unmatched=sum(int(missing) for _, _, missing in matches),
        instances_iou_over_995=passed,
        mean_iou=float(values.mean()),
        min_iou=float(values.min()),
        fraction_iou_over_995=passed / len(values),
    )


def passes_mask_gate(metrics):
    return metrics["mean_iou"] > TARGET and metrics["fraction_iou_over_995"] > TARGET


def passes_native_parity(input_error, metrics):
    return (input_error == 0 and set(metrics["max_abs"]) == set(GROUPS)
            and all(v == 0 for v in metrics["max_abs"].values())
            and passes_mask_gate(metrics))
