"""Regression tests for the acceptance decision applied to the measured masks and tensors."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python_lab/export_onnx"))
from phase4_metrics import GROUPS, mask_metrics, passes_mask_gate, passes_native_parity


class Phase4AcceptanceTest(unittest.TestCase):
    def test_high_mean_does_not_hide_instances_below_or_at_threshold(self):
        rows = [(19, 1.0, False)] * 198 + [(19, .995, False), (23, .99, False)]
        result = mask_metrics(rows)
        self.assertGreater(result["mean_iou"], .995)
        self.assertEqual(result["instances_iou_over_995"], 198)
        self.assertFalse(passes_mask_gate(result))
        rows[-1] = (23, 1.0, False)
        self.assertFalse(passes_mask_gate(mask_metrics(rows)))  # 199/200 equals the strict cutoff.

    def test_missing_detection_stays_in_both_denominators(self):
        m = mask_metrics([(19, 1, False)] * 199 + [(19, 0, True)])
        self.assertEqual((m["unmatched"], m["instance_slots"]), (1, 200))
        self.assertEqual((m["mean_iou"], m["fraction_iou_over_995"]), (.995, .995))
        self.assertFalse(passes_mask_gate(m))

    def test_raw_tensor_drift_fails_even_with_identical_masks(self):
        m = mask_metrics([(23, 1.0, False)])
        m["max_abs"] = dict.fromkeys(GROUPS, 0)
        self.assertTrue(passes_native_parity(0, m))
        self.assertFalse(passes_native_parity(1e-7, m))
        m["max_abs"]["prototype"] = 1e-7
        self.assertFalse(passes_native_parity(0, m))

    def test_empty_or_nonfinite_comparisons_are_rejected(self):
        with self.assertRaises(ValueError):
            mask_metrics([])
        with self.assertRaises(ValueError):
            mask_metrics([(19, float("nan"), False)])


if __name__ == "__main__":
    unittest.main()
