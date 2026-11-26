"""Regression tests for acquisition isolation, mask topology and instance metrics."""
import contextlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from pycocotools import mask as cm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"python_lab/dataset_tools"), str(ROOT/"python_lab/train_seg")]
from fetch_phase3 import OBJECTS, SCENES
from prepare_phase3 import audit_splits, polygon, rle, source_masks
from evaluate import assign, average_precision, choose_threshold, diagnostics, frames, visibility
from verify_phase3 import coco_operating_point


class Phase3Tests(unittest.TestCase):
    def rows(self):
        owners = [(f"test_primesense/{s:06}", split) for split, scenes in SCENES.items() for s in scenes]
        owners += [(f"train_primesense/{obj:06}", "train") for obj in OBJECTS]
        return [dict(split=split, name=group, source_groups=[group], sources=[group+"/rgb/000001.png"],
                     rgb_sha256=str(i)) for i, (group, split) in enumerate(owners)]

    def test_complete_groups_with_matching_numeric_ids_are_distinct(self):
        owners = audit_splits(self.rows())
        self.assertEqual(owners["train_primesense/000019"], "train")
        self.assertEqual(owners["test_primesense/000019"], "test")

    def test_adjacent_frames_and_held_out_copy_paste_are_rejected(self):
        rows = self.rows()
        mixed = dict(rows[0], sources=[*rows[0]["sources"], "test_primesense/000014/rgb/000003.png"])
        with self.assertRaises(ValueError):
            audit_splits([*rows, mixed])
        mixed["source_groups"] = [*mixed["source_groups"], "test_primesense/000014"]
        with self.assertRaises(ValueError):
            audit_splits([*rows, mixed])

    def test_duplicate_rgb_across_independent_scene_names_is_rejected(self):
        rows = self.rows()
        val = next(r for r in rows if r["split"] == "val")
        val["rgb_sha256"] = rows[0]["rgb_sha256"]
        with self.assertRaises(ValueError):
            audit_splits(rows)

    def test_hole_disconnected_island_and_one_pixel_truth(self):
        mask = np.zeros((54, 70), np.uint8)
        mask[3:43, 2:35] = mask[20:40, 40:62] = 1
        mask[11:31, 9:27] = 0
        out = cv2.fillPoly(np.zeros_like(mask), [polygon(mask)], 1)
        self.assertEqual((int(out[16,15]), int(out[30,50])), (0, 1))
        self.assertGreater((out & mask).sum()/(out | mask).sum(), .98)
        self.assertTrue(np.array_equal(cm.decode(rle(mask)), mask))
        tiny = np.zeros_like(mask)
        tiny[4, 4] = 1
        self.assertIsNone(polygon(tiny))
        self.assertEqual(cm.area(rle(tiny)), 1)

    def test_original_pixels_and_reported_visibility_survive_bop_area_discrepancy(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            masks = root / "scene/mask_visib"
            masks.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(masks / "000003_000000.png"), np.full((3, 3), 255, np.uint8)))
            audit = []
            items = source_masks(root, "scene", 3, [{"obj_id": 19}],
                                 [{"px_count_visib": 8, "visib_fract": .8}], (3, 3), audit)
            self.assertEqual((items[0][2], int(items[0][3].sum())), (.8, 9))
            self.assertEqual((audit[0]["png_area"], audit[0]["metadata_area"]), (9, 8))

    def test_confidence_order_class_and_one_to_one_assignment(self):
        gt = [{"category_id": k} for k in (22, 22, 19)]
        pred = [dict(category_id=k, score=c) for k,c in ((22,.75),(22,.95),(19,.85),(24,.6))]
        iou = np.array([[.96,.65,0],[.83,0,0],[.99,0,.49],[0,0,.95]])
        matches, count = assign(pred, gt, iou, .75)
        self.assertEqual((matches, count), ({0:1, 1:0}, 3))

    def test_negative_frames_affect_precision_and_validation_threshold(self):
        docs = {"images":[{"id":1},{"id":2}], "annotations":[dict(image_id=1,category_id=19)]}
        truth = docs["annotations"]
        observed = [(docs["images"][0], truth, [dict(score=.81,category_id=19)], np.ones((1,1))),
                    (docs["images"][1], [], [dict(score=.72,category_id=19)], np.zeros((1,0)))]
        threshold, sweep = choose_threshold(observed)
        self.assertEqual(threshold, .80)
        self.assertEqual(next(r for r in sweep if r["confidence"] == .70)["fp"], 1)
        self.assertEqual([visibility(x) for x in (.299, .3, .7)], ["heavy","partial","clear"])

    def test_coco_perfect_and_empty_predictions_on_rle(self):
        m = np.zeros((20,26), np.uint8)
        m[5:15,3:23] = 1
        m[8:10,7:12] = 0
        gt = dict(id=1,image_id=1,category_id=22,segmentation=rle(m),area=int(m.sum()),
                  bbox=list(cv2.boundingRect(m)),iscrowd=0)
        doc = dict(info={},images=[dict(id=1,width=26,height=20)],categories=[dict(id=22,name="tless_22")],
                   annotations=[gt])
        pred = [dict(image_id=1,category_id=22,segmentation=rle(m),score=.9)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertAlmostEqual(average_precision(doc,pred)["mask_mAP50_95"],1)
            self.assertEqual(average_precision(doc,[])["mask_mAP50"],0)
        self.assertEqual(frames(doc,pred)[0][3][0,0],1)

    def test_neighbor_spill_and_occluded_miss_match_independent_coco_counts(self):
        primary = np.zeros((10, 16), np.uint8)
        primary[2:8, 2:8] = 1
        other = np.zeros_like(primary)
        other[2:8, 8:11] = 1
        hidden = np.zeros_like(primary)
        hidden[2:4, 13:15] = 1
        prediction = primary.copy()
        prediction[2:8, 8:10] = 1

        def annotation(mask, obj, index, fraction):
            return dict(id=index+1, image_id=1, gt_index=index, category_id=obj, visib_fract=fraction,
                        segmentation=rle(mask), area=int(mask.sum()), bbox=list(cv2.boundingRect(mask)), iscrowd=0)

        doc = dict(info={}, images=[dict(id=1, file_name="scene.png", width=16, height=10)],
                   categories=[dict(id=19, name="a"), dict(id=20, name="b")],
                   annotations=[annotation(primary, 19, 0, 1.), annotation(hidden, 20, 1, .2)],
                   distractors=[annotation(other, 17, 2, 1.)])
        pred = [dict(image_id=1, category_id=19, score=.8, segmentation=rle(prediction))]
        with TemporaryDirectory() as work:
            metrics, rows = diagnostics(doc, frames(doc, pred), .5, Path(work), "sample")
        self.assertEqual((rows[0]["contact_3px"], rows[0]["neighbor_spill_px"]), (1, 12))
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 0, 1))
        self.assertEqual(metrics["visibility"]["heavy"]["recall"], 0)
        self.assertAlmostEqual(metrics["mask_iou_gt_zero_misses"], .375)
        with contextlib.redirect_stdout(io.StringIO()):
            official = coco_operating_point(doc, pred, .5)
        for key, value in official.items():
            self.assertAlmostEqual(metrics[key], value)


if __name__ == "__main__":
    unittest.main()
