"""Build scene-disjoint YOLO labels and exact, original-resolution BOP mask test annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from scipy.spatial import cKDTree
import yaml

from fetch_phase3 import OBJECTS, RAW, ROOT, SCENES, atomic_bytes, digest, verify

DEFAULT_OUT = ROOT / "datasets/generated/phase3"
NAMES = [f"tless_{obj:02}" for obj in OBJECTS]
SEED = 1729


def save_json(path, data):
    atomic_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def polygon(mask):
    """Splice closed contour walks with out-and-back bridges, including holes and islands."""
    loops, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    loops = sorted((c[:, 0, :] for c in loops), key=cv2.contourArea, reverse=True)
    if not loops or cv2.contourArea(loops[0]) == 0:
        return None
    points = loops[0]
    for other in loops[1:]:
        distances, indices = cKDTree(points).query(other)
        j = int(np.argmin(distances))
        i = int(indices[j])
        points = np.concatenate((points[:i+1], other[j:], other[:j+1], points[i:]))
    return points


def rle(mask):
    code = coco_mask.encode(np.asfortranarray(mask, dtype=np.uint8))
    code["counts"] = code["counts"].decode("ascii")
    return code


def audit_splits(records):
    owners, contents = {}, {}
    planned = {f"test_primesense/{s:06}": split for split, scenes in SCENES.items() for s in scenes}
    planned.update({f"train_primesense/{o:06}": "train" for o in OBJECTS})
    for row in records:
        split = row["split"]
        if set(row["source_groups"]) != {s.split("/rgb/")[0] for s in row["sources"]}:
            raise ValueError("Image provenance disagrees with the declared acquisition groups")
        for group in row["source_groups"]:
            if owners.setdefault(group, split) != split or planned.get(group) != split:
                raise ValueError(f"Source scene crosses splits: {group}")
        if contents.setdefault(row["rgb_sha256"], split) != split:
            raise ValueError(f"Identical RGB pixels across splits: {row['name']}")
    if owners != planned:
        raise ValueError("Incomplete split or Phase 1 scene leakage")
    return owners


def verify_prepared(folder, splits):
    audit = read_json(folder / "split.json")
    audit_splits(audit["images"])
    cfg = yaml.safe_load((folder / "data.yaml").read_text())
    if cfg != {**{s: f"{s}.txt" for s in SCENES}, "names": NAMES}:
        raise ValueError("Dataset YAML differs from the frozen split")
    for split in splits:
        if digest(folder/f"{split}_masks.json") != audit["mask_sha256"][split]:
            raise ValueError(f"Changed original mask annotations in {split}")
        records = [r for r in audit["images"] if r["split"] == split]
        paths = (folder/f"{split}.txt").read_text().splitlines()
        expected = [f"./images/{split}/{r['name']}.png" for r in records]
        if paths != expected or len(paths) != len(set(paths)):
            raise ValueError(f"Changed or repeated {split} image list")
        for path, row in zip(paths, records):
            im = cv2.imread(str(folder/path))
            label = folder/"labels"/split/(row["name"]+".txt")
            if (im is None or hashlib.sha256(im[:, :, ::-1].tobytes()).hexdigest() != row["rgb_sha256"]
                    or digest(label) != row["label_sha256"]):
                raise ValueError(f"Changed image or training polygon: {path}")
    return digest(folder/"split.json")


def source_masks(raw, group, frame, ids, details, shape, discrepancies):
    if len(ids) != len(details):
        raise ValueError("BOP annotation lengths differ")
    masks = []
    for index, (gt, info) in enumerate(zip(ids, details)):
        path = raw / group / "mask_visib" / f"{frame:06}_{index:06}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != shape:
            raise ValueError(f"Missing or unregistered visible mask {path}")
        mask = (mask != 0).astype(np.uint8)
        visible = float(info["visib_fract"])
        area = int(mask.sum())
        if not 0 <= visible <= 1 or info["px_count_visib"] < 0:
            raise ValueError(f"Invalid BOP visibility metadata {path}")
        if area != info["px_count_visib"]:
            discrepancies.append(dict(file=path.relative_to(raw).as_posix(), object_id=gt["obj_id"],
                                      png_area=area, metadata_area=info["px_count_visib"]))
        masks.append((int(gt["obj_id"]), index, visible, mask))
    return masks


def load_sprites(raw, names, discrepancies):
    sprites = []
    for obj in OBJECTS:
        group = f"train_primesense/{obj:06}"
        gt, info = (read_json(raw / group / n) for n in ("scene_gt.json", "scene_gt_info.json"))
        for name in names[group]:
            rgb = cv2.imread(str(raw / name))
            frame = int(Path(name).stem)
            items = source_masks(raw, group, frame, gt[str(frame)], info[str(frame)], rgb.shape[:2], discrepancies)
            if len(items) != 1 or items[0][0] != obj:
                raise ValueError(f"Expected one object in {name}")
            mask = items[0][3]
            x, y, w, h = cv2.boundingRect(mask)
            if w and h:
                sprites.append((obj, name, rgb[y:y+h, x:x+w].copy(), mask[y:y+h, x:x+w].copy()))
    return sprites


def composite(rng, bg, sprites):
    image = bg.copy()
    h, w = image.shape[:2]
    visible, sources, centers = [], [], []
    for index in range(int(rng.integers(3, 8))):
        obj, name, crop, mask = sprites[rng.integers(len(sprites))]
        size = int(rng.integers(74, 158))
        scale = size / max(mask.shape)
        # The enclosing square retains the full crop at any in-plane rotation.
        side = int(np.ceil(np.hypot(*mask.shape) * scale)) + 4
        center = ((mask.shape[1] - 1)/2, (mask.shape[0] - 1)/2)
        transform = cv2.getRotationMatrix2D(center, rng.uniform(-180, 180), scale)
        transform[:, 2] += (side/2 - np.asarray(center))
        fg = cv2.warpAffine(crop, transform, (side, side), borderMode=cv2.BORDER_REPLICATE)
        footprint = cv2.warpAffine(mask, transform, (side, side), flags=cv2.INTER_NEAREST) != 0
        if centers and rng.random() < .55:
            c = centers[int(rng.integers(len(centers)))] + rng.normal(0, size * .45, 2)
        else:
            c = rng.uniform([w*.15, h*.16], [w*.85, h*.84])
        x, y = np.clip((c - side/2).astype(int), [0, 0], [w-side, h-side])
        centers.append(np.array([x + side/2, y + side/2]))
        roi = np.s_[y:y+side, x:x+side]
        image[roi][footprint] = np.clip(fg[footprint]*rng.uniform(.78, 1.18), 0, 255).astype(np.uint8)
        for _, _, full in visible:
            full[roi][footprint] = 0
        full = np.zeros((h, w), np.uint8)
        full[roi] = footprint
        visible.append((obj, int(footprint.sum()), full))
        sources.append(name)
    return image, [(o, i, float(m.sum()/area), m) for i, (o, area, m) in enumerate(visible)], sources


class DatasetWriter:
    def __init__(self, out):
        self.out = out
        self.records, self.quality = [], []
        self.docs = {s: {"info": {"description": "T-LESS Phase 3 visible masks"}, "images": [],
                         "annotations": [], "distractors": [],
                         "categories": [{"id": o, "name": n} for o, n in zip(OBJECTS, NAMES)]} for s in SCENES}

    def add(self, split, name, rgb, items, sources, original=None):
        h, w = rgb.shape[:2]
        group_names = sorted({"/".join(s.split("/")[:2]) for s in sources})
        rel = f"images/{split}/{name}.png"
        dest = self.out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if original:
            shutil.copyfile(original, dest)
        elif not cv2.imwrite(str(dest), rgb):
            raise OSError(f"Cannot write {dest}")
        doc = self.docs[split]
        image_id = len(doc["images"]) + 1
        doc["images"].append(dict(id=image_id, file_name=rel, height=h, width=w))
        row = dict(split=split, name=name, source_groups=group_names, sources=sources,
                   rgb_sha256=hashlib.sha256(rgb[:, :, ::-1].tobytes()).hexdigest())
        self.records.append(row)
        labels = []
        for obj, index, fraction, mask in items:
            area = int(mask.sum())
            if area == 0:
                continue
            target = obj in OBJECTS
            bucket = doc["annotations"] if target else doc["distractors"]
            bucket.append(dict(image_id=image_id, id=len(bucket) + 1, category_id=obj, gt_index=index,
                               visib_fract=fraction, area=area, bbox=list(cv2.boundingRect(mask)),
                               segmentation=rle(mask), iscrowd=0))
            if not target:
                continue
            pts = polygon(mask)
            iou = 0.0
            if pts is not None:
                restored = cv2.fillPoly(np.zeros_like(mask), [pts], 1)
                iou = float(np.count_nonzero(mask & restored)/np.count_nonzero(mask | restored))
                xy = pts / np.array([w, h])
                labels.append(str(OBJECTS.index(obj)) + " " + " ".join(f"{v:.8f}" for v in xy.flat))
            self.quality.append((split, pts is None, iou))
        label = self.out / "labels" / split / (name + ".txt")
        content = ("\n".join(labels) + ("\n" if labels else "")).encode()
        atomic_bytes(label, content)
        row["label_sha256"] = hashlib.sha256(content).hexdigest()

    def finish(self, source_id, report, discrepancies):
        groups = audit_splits(self.records)
        counts = {}
        for split, doc in self.docs.items():
            save_json(self.out / f"{split}_masks.json", doc)
            paths = ["./" + im["file_name"] for im in doc["images"]]
            atomic_bytes(self.out / f"{split}.txt", ("\n".join(paths) + "\n").encode())
            classes = Counter(a["category_id"] for a in doc["annotations"])
            if set(classes) != set(OBJECTS):
                raise ValueError(f"Missing class in {split}: {classes}")
            results = [(skip, iou) for s, skip, iou in self.quality if s == split]
            ious = [iou for skip, iou in results if not skip]
            counts[split] = dict(images=len(paths), target_instances=sum(classes.values()), by_object=classes,
                                 polygon_unrepresentable=sum(skip for skip, _ in results),
                                 polygon_min_iou=min(ious), polygon_mean_iou=float(np.mean(ious)))
            # No stale Ultralytics label cache after regeneration.
            (self.out / "labels" / f"{split}.cache").unlink(missing_ok=True)
        config = {s: f"{s}.txt" for s in SCENES}
        config["names"] = NAMES
        atomic_bytes(self.out / "data.yaml", yaml.safe_dump(config, sort_keys=False).encode())
        mask_hashes = {s: digest(self.out/f"{s}_masks.json") for s in SCENES}
        audit = dict(seed=SEED, source=source_id, group_owner=groups, counts=counts, mask_sha256=mask_hashes,
                     source_area_discrepancies=discrepancies,
                     images=self.records)
        save_json(self.out / "split.json", audit)
        save_json(report, audit)
        print(json.dumps(counts, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--report", type=Path, default=ROOT / "reports/phase3/split.json")
    args = p.parse_args()
    source_id = verify(args.raw)
    names = {}
    for name in sorted(read_json(args.raw / "sources.json")["files"]):
        if "/rgb/" in name:
            names.setdefault(name.split("/rgb/")[0], []).append(name)
    if set(yaml.safe_load((ROOT / "config/objects_meta.yaml").read_text())["objects"]) != set(OBJECTS):
        raise ValueError("Phase 3 vocabulary differs from the project CAD catalog")
    cv2.setNumThreads(1)
    writer, backgrounds, discrepancies = DatasetWriter(args.out), [], []
    for split, scenes in SCENES.items():
        for scene in scenes:
            group = f"test_primesense/{scene:06}"
            gt, info = (read_json(args.raw / group / s) for s in ("scene_gt.json", "scene_gt_info.json"))
            for source in names[group]:
                frame = int(Path(source).stem)
                path = args.raw / source
                rgb = cv2.imread(str(path))
                items = source_masks(args.raw, group, frame, gt[str(frame)], info[str(frame)], rgb.shape[:2], discrepancies)
                writer.add(split, f"s{scene:02}_f{frame:06}", rgb, items, [source], path)
                if split == "train" and all(obj not in OBJECTS for obj, *_ in items):
                    backgrounds.append(source)
    sprites = load_sprites(args.raw, names, discrepancies)
    rng = np.random.default_rng(SEED)
    for i in range(160):
        bg = backgrounds[int(rng.integers(len(backgrounds)))]
        rgb, items, used = composite(rng, cv2.imread(str(args.raw / bg)), sprites)
        writer.add("train", f"paste_{i:04}", rgb, items, [bg, *used])
    writer.finish(source_id, args.report, discrepancies)


if __name__ == "__main__":
    main()
