"""Export and execute both static YOLO segmentation graphs before publishing their contract."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python_lab/dataset_tools"))
from fetch_phase3 import OBJECTS, digest
from prepare_phase3 import DEFAULT_OUT, NAMES, read_json, save_json


def input_tensor(path, side):
    from ultralytics.data.augment import LetterBox
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Cannot decode validation image {path}")
    bgr = LetterBox(new_shape=(side, side), auto=False)(image=image)
    return np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)/255.


def check_graph(path, half, inputs, side):
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph, full_check=True)
    dtype = TensorProto.FLOAT16 if half else TensorProto.FLOAT
    tensors = [*graph.graph.input, *graph.graph.output]
    specs = [{"name": t.name, "type": TensorProto.DataType.Name(t.type.tensor_type.elem_type),
              "shape": [d.dim_value for d in t.type.tensor_type.shape.dim]} for t in tensors]
    anchors = sum((side//stride)**2 for stride in (8, 16, 32))
    expected = [[1, 3, side, side], [1, 4+len(OBJECTS)+32, anchors], [1, 32, side//4, side//4]]
    if [s["shape"] for s in specs] != expected or any(t.type.tensor_type.elem_type != dtype for t in tensors):
        raise ValueError(f"Incompatible graph input/output: {specs}")
    weights = Counter()
    for t in graph.graph.initializer:
        weights[TensorProto.DataType.Name(t.data_type)] += int(np.prod(t.dims))
    if weights[TensorProto.DataType.Name(dtype)] < 1_000_000:
        raise ValueError("Missing learned weights at the advertised precision")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    outputs = []
    for array in inputs:
        y = session.run(None, {specs[0]["name"]: array.astype(np.float16 if half else np.float32)})
        if [list(a.shape) for a in y] != expected[1:] or not all(np.isfinite(a).all() for a in y):
            raise ValueError("Non-finite or malformed segmentation heads")
        scores = y[0][:, 4:4+len(OBJECTS)]
        if scores.min() < 0 or scores.max() > 1 or not np.any(scores) or not np.any(y[1]):
            raise ValueError("Invalid score/prototype output")
        outputs.append([a.astype(np.float32) for a in y])
    opset = next(item.version for item in graph.opset_import if item.domain == "")
    return dict(opset=opset, tensors=specs, initializer_elements=dict(weights),
                nodes=len(graph.graph.node), operators=sorted({n.op_type for n in graph.graph.node}),
                sha256=digest(path), bytes=path.stat().st_size), outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=ROOT / "reports/phase3")
    p.add_argument("--dataset", type=Path, default=DEFAULT_OUT)
    p.add_argument("--out", type=Path, default=ROOT / "models")
    p.add_argument("--checkpoint", type=Path, help="Published .pt for export without the build cache")
    args = p.parse_args()
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    train = read_json(args.reports/"training.json")
    checkpoint = args.checkpoint or args.reports / train["best_checkpoint"]
    if digest(checkpoint) != train["checkpoint_sha256"]:
        raise ValueError("Trained checkpoint digest mismatch")
    val = read_json(args.dataset/"val_masks.json")
    positive = {a["image_id"] for a in val["annotations"]}
    images = [next(im for im in val["images"] if im["id"] not in positive),
              next(im for im in val["images"] if im["id"] in positive)]
    inputs = [input_tensor(args.dataset / im["file_name"], train["imgsz"]) for im in images]
    args.out.mkdir(parents=True, exist_ok=True)
    results, outputs = {}, {}
    with TemporaryDirectory(prefix="phase3-export-", dir=args.out) as temp:
        stage = Path(temp)
        pt = stage/"best.pt"
        shutil.copyfile(checkpoint, pt)
        files = []
        for precision in ("fp32", "fp16"):
            half = precision == "fp16"
            model = YOLO(str(pt))
            if list(model.names.values()) != NAMES:
                raise ValueError("Unexpected checkpoint vocabulary")
            graph = Path(model.export(format="onnx", device=0 if half else "cpu", half=half,
                                      imgsz=train["imgsz"], batch=1, opset=17, simplify=False,
                                      dynamic=False, nms=False, verbose=False))
            metadata, out = check_graph(graph, half, inputs, train["imgsz"])
            filename = f"tless_yolo11s_seg_{precision}_{metadata['sha256'][:12]}.onnx"
            candidate = stage/filename
            graph.rename(candidate)
            files.append(candidate)
            results[precision] = dict(file=filename, **metadata)
            outputs[precision] = out
        diffs = []
        for im, single, half in zip(images, outputs["fp32"], outputs["fp16"]):
            d = np.abs(single[0] - half[0])
            diffs.append(dict(image=im["file_name"], max_box_abs_px=float(d[:, :4].max()),
                              max_score_abs=float(d[:, 4:4+len(OBJECTS)].max()),
                              max_coefficient_abs=float(d[:, 4+len(OBJECTS):].max()),
                              max_prototype_abs=float(np.max(np.abs(single[1]-half[1])))))
        checkpoint_name = f"tless_yolo11s_seg_{train['checkpoint_sha256'][:12]}.pt"
        local_pt = stage/checkpoint_name
        pt.rename(local_pt)
        files.append(local_pt)
        contract = dict(model="YOLO11s-seg", license="AGPL-3.0", checkpoint=checkpoint_name,
                        checkpoint_sha256=train["checkpoint_sha256"], objects=list(OBJECTS), names=NAMES,
                        input="RGB NCHW [0,1], centered square letterbox, fill 114, bilinear",
                        output0="cx,cy,w,h in input pixels, 5 class probabilities, 32 mask coefficients",
                        output1="32 prototype planes in NCHW order", embedded_nms=False,
                        validation_confidence=read_json(args.reports/"validation_threshold.json")["selected"],
                        nms_iou=.7, max_det=100, graphs=results)
        for file in files:
            os.replace(file, args.out/file.name)
        # Content-addressed files protect the previously published release until this final rename.
        save_json(args.out/"phase3_model.json", contract)
    audit = dict(checker="onnx.checker.check_model(full_check=True)", onnx=onnx.__version__,
                 runtime=ort.__version__, provider="CPUExecutionProvider", graphs=results,
                 local_fp32_fp16_smoke=diffs, checkpoint_sha256=train["checkpoint_sha256"])
    save_json(args.reports/"onnx.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
