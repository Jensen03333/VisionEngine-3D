"""Validation-only comparison of unchanged FP16 weights under alternative ORT execution policies."""
from collections import defaultdict
import gc
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch

root = Path.cwd()
sys.path.insert(0, str(root / "python_lab/export_onnx"))
from align_phase4 import binary_instances, match, model_input, read_json, reference

data = root / "datasets/generated/phase3"
release = read_json(root / "models/phase3_model.json")
names = (data / "val.txt").read_text().splitlines()
ids = {Path(x["file_name"]).name: x["id"] for x in read_json(data / "val_masks.json")["images"]}
fp32 = defaultdict(list)
for r in read_json(root / "reports/phase3/val_predictions.json"):
    if r["score"] >= release["validation_confidence"]:
        fp32[r["image_id"]].append(dict(object_id=r["category_id"], mask=r["segmentation"]))
cv2.setNumThreads(1)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
fp16 = {}
model = reference(root / "models" / release["checkpoint"], half=True)
for name in names:
    im = cv2.imread(str(data / name))
    fp16[name] = binary_instances(*model(model_input(im)), im.shape[:2], release)
del model
gc.collect()
torch.cuda.empty_cache()
for optimization, use_tc in (("ORT_ENABLE_ALL",1), ("ORT_ENABLE_BASIC",1), ("ORT_DISABLE_ALL",1), ("ORT_ENABLE_ALL",0)):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = getattr(ort.GraphOptimizationLevel, optimization)
    opts.intra_op_num_threads, opts.inter_op_num_threads = 2, 1
    cuda = dict(device_id=0, gpu_mem_limit=268435456, arena_extend_strategy="kSameAsRequested",
                cudnn_conv_algo_search="HEURISTIC", cudnn_conv_use_max_workspace=0, use_tf32=use_tc,
                do_copy_in_default_stream=1)
    graph = root / "models" / release["graphs"]["fp16"]["file"]
    session = ort.InferenceSession(str(graph), opts, providers=[("CUDAExecutionProvider", cuda), "CPUExecutionProvider"])
    assert session.get_providers()[0] == "CUDAExecutionProvider"
    session.disable_fallback()
    scores = defaultdict(list)
    for name in names:
        im = cv2.imread(str(data / name))
        raw = session.run(None, {"images": model_input(im).astype("f2")})
        pred = binary_instances(*(x.astype("f4") for x in raw), im.shape[:2], release)
        for ref, masks in (("PyTorch-FP32",fp32[ids[Path(name).name]]),("PyTorch-FP16",fp16[name])):
            scores[ref].extend(match(masks, pred))
    for ref, rows in scores.items():
        iou = np.array([i for _, i, _ in rows])
        print(f"{optimization} use_tf32={use_tc} reference={ref} val_frames={len(names)} "
              f"pass_instances={sum(iou > .995)}/{len(iou)} mean_iou={np.mean(iou):.8f} unmatched={sum(u for _,_,u in rows)}", flush=True)
    del session
