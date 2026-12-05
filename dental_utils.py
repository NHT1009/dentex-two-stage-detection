"""
dental_utils.py — Shared utilities for the Two-Stage Dental X-ray pipeline (DENTEX).

Used by 01_prepare_data.py, 02_train_stage1.py, 02b_mine_healthy_crops.py,
03_train_stage2.py and 04_evaluate_end2end.py.

Contents
  * Paths & class definitions (FDI 32 teeth, 5 Stage-2 classes)
  * Robust image IO (unicode paths on Windows, 16-bit / gray PNG)
  * Letterbox ROI cropping with context padding + bbox jitter
  * Box utilities (IoU, NMS)
  * COCO-style evaluation (mAP@50, mAP@50:95) + Precision/Recall at an operating point
  * Anatomical FDI post-processing (unique tooth ID per jaw + positional ordering)
  * Unified detector wrappers: YOLO (ultralytics), RF-DETR (rfdetr), D-FINE (transformers)
  * Latency / parameter counting, CSV logging
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time

# Windows consoles default to cp1252: libraries that print unicode tables (rfdetr uses `rich`)
# would crash with UnicodeEncodeError. Force UTF-8 for this process and its children.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUTF8", "1")
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_STAGE1 = ROOT / "data" / "stage1"
DATA_STAGE2 = ROOT / "data" / "stage2"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

STAGE1_COCO = DATA_STAGE1 / "coco"          # train/ valid/ test/ each with _annotations.coco.json
STAGE1_YOLO = DATA_STAGE1 / "yolo"          # images/{train,val,test} labels/{train,val,test} data.yaml
ANATOMY_JSON = DATA_STAGE1 / "anatomy.json"
DISEASE_GT_JSON = DATA_STAGE2 / "disease_gt.json"

COCO_SPLIT_DIR = {"train": "train", "val": "valid", "test": "test"}

# --------------------------------------------------------------------------------------
# Classes
# --------------------------------------------------------------------------------------
# FDI two-digit notation: quadrant (1=upper-right, 2=upper-left, 3=lower-left, 4=lower-right
# of the PATIENT) x tooth position 1..8 (1 = central incisor, 8 = third molar).
FDI_CLASSES: List[int] = [q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)]
FDI_NAMES: List[str] = [str(f) for f in FDI_CLASSES]
FDI_TO_IDX: Dict[int, int] = {f: i for i, f in enumerate(FDI_CLASSES)}
NUM_FDI = len(FDI_CLASSES)  # 32

STAGE2_CLASSES: List[str] = ["Healthy", "Caries", "Deep Caries", "Periapical Lesion", "Impacted"]
DISEASE_CLASSES: List[str] = STAGE2_CLASSES[1:]
# When one tooth carries several DENTEX diagnoses, the single-label Stage-2 target uses this priority
DISEASE_PRIORITY: List[str] = ["Impacted", "Periapical Lesion", "Deep Caries", "Caries"]


def normalize_disease_name(name: str) -> Optional[str]:
    n = str(name).strip().lower().replace("_", " ").replace("-", " ")
    if "impact" in n:
        return "Impacted"
    if "periapical" in n or "lesion" in n:
        return "Periapical Lesion"
    if "deep" in n:
        return "Deep Caries"
    if "caries" in n or "cavity" in n:
        return "Caries"
    if "healthy" in n or "normal" in n:
        return "Healthy"
    return None


def pick_primary_label(labels: Sequence[str]) -> str:
    for p in DISEASE_PRIORITY:
        if p in labels:
            return p
    return labels[0]


# --------------------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------------------
def read_image(path: os.PathLike | str) -> np.ndarray:
    """Read any PNG/JPG (8/16-bit, gray/RGB) as uint8 BGR. Works with unicode paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        lo, hi = np.percentile(img, 0.5), np.percentile(img, 99.5)
        img = np.clip((img - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def write_image(path: os.PathLike | str, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    buf.tofile(str(path))


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link (no admin rights needed on NTFS, zero extra disk) or copy as fallback."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def load_json(p) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, p) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------------------
# ROI cropping
# --------------------------------------------------------------------------------------
def jitter_box(box_xyxy, rng: np.random.Generator, shift: float = 0.08, scale: float = 0.12):
    """Random bounding-box jitter: translate centre by +-shift*size and rescale by 1+-scale.
    Simulates Stage-1 localisation noise so Stage 2 is robust to imperfect detections."""
    x1, y1, x2, y2 = map(float, box_xyxy)
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2 + rng.uniform(-shift, shift) * w
    cy = (y1 + y2) / 2 + rng.uniform(-shift, shift) * h
    s = rng.uniform(1 - scale, 1 + scale)
    w, h = w * s * rng.uniform(0.95, 1.05), h * s * rng.uniform(0.95, 1.05)
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def letterbox_crop(img: np.ndarray, box_xyxy, pad_ratio: float = 0.12, out_size: int = 384,
                   fill: int = 0) -> np.ndarray:
    """Crop a tooth ROI with `pad_ratio` context on each side, then letterbox to a square
    `out_size` x `out_size` canvas preserving the aspect ratio (no anatomical distortion)."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(float, box_xyxy)
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    x1, x2 = x1 - pad_ratio * w, x2 + pad_ratio * w
    y1, y2 = y1 - pad_ratio * h, y2 + pad_ratio * h
    xi1, yi1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
    xi2, yi2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
    if xi2 - xi1 < 2 or yi2 - yi1 < 2:
        return np.full((out_size, out_size, 3), fill, np.uint8)
    crop = img[yi1:yi2, xi1:xi2]
    ch, cw = crop.shape[:2]
    r = out_size / max(ch, cw)
    nw, nh = max(1, int(round(cw * r))), max(1, int(round(ch * r)))
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (nw, nh), interpolation=interp)
    canvas = np.full((out_size, out_size, 3), fill, np.uint8)
    ox, oy = (out_size - nw) // 2, (out_size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    return canvas


# --------------------------------------------------------------------------------------
# Box utils
# --------------------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return np.array(keep, dtype=int)


def xyxy_to_xywh(b):
    return [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]


# --------------------------------------------------------------------------------------
# Detection result container
# --------------------------------------------------------------------------------------
@dataclass
class Dets:
    boxes: np.ndarray   # (N,4) xyxy, original image pixels
    scores: np.ndarray  # (N,)
    labels: np.ndarray  # (N,) class index 0..31 (FDI_CLASSES[label])

    @staticmethod
    def empty() -> "Dets":
        return Dets(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), int))

    def __len__(self):
        return len(self.scores)

    def subset(self, idx) -> "Dets":
        idx = np.asarray(idx, dtype=int)
        return Dets(self.boxes[idx], self.scores[idx], self.labels[idx])


# --------------------------------------------------------------------------------------
# Anatomical FDI post-processing
# --------------------------------------------------------------------------------------
def fdi_postprocess(d: Dets, anatomy: Optional[dict] = None, agnostic_iou: float = 0.7,
                    max_shift: int = 2, reorder: bool = True, min_score: float = 0.0,
                    reorder_min_score: float = 0.0) -> Dets:
    """Enforce anatomical consistency of FDI predictions within one radiograph.

    1. Class-agnostic NMS (IoU>agnostic_iou): one physical tooth cannot carry two FDI labels.
    2. Unique-ID assignment (Hungarian): every FDI number appears at most once per jaw.
       A detection keeps its label (cost -score) or is moved to a neighbouring tooth number
       in the SAME quadrant (|delta|<=max_shift, cost -score*0.5^delta). Unassignable
       duplicates are dropped. Quadrant changes are never allowed.
    3. Positional ordering: inside each quadrant, tooth numbers must increase monotonically
       away from the midline. The x-direction per quadrant is learned from the training
       labels (anatomy.json), so the rule is independent of the image display convention.
       Only detections with score >= reorder_min_score take part in the re-ordering.
    """
    if len(d) == 0:
        return d
    keep = np.where(d.scores >= min_score)[0]
    d = d.subset(keep)
    if len(d) == 0:
        return d
    d = d.subset(nms(d.boxes, d.scores, agnostic_iou))

    from scipy.optimize import linear_sum_assignment
    n = len(d)
    BIG = 1e6
    cost = np.full((n, NUM_FDI + n), BIG)
    cost[:, NUM_FDI:] = 0.0  # "drop" columns
    q_of = np.array([FDI_CLASSES[k] // 10 for k in range(NUM_FDI)])
    t_of = np.array([FDI_CLASSES[k] % 10 for k in range(NUM_FDI)])
    for i in range(n):
        q, t, s = q_of[d.labels[i]], t_of[d.labels[i]], float(d.scores[i])
        for k in range(NUM_FDI):
            if q_of[k] != q:
                continue
            delta = abs(int(t_of[k]) - int(t))
            if delta <= max_shift:
                cost[i, k] = -s * (0.5 ** delta)
    rows, cols = linear_sum_assignment(cost)
    new_labels = d.labels.copy()
    keep = []
    for r, c in zip(rows, cols):
        if c < NUM_FDI and cost[r, c] < BIG:
            new_labels[r] = c
            keep.append(r)
    keep = np.array(sorted(keep), dtype=int)
    d = Dets(d.boxes[keep], d.scores[keep], new_labels[keep])

    if reorder and anatomy and len(d) > 1:
        cx = (d.boxes[:, 0] + d.boxes[:, 2]) / 2
        labels = d.labels.copy()
        for q in (1, 2, 3, 4):
            sign = anatomy.get("x_direction", {}).get(str(q), 0)
            if sign == 0:
                continue
            # only confident teeth define the anatomical order; low-score candidates are left untouched
            idx = np.where((q_of[labels] == q) & (d.scores >= reorder_min_score))[0]
            if len(idx) < 2:
                continue
            pos_order = idx[np.argsort(cx[idx] * sign, kind="stable")]
            sorted_labels = np.sort(labels[idx])  # same quadrant -> sorting idx == sorting tooth no.
            labels[pos_order] = sorted_labels
        d = Dets(d.boxes, d.scores, labels)
    return d


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def coco_map(gt: dict, preds: List[dict], cat_ids: Optional[List[int]] = None) -> Dict[str, float]:
    """gt: COCO dict. preds: [{image_id, category_id, bbox[xywh], score}].
    Returns mAP50 and mAP50_95 (COCO protocol, maxDets=100)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if len(preds) == 0:
        return {"mAP50": 0.0, "mAP50_95": 0.0}
    gt = dict(gt)
    gt.setdefault("info", {})
    gt.setdefault("licenses", [])
    with contextlib.redirect_stdout(io.StringIO()):
        cgt = COCO()
        cgt.dataset = gt
        cgt.createIndex()
        cdt = cgt.loadRes(preds)
        ev = COCOeval(cgt, cdt, "bbox")
        if cat_ids is not None:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"mAP50": float(max(ev.stats[1], 0)), "mAP50_95": float(max(ev.stats[0], 0))}


def precision_recall(gts: Dict[int, tuple], preds: Dict[int, tuple], iou_thr: float = 0.5,
                     conf_thr: float = 0.25, num_classes: Optional[int] = None) -> Dict[str, float]:
    """Class-aware greedy matching at an operating point.
    gts/preds: image_id -> (boxes xyxy (N,4), labels (N,)[, scores (N,)])."""
    tp = fp = fn = 0
    for img_id, (gb, gl) in gts.items():
        pb, pl, ps = preds.get(img_id, (np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)))
        m = ps >= conf_thr
        pb, pl, ps = pb[m], pl[m], ps[m]
        order = np.argsort(-ps)
        pb, pl = pb[order], pl[order]
        matched = np.zeros(len(gb), bool)
        ious = iou_matrix(pb, gb)
        for i in range(len(pb)):
            cand = np.where((gl == pl[i]) & (~matched))[0]
            if len(cand) == 0:
                fp += 1
                continue
            j = cand[np.argmax(ious[i, cand])]
            if ious[i, j] >= iou_thr:
                matched[j] = True
                tp += 1
            else:
                fp += 1
        fn += int((~matched).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_detector(detector, coco_json: Path, images_dir: Path, conf: float = 0.001,
                      op_conf: float = 0.25, postprocess: bool = False, anatomy: Optional[dict] = None,
                      max_images: Optional[int] = None, progress: bool = True) -> Dict[str, float]:
    """Run a detector over a COCO split and compute mAP50, mAP50:95, Precision, Recall."""
    gt = load_json(coco_json)
    images = gt["images"][:max_images] if max_images else gt["images"]
    img_ids = {im["id"] for im in images}
    gt = {**gt, "images": images, "annotations": [a for a in gt["annotations"] if a["image_id"] in img_ids]}
    by_img: Dict[int, list] = {}
    for a in gt["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    preds, P, G = [], {}, {}
    it = images
    if progress:
        from tqdm import tqdm
        it = tqdm(images, desc="eval", leave=False)
    for im in it:
        img = read_image(images_dir / im["file_name"])
        d = detector.predict(img, conf=conf)
        if postprocess:
            d = fdi_postprocess(d, anatomy)
        for b, s, l in zip(d.boxes, d.scores, d.labels):
            preds.append({"image_id": im["id"], "category_id": int(l), "bbox": xyxy_to_xywh(b),
                          "score": float(s)})
        P[im["id"]] = (d.boxes, d.labels.astype(int), d.scores)
        anns = by_img.get(im["id"], [])
        gb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                       for a in anns]).reshape(-1, 4)
        G[im["id"]] = (gb, np.array([a["category_id"] for a in anns], int))
    res = coco_map(gt, preds)
    res.update(precision_recall(G, P, conf_thr=op_conf))
    return res


# --------------------------------------------------------------------------------------
# Hardware helpers
# --------------------------------------------------------------------------------------
def _cpu_allowed() -> bool:
    return os.environ.get("DENTAL_ALLOW_CPU", "0") == "1"


_CUDA_OK: Optional[bool] = None


def cuda_ok() -> bool:
    """True only if a CUDA device exists AND a tensor op really executes on it."""
    global _CUDA_OK
    if _CUDA_OK is None:
        import torch
        try:
            _CUDA_OK = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0
                            and (torch.ones(8, device="cuda") * 2).sum().item() == 16)
        except Exception:  # noqa: BLE001
            _CUDA_OK = False
    return _CUDA_OK


def require_cuda() -> str:
    """Stop immediately if PyTorch cannot see an NVIDIA GPU (no silent CPU fallback).
    Set environment variable DENTAL_ALLOW_CPU=1 to deliberately allow CPU (debug only)."""
    import torch
    if cuda_ok():
        name = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info(0)
        torch.backends.cudnn.benchmark = True
        print(f"[gpu] using CUDA:0 {name} | torch {torch.__version__} (CUDA {torch.version.cuda}) | "
              f"VRAM free {free / 2**30:.1f}/{total / 2**30:.1f} GB")
        return "cuda"
    if _cpu_allowed():
        print("[gpu][WARNING] CUDA not available -> running on CPU because DENTAL_ALLOW_CPU=1")
        return "cpu"
    raise SystemExit(
        "\n[gpu][ERROR] PyTorch cannot see a CUDA GPU, so training would run on the CPU (days instead of hours).\n"
        f"  torch version: {torch.__version__}  (a GPU build ends with '+cu128')\n"
        "  Fix: activate the project venv (.\\.venv\\Scripts\\Activate.ps1), then\n"
        "       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall\n"
        "  and update the NVIDIA driver if needed. (Set DENTAL_ALLOW_CPU=1 only for debugging.)")


def get_device(pref: Optional[str] = None) -> str:
    import torch
    if pref:
        if pref.startswith("cuda") and not cuda_ok():
            return require_cuda()
        if pref == "cpu" and not _cpu_allowed():
            raise SystemExit("[gpu][ERROR] --device cpu requested; set DENTAL_ALLOW_CPU=1 if you really want CPU.")
        return pref
    if cuda_ok():
        return "cuda"
    return require_cuda()


def count_params_m(module) -> float:
    return sum(p.numel() for p in module.parameters()) / 1e6


def _find_torch_module(obj, depth: int = 4):
    import torch.nn as nn
    if isinstance(obj, nn.Module):
        return obj
    if depth == 0 or obj is None:
        return None
    for attr in ("model", "net", "module", "_model"):
        sub = getattr(obj, attr, None)
        if sub is not None and sub is not obj:
            found = _find_torch_module(sub, depth - 1)
            if found is not None:
                return found
    return None


def measure_latency(fn: Callable[[np.ndarray], object], images: List[np.ndarray], warmup: int = 5,
                    runs: int = 50) -> float:
    """Mean end-to-end latency (ms/image, batch=1, incl. pre/post-processing)."""
    import torch
    if not images:
        return float("nan")
    for i in range(warmup):
        fn(images[i % len(images)])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(runs):
        fn(images[i % len(images)])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000.0


def append_csv(path: Path, row: dict) -> None:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"[log] appended results to {path}")


# --------------------------------------------------------------------------------------
# Detector wrappers (lazy imports so each library is only needed when used)
# --------------------------------------------------------------------------------------
class YoloDetector:
    """ultralytics YOLO26 / YOLO12 / YOLO11."""

    def __init__(self, weights: str, img_size: int = 1024, device: Optional[str] = None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.img_size = img_size
        self.device = get_device(device)
        self.model.to(self.device)  # keep the reference copy on the GPU too (inference copy follows `device=`)
        names = self.model.names  # {idx: "11", ...}
        self.map = {int(k): FDI_TO_IDX.get(int(v), int(k)) if str(v).isdigit() else int(k)
                    for k, v in names.items()}

    def predict(self, img_bgr: np.ndarray, conf: float = 0.001) -> Dets:
        r = self.model.predict(img_bgr, imgsz=self.img_size, conf=conf, iou=0.6, max_det=100,
                               device=self.device, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return Dets.empty()
        b = r.boxes.xyxy.cpu().numpy()
        s = r.boxes.conf.cpu().numpy()
        l = np.array([self.map[int(c)] for c in r.boxes.cls.cpu().numpy()], int)
        return Dets(b, s, l)

    def num_params_m(self) -> float:
        return count_params_m(self.model.model)


RFDETR_VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
                   "base": "RFDETRBase", "large": "RFDETRLarge"}


class RFDETRDetector:
    """Roboflow RF-DETR (DINOv2 backbone, NMS-free)."""

    def __init__(self, weights: str, variant: str = "medium", resolution: Optional[int] = None,
                 device: Optional[str] = None):
        import rfdetr
        import torch
        self.device = get_device(device)
        self.model = None
        loader = getattr(rfdetr, "RFDETR", None)
        if loader is not None and hasattr(loader, "from_checkpoint"):
            try:
                self.model = loader.from_checkpoint(str(weights))
            except Exception as e:  # noqa: BLE001
                print(f"[rfdetr] from_checkpoint failed ({e}); falling back to pretrain_weights")
        if self.model is None:
            cls = getattr(rfdetr, RFDETR_VARIANTS[variant])
            kw = {"pretrain_weights": str(weights), "device": self.device}
            if resolution:
                kw["resolution"] = int(resolution)
            try:
                self.model = cls(**kw)
            except TypeError:
                kw.pop("device")
                self.model = cls(**kw)
        # make sure the network really lives on the requested device
        mod = _find_torch_module(self.model)
        if mod is not None:
            on = {p.device.type for p in mod.parameters()}
            want = torch.device(self.device).type
            if on != {want}:
                print(f"[rfdetr] moving weights {on} -> {self.device}")
                mod.to(self.device)
                for holder in (self.model, getattr(self.model, "model", None)):
                    if holder is not None and hasattr(holder, "device"):
                        try:
                            holder.device = torch.device(self.device)
                        except Exception:  # noqa: BLE001
                            pass
        self._warned = False

    def predict(self, img_bgr: np.ndarray, conf: float = 0.001) -> Dets:
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        det = self.model.predict(pil, threshold=conf)
        if det is None or len(det) == 0:
            return Dets.empty()
        b = np.asarray(det.xyxy, np.float32)
        s = np.asarray(det.confidence, np.float32)
        names = None
        data = getattr(det, "data", None) or {}
        if "class_name" in data:
            names = data["class_name"]
        if names is not None:
            l = np.array([FDI_TO_IDX.get(int(n), -1) if str(n).isdigit() else -1 for n in names], int)
        else:
            # our COCO export uses contiguous ids 0..31 == class index
            l = np.asarray(det.class_id, int)
        valid = (l >= 0) & (l < NUM_FDI)
        if not valid.all() and not self._warned:
            print(f"[rfdetr][warn] {int((~valid).sum())} predictions with out-of-range class ids dropped")
            self._warned = True
        return Dets(b[valid], s[valid], l[valid])

    def num_params_m(self) -> float:
        m = _find_torch_module(self.model)
        return count_params_m(m) if m is not None else float("nan")


class DFineDetector:
    """D-FINE (HuggingFace transformers implementation)."""

    def __init__(self, weights_dir: Optional[str] = None, img_size: int = 640, device: Optional[str] = None,
                 model=None, processor=None):
        import torch
        from transformers import AutoImageProcessor, DFineForObjectDetection
        self.device = get_device(device)
        if model is None:
            processor = AutoImageProcessor.from_pretrained(weights_dir)
            model = DFineForObjectDetection.from_pretrained(weights_dir)
        self.processor = processor
        self.model = model.to(self.device).eval()
        self.img_size = img_size
        self.torch = torch
        id2label = self.model.config.id2label
        self.map = {int(k): FDI_TO_IDX.get(int(v), int(k)) if str(v).isdigit() else int(k)
                    for k, v in id2label.items()}

    def predict(self, img_bgr: np.ndarray, conf: float = 0.001) -> Dets:
        torch = self.torch
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        inputs = self.processor(images=rgb, return_tensors="pt",
                                size={"height": self.img_size, "width": self.img_size})
        with torch.no_grad():
            out = self.model(pixel_values=inputs["pixel_values"].to(self.device))
        res = self.processor.post_process_object_detection(
            out, target_sizes=torch.tensor([[H, W]], device=self.device), threshold=conf)[0]
        if len(res["scores"]) == 0:
            return Dets.empty()
        b = res["boxes"].float().cpu().numpy()
        s = res["scores"].float().cpu().numpy()
        l = np.array([self.map[int(c)] for c in res["labels"].cpu().numpy()], int)
        order = np.argsort(-s)[:100]
        return Dets(b[order], s[order], l[order])

    def num_params_m(self) -> float:
        return count_params_m(self.model)


def load_detector(model: str, weights: str, img_size: Optional[int] = None, variant: Optional[str] = None,
                  device: Optional[str] = None):
    model = model.lower()
    if model.startswith("yolo"):
        return YoloDetector(weights, img_size=img_size or 1024, device=device)
    if model == "rfdetr":
        return RFDETRDetector(weights, variant=variant or "medium", resolution=img_size, device=device)
    if model == "dfine":
        return DFineDetector(weights, img_size=img_size or 640, device=device)
    raise ValueError(f"Unknown detector {model}")


def load_anatomy() -> Optional[dict]:
    return load_json(ANATOMY_JSON) if ANATOMY_JSON.exists() else None


# --------------------------------------------------------------------------------------
# Stage-2 classifier loading (shared by 02b, 04)
# --------------------------------------------------------------------------------------
class ToothClassifier:
    def __init__(self, ckpt_path: str, device: Optional[str] = None):
        import timm
        import torch
        self.torch = torch
        self.device = get_device(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.classes = ck["classes"]
        self.img_size = ck["img_size"]
        self.mean = np.array(ck["mean"], np.float32).reshape(1, 1, 3)
        self.std = np.array(ck["std"], np.float32).reshape(1, 1, 3)
        kw = dict(ck.get("create_kwargs", {}))
        self.model = timm.create_model(ck["timm_name"], pretrained=False, num_classes=len(self.classes), **kw)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()
        self.pad_ratio = ck.get("pad_ratio", 0.12)
        self.crop_size = ck.get("crop_size", 384)

    def preprocess(self, crops_bgr: List[np.ndarray]):
        arr = []
        for c in crops_bgr:
            rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            x = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
            arr.append(x.transpose(2, 0, 1))
        return self.torch.from_numpy(np.stack(arr))

    def predict_proba(self, crops_bgr: List[np.ndarray], batch: int = 32) -> np.ndarray:
        torch = self.torch
        if not crops_bgr:
            return np.zeros((0, len(self.classes)), np.float32)
        out = []
        for i in range(0, len(crops_bgr), batch):
            x = self.preprocess(crops_bgr[i:i + batch]).to(self.device)
            with torch.no_grad(), torch.autocast(device_type="cuda", enabled=self.device.startswith("cuda")):
                out.append(torch.softmax(self.model(x).float(), 1).cpu().numpy())
        return np.concatenate(out)

    def num_params_m(self) -> float:
        return count_params_m(self.model)
