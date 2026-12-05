"""
02_train_stage1.py — Stage 1: tooth localisation + FDI numbering (32 classes).

Three architectural paradigms, one CLI:
  --model yolo26  : Ultralytics YOLO26 (NMS-free end-to-end CNN, small-object friendly). Use
                    --variant yolo12s.pt / yolo11s.pt if your ultralytics version lacks YOLO26.
  --model rfdetr  : Roboflow RF-DETR (DINOv2 ViT backbone, deformable DETR decoder, NMS-free).
  --model dfine   : D-FINE (HF transformers; HGNetv2 + fine-grained distribution refinement).

IMPORTANT: horizontal flipping is DISABLED for every model. Flipping a panoramic swaps the
patient's left/right side, i.e. it would silently turn tooth 16 into tooth 26 (label corruption).

After training, the best checkpoint is evaluated on the VALIDATION split with one shared
evaluator (pycocotools mAP + greedy P/R at conf 0.25, IoU 0.5) so the three models are compared
under identical protocol, and a row is appended to results/stage1_benchmark.csv.

Examples (6 GB GPU defaults):
  python 02_train_stage1.py --model yolo26 --epochs 150 --batch_size 4 --img_size 1024
  python 02_train_stage1.py --model rfdetr --variant medium --epochs 60 --batch_size 2 --grad_accum 8
  python 02_train_stage1.py --model dfine --variant ustc-community/dfine-small-coco --epochs 60 --batch_size 2
"""
from __future__ import annotations

import argparse
import math
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from dental_utils import (COCO_SPLIT_DIR, FDI_NAMES, RESULTS, RUNS, STAGE1_COCO, STAGE1_YOLO, DFineDetector,
                          append_csv, evaluate_detector, get_device, load_detector, load_json, measure_latency,
                          read_image, require_cuda, save_json)

DEFAULT_VARIANT = {"yolo26": "yolo26s.pt", "yolo12": "yolo12s.pt", "rfdetr": "medium",
                   "dfine": "ustc-community/dfine-small-coco"}
DEFAULT_IMG = {"yolo26": 1024, "yolo12": 1024, "rfdetr": None, "dfine": 640}


# ======================================================================================
# YOLO
# ======================================================================================
def train_yolo(args) -> Path:
    from ultralytics import YOLO
    model = YOLO(args.variant)
    model.train(
        data=str(STAGE1_YOLO / "data.yaml"), epochs=args.epochs, imgsz=args.img_size, batch=args.batch_size,
        device=0 if get_device(args.device).startswith("cuda") else "cpu",
        workers=args.workers, project=str(RUNS / "stage1"), name=args.name, exist_ok=True,
        patience=args.patience, seed=args.seed, cos_lr=True, amp=True, plots=True,
        optimizer="AdamW", lr0=args.lr if args.lr else 1e-3,
        # ---- medically safe augmentation: NO flips (FDI side would be corrupted) ----
        fliplr=0.0, flipud=0.0, mosaic=args.mosaic, mixup=0.0, copy_paste=0.0,
        degrees=3.0, translate=0.05, scale=0.2, shear=0.0, perspective=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, close_mosaic=10,
    )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        best = save_dir / "weights" / "last.pt"
    return best


# ======================================================================================
# RF-DETR
# ======================================================================================
def _patch_rfdetr_flip():
    """Fallback for old rfdetr versions without `aug_config`: neutralise RandomHorizontalFlip."""
    import importlib
    patched = 0
    for mod_name in ("rfdetr.datasets.transforms", "rfdetr.datasets.coco", "rfdetr.datasets.augmentations"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:  # noqa: BLE001
            continue
        for attr in dir(mod):
            if "HorizontalFlip" in attr:
                cls = getattr(mod, attr)
                if isinstance(cls, type):
                    cls.__call__ = lambda self, img, target=None, *a, **k: (img, target)
                    patched += 1
    print(f"[rfdetr] horizontal flip monkey-patched in {patched} class(es)")
    if patched == 0:
        print("[rfdetr][WARNING] could not disable horizontal flip -> upgrade rfdetr (>=1.4) for aug_config")


def train_rfdetr(args) -> Path:
    import rfdetr
    from dental_utils import RFDETR_VARIANTS
    cls = getattr(rfdetr, RFDETR_VARIANTS[args.variant])
    out_dir = RUNS / "stage1" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    kw = dict(dataset_dir=str(STAGE1_COCO), epochs=args.epochs, batch_size=args.batch_size,
              grad_accum_steps=args.grad_accum, lr=args.lr if args.lr else 1e-4, output_dir=str(out_dir),
              aug_config={},  # {} = no horizontal flip (keeps resize/normalise)
              early_stopping=True, early_stopping_patience=args.patience, num_workers=args.workers,
              seed=args.seed, lr_scheduler="cosine", warmup_epochs=1.0, device=get_device(args.device))
    ctor_kw = {}
    if args.img_size:
        ctor_kw["resolution"] = int(math.ceil(args.img_size / 32) * 32)
        print(f"[rfdetr] resolution -> {ctor_kw['resolution']} (multiple of 32)")
    if args.grad_ckpt:
        ctor_kw["gradient_checkpointing"] = True
    try:
        model = cls(**ctor_kw)
    except TypeError:
        ctor_kw.pop("gradient_checkpointing", None)
        model = cls(**ctor_kw)
    optional = ["aug_config", "early_stopping", "early_stopping_patience", "num_workers", "seed",
                "lr_scheduler", "warmup_epochs", "device"]
    while True:
        try:
            if "aug_config" not in kw:
                _patch_rfdetr_flip()
            model.train(**kw)
            break
        except (TypeError, ValueError, Exception) as e:  # noqa: BLE001
            msg = str(e)
            is_kwarg_error = isinstance(e, TypeError) or re.search(
                r"unexpected keyword|extra (inputs|fields)|not permitted|unknown (field|argument)", msg, re.I)
            bad = [k for k in optional if k in kw and re.search(rf"['\"\s]{k}['\"\s]", f" {msg} ")]
            if not is_kwarg_error:
                bad = []
            if not bad:
                raise
            print(f"[rfdetr] this rfdetr version does not accept {bad}; retrying without")
            for k in bad:
                kw.pop(k)
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth",
                 "checkpoint.pth"):
        if (out_dir / name).exists():
            return out_dir / name
    cands = sorted(out_dir.glob("*best*.pth")) or sorted(out_dir.glob("*.pth"))
    if not cands:
        raise FileNotFoundError(f"No RF-DETR checkpoint in {out_dir}")
    return cands[0]


# ======================================================================================
# D-FINE (custom PyTorch loop around HF transformers)
# ======================================================================================
class CocoDetDataset:
    def __init__(self, split: str, processor, img_size: int, train: bool):
        import albumentations as A
        self.dir = STAGE1_COCO / COCO_SPLIT_DIR[split]
        d = load_json(self.dir / "_annotations.coco.json")
        self.images = d["images"]
        self.anns = {}
        for a in d["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.processor = processor
        self.img_size = img_size
        bp = A.BboxParams(format="coco", label_fields=["category_ids"], min_visibility=0.4)
        if train:
            self.tf = A.Compose([
                A.LongestMaxSize(max_size=int(img_size * 1.25)),
                A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05), rotate=(-4, 4), p=0.7),
                A.CLAHE(clip_limit=2.0, p=0.3),
                A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
                A.RandomGamma(p=0.3),
            ], bbox_params=bp)
        else:
            self.tf = A.Compose([A.LongestMaxSize(max_size=int(img_size * 1.25))], bbox_params=bp)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        import cv2
        im = self.images[i]
        img = cv2.cvtColor(read_image(self.dir / im["file_name"]), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        boxes, cats = [], []
        for a in self.anns.get(im["id"], []):
            x, y, w, h = a["bbox"]
            x, y = max(0.0, x), max(0.0, y)
            w, h = min(w, W - x), min(h, H - y)
            if w > 1 and h > 1:
                boxes.append([x, y, w, h])
                cats.append(a["category_id"])
        out = self.tf(image=img, bboxes=boxes, category_ids=cats)
        anns = [{"bbox": list(map(float, b)), "category_id": int(c), "area": float(b[2] * b[3]), "iscrowd": 0}
                for b, c in zip(out["bboxes"], out["category_ids"])]
        enc = self.processor(images=out["image"], annotations={"image_id": int(im["id"]), "annotations": anns},
                             return_tensors="pt", size={"height": self.img_size, "width": self.img_size})
        return enc["pixel_values"][0], enc["labels"][0]


def _collate(batch):
    import torch
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def train_dfine(args) -> Path:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, DFineForObjectDetection

    device = get_device(args.device)
    out_dir = RUNS / "stage1" / args.name
    best_dir = out_dir / "best"
    out_dir.mkdir(parents=True, exist_ok=True)
    id2label = {i: n for i, n in enumerate(FDI_NAMES)}
    label2id = {n: i for i, n in id2label.items()}
    processor = AutoImageProcessor.from_pretrained(args.variant)
    model = DFineForObjectDetection.from_pretrained(args.variant, id2label=id2label, label2id=label2id,
                                                    ignore_mismatched_sizes=True).to(device)
    tr = CocoDetDataset("train", processor, args.img_size, train=True)
    dl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    collate_fn=_collate, pin_memory=True, persistent_workers=args.workers > 0, drop_last=True)
    lr = args.lr if args.lr else 2e-4
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    others = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": backbone, "lr": lr * 0.1}, {"params": others, "lr": lr}],
                            weight_decay=1e-4)
    steps_per_epoch = max(1, len(dl) // args.grad_accum)
    total = args.epochs * steps_per_epoch
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    best_map, bad_epochs, step = -1.0, 0, 0
    val_json = STAGE1_COCO / "valid" / "_annotations.coco.json"
    for epoch in range(args.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for it, (pv, labels) in enumerate(dl):
            pv = pv.to(device, non_blocking=True)
            labels = [{k: v.to(device) for k, v in l.items()} for l in labels]
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=device == "cuda"):
                out = model(pixel_values=pv, labels=labels)
                loss = out.loss / args.grad_accum
            if not torch.isfinite(loss):
                print("[dfine][warn] non-finite loss, skipping batch")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            if (it + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
            run_loss += loss.item() * args.grad_accum
        print(f"[dfine] epoch {epoch + 1}/{args.epochs} loss {run_loss / max(len(dl), 1):.4f} "
              f"({time.time() - t0:.0f}s)")
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            model.eval()
            det = DFineDetector(model=model, processor=processor, img_size=args.img_size, device=device)
            m = evaluate_detector(det, val_json, val_json.parent, conf=0.001, progress=False)
            print(f"[dfine]   val mAP50 {m['mAP50']:.4f} mAP50:95 {m['mAP50_95']:.4f}")
            if m["mAP50_95"] > best_map:
                best_map, bad_epochs = m["mAP50_95"], 0
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
                save_json({"epoch": epoch + 1, **m, "img_size": args.img_size}, best_dir / "best_metrics.json")
            else:
                bad_epochs += args.eval_every
                if bad_epochs >= args.patience:
                    print(f"[dfine] early stopping (no improvement for {bad_epochs} epochs)")
                    break
    return best_dir


# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["yolo26", "yolo12", "rfdetr", "dfine"])
    ap.add_argument("--variant", default=None,
                    help="yolo: weights file (yolo26n/s/m.pt); rfdetr: nano|small|medium|base|large; "
                         "dfine: HF hub id (ustc-community/dfine-small-coco, -medium-coco, ...)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None, help="gradient accumulation (rfdetr, dfine)")
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=2, help="(dfine) validate every N epochs")
    ap.add_argument("--mosaic", type=float, default=0.0,
                    help="(yolo) mosaic prob. 0 keeps the whole panoramic context (midline) intact")
    ap.add_argument("--grad_ckpt", action="store_true", help="(rfdetr) gradient checkpointing to save VRAM")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None, help="run name (default = model name)")
    ap.add_argument("--eval_only", action="store_true", help="skip training, evaluate --weights")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    args.variant = args.variant or DEFAULT_VARIANT[args.model]
    args.img_size = args.img_size or DEFAULT_IMG[args.model]
    defaults = {"yolo26": (150, 4, 1, 30), "yolo12": (150, 4, 1, 30), "rfdetr": (60, 2, 8, 12),
                "dfine": (60, 2, 4, 12)}[args.model]
    args.epochs = args.epochs or defaults[0]
    args.batch_size = args.batch_size or defaults[1]
    args.grad_accum = args.grad_accum or defaults[2]
    args.patience = args.patience or defaults[3]
    args.name = args.name or args.model

    require_cuda()
    if not (STAGE1_COCO / "train" / "_annotations.coco.json").exists():
        raise SystemExit("Stage-1 data missing. Run 01_prepare_data.py first.")
    print(f"[stage1] model={args.model} variant={args.variant} epochs={args.epochs} batch={args.batch_size} "
          f"img_size={args.img_size} device={get_device(args.device)}")

    t_start = time.time()
    if args.eval_only:
        weights = Path(args.weights)
    elif args.model.startswith("yolo"):
        weights = train_yolo(args)
    elif args.model == "rfdetr":
        weights = train_rfdetr(args)
    else:
        weights = train_dfine(args)
    train_min = (time.time() - t_start) / 60
    print(f"[stage1] best weights: {weights}")

    # ---------------- unified validation ----------------
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    det = load_detector(args.model, str(weights), img_size=args.img_size, variant=args.variant, device=args.device)
    val_json = STAGE1_COCO / "valid" / "_annotations.coco.json"
    m = evaluate_detector(det, val_json, val_json.parent, conf=0.001)
    imgs = [read_image(val_json.parent / im["file_name"]) for im in load_json(val_json)["images"][:20]]
    lat = measure_latency(lambda x: det.predict(x, conf=0.25), imgs, warmup=5, runs=min(50, 5 * len(imgs)))
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model": args.model,
           "variant": args.variant, "weights": str(weights), "img_size": args.img_size, "epochs": args.epochs,
           "batch_size": args.batch_size, "split": "val",
           "mAP50": round(m["mAP50"], 4), "mAP50_95": round(m["mAP50_95"], 4),
           "Precision": round(m["precision"], 4), "Recall": round(m["recall"], 4), "F1": round(m["f1"], 4),
           "Params_M": round(det.num_params_m(), 2), "Latency_ms": round(lat, 1),
           "train_minutes": round(train_min, 1),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    print("\n" + "\n".join(f"  {k:>12}: {v}" for k, v in row.items()))
    append_csv(RESULTS / "stage1_benchmark.csv", row)


if __name__ == "__main__":
    main()
