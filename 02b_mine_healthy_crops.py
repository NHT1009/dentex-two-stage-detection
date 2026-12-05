"""
02b_mine_healthy_crops.py — Create the 'Healthy' class for Stage 2 using the trained Stage-1 detector.

Why: in DENTEX's diagnosis subset ONLY abnormal teeth (caries, deep caries, periapical lesion,
impacted) are annotated. Every other tooth in those radiographs is, by the annotation protocol,
free of these four findings. We run the best Stage-1 detector on the diagnosis images, apply the
anatomical FDI post-processing, and keep confident tooth boxes that do NOT overlap any annotated
abnormal tooth -> 'Healthy' ROI crops (same padding/letterbox as 01). Split membership is inherited
from the source image, so the patient-level split is preserved.

  python 02b_mine_healthy_crops.py                       # uses best row of results/stage1_benchmark.csv
  python 02b_mine_healthy_crops.py --model yolo26 --weights runs/stage1/yolo26/weights/best.pt
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from dental_utils import (require_cuda, DATA_STAGE2, DISEASE_GT_JSON, FDI_CLASSES, RESULTS, ROOT, STAGE2_CLASSES,
                          fdi_postprocess, iou_matrix, letterbox_crop, load_anatomy, load_detector, load_json,
                          read_image, write_image)


def best_stage1_row(csv: Path, model: str | None = None):
    df = pd.read_csv(csv)
    df = df[df["split"] == "val"]
    if model:
        df = df[df["model"] == model]
    if df.empty:
        raise SystemExit(f"No Stage-1 results in {csv}. Train Stage 1 first (02_train_stage1.py).")
    return df.sort_values("mAP50_95", ascending=False).iloc[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--conf", type=float, default=0.5, help="min detector confidence for a healthy crop")
    ap.add_argument("--max_iou", type=float, default=0.2, help="max IoU with any annotated abnormal tooth")
    ap.add_argument("--max_per_image", type=int, default=10,
                    help="cap healthy crops per TRAIN/VAL image (limits imbalance); test keeps all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    require_cuda()

    if args.weights is None:
        row = best_stage1_row(RESULTS / "stage1_benchmark.csv", args.model)
        args.model, args.weights = row["model"], row["weights"]
        args.variant = args.variant or row["variant"]
        args.img_size = args.img_size or (int(row["img_size"]) if not pd.isna(row["img_size"]) else None)
        print(f"[mine] using best Stage-1 model: {args.model} ({args.weights}), val mAP50:95={row['mAP50_95']}")
    det = load_detector(args.model, args.weights, img_size=args.img_size, variant=args.variant, device=args.device)
    anatomy = load_anatomy()
    gt = load_json(DISEASE_GT_JSON)
    pad, crop_size = gt["pad_ratio"], gt["crop_size"]
    rng = np.random.default_rng(args.seed)

    for split, items in gt["splits"].items():
        csv = DATA_STAGE2 / f"{split}.csv"
        df = pd.read_csv(csv)
        df = df[df["source"] != "mined_healthy"]  # idempotent re-runs
        out_dir = DATA_STAGE2 / "crops" / split / "Healthy"
        if out_dir.exists():
            for f in out_dir.glob("*.png"):
                f.unlink()
        new_rows = []
        for item in tqdm(items, desc=f"mine {split}"):
            img = read_image(item["path"])
            d = fdi_postprocess(det.predict(img, conf=args.conf), anatomy)
            if len(d) == 0:
                continue
            gtb = np.array([t["bbox"] for t in item["teeth"]]).reshape(-1, 4)
            ious = iou_matrix(d.boxes, gtb).max(1) if len(gtb) else np.zeros(len(d))
            diseased_fdi = {t["fdi"] for t in item["teeth"]}
            cand = [i for i in range(len(d)) if ious[i] <= args.max_iou
                    and FDI_CLASSES[d.labels[i]] not in diseased_fdi]
            if split != "test" and len(cand) > args.max_per_image:
                cand = list(rng.choice(cand, args.max_per_image, replace=False))
            for i in cand:
                fdi = FDI_CLASSES[d.labels[i]]
                out = out_dir / f"{item['uid']}_{fdi}_h.png"
                write_image(out, letterbox_crop(img, d.boxes[i], pad, crop_size))
                new_rows.append({"path": str(out.relative_to(ROOT)), "label": "Healthy",
                                 "label_idx": STAGE2_CLASSES.index("Healthy"), "fdi": fdi,
                                 "image_uid": item["uid"], "source": "mined_healthy", "all_labels": "Healthy"})
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df.to_csv(csv, index=False)
        c = Counter(df[df["source"] != "gt_jitter"]["label"])
        print(f"[mine] {split}: +{len(new_rows)} healthy crops -> class counts {dict(c)}")
    print("[done] Stage-2 dataset now has 5 classes:", STAGE2_CLASSES)


if __name__ == "__main__":
    main()
