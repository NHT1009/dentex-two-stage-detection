"""
predict.py — Test thủ công pipeline 2 giai đoạn trên một hoặc nhiều ảnh X-quang.

  python predict.py anh.png
  python predict.py anh1.png anh2.png --det_model yolo26 --cls_model convnextv2 --det_conf 0.4

Mặc định dùng model tốt nhất theo val (giống 04). Ảnh kết quả lưu ở predict_out/.
Nếu ảnh có trong tập chẩn đoán DENTEX thì nhãn thật được vẽ bằng khung xanh lá.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from dental_utils import (DISEASE_GT_JSON, FDI_CLASSES, RESULTS, ROOT, ToothClassifier, fdi_postprocess,
                          letterbox_crop, load_anatomy, load_detector, load_json, read_image, require_cuda)

ev = importlib.import_module("04_evaluate_end2end")


def pick(csv: Path, metric: str, name: str | None):
    df = ev.latest_per_model(csv)
    if name:
        df = df[df["model"] == name]
    if df.empty:
        raise SystemExit(f"Không tìm thấy model '{name}' trong {csv}")
    return df.sort_values(metric, ascending=False).iloc[0]


def ground_truth() -> dict:
    """{đường dẫn ảnh: (split, danh sách răng bệnh)}"""
    if not DISEASE_GT_JSON.exists():
        return {}
    return {Path(i["path"]).resolve(): (split, i["teeth"])
            for split, items in load_json(DISEASE_GT_JSON)["splits"].items() for i in items}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--det_model", default=None, help="yolo26 | rfdetr | dfine")
    ap.add_argument("--cls_model", default=None, help="convnextv2 | swinv2 | caformer")
    ap.add_argument("--det_conf", type=float, default=0.25)
    ap.add_argument("--out", default=str(ROOT / "predict_out"))
    args = ap.parse_args()
    require_cuda()

    d_row = pick(RESULTS / "stage1_benchmark.csv", "mAP50_95", args.det_model)
    c_row = pick(RESULTS / "stage2_benchmark.csv", "Macro_F1", args.cls_model)
    print(f"[model] Stage 1 = {d_row['model']} | Stage 2 = {c_row['model']}")
    det = load_detector(d_row["model"], d_row["weights"], variant=d_row["variant"],
                        img_size=None if pd.isna(d_row["img_size"]) else int(d_row["img_size"]))
    clf = ToothClassifier(c_row["weights"])
    anatomy, gt = load_anatomy(), ground_truth()

    for path in map(Path, args.images):
        img = read_image(path)
        d = fdi_postprocess(det.predict(img, conf=0.05), anatomy)
        d = d.subset(np.flatnonzero(d.scores >= args.det_conf))
        probs = clf.predict_proba([letterbox_crop(img, b, clf.pad_ratio, clf.crop_size) for b in d.boxes])
        preds = []
        for b, s, l, p in zip(d.boxes, d.scores, d.labels, probs):
            k = int(p.argmax())
            preds.append({"bbox": b, "fdi": FDI_CLASSES[int(l)], "det_score": float(s),
                          "label": clf.classes[k], "cls_prob": float(p[k])})

        split, teeth = gt.get(path.resolve(), (None, []))
        print(f"\n=== {path.name}: {len(preds)} răng" + (f" (thuộc tập {split})" if split else ""))
        print(f"{'FDI':<5}{'det':>6}  {'chẩn đoán':<19}{'p':>5}")
        for r in sorted(preds, key=lambda r: str(r["fdi"])):
            print(f"{r['fdi']!s:<5}{r['det_score']:>6.2f}  {r['label']:<19}{r['cls_prob']:>5.2f}")
        if teeth:
            print("Nhãn thật:", ", ".join(f"{t['fdi']}={'/'.join(t['labels'])}"
                                        for t in sorted(teeth, key=lambda t: str(t["fdi"]))))
        out = Path(args.out) / f"{path.stem}_{d_row['model']}_{c_row['model']}.jpg"
        ev.draw(img, teeth, preds, out)
        print(f"Ảnh kết quả: {out}")


if __name__ == "__main__":
    main()
