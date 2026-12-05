"""
04_evaluate_end2end.py — Final evaluation on the untouched TEST split + report figures.

A) Stage-1 test benchmark for EVERY trained detector (raw vs. + anatomical FDI post-processing)
     -> results/stage1_test.csv
B) Stage-2 test benchmark for EVERY trained classifier on GT test crops (isolated classification)
     -> results/stage2_test.csv, results/stage2_confusion_test_<model>.png
C) End-to-end pipeline on full TEST radiographs of the diagnosis subset:
     best detector (by val mAP50:95) -> FDI post-processing -> ROI crop -> best classifier (by val Macro-F1)
     Metrics per disease: AP50, AP50:95 (score = det_conf x p(disease)), Precision/Recall/F1 at the
     operating point, FDI-strict recall (box + disease + tooth number all correct) and enumeration
     accuracy of matched abnormal teeth.
     -> results/end2end_report.csv, results/end2end_predictions.csv, results/vis/*.jpg
D) results/comparison_charts.png (300 dpi, 2x2 panel) + individual panels in results/charts/

  python 04_evaluate_end2end.py
  python 04_evaluate_end2end.py --det_model yolo26 --cls_model convnextv2 --n_vis 20
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from dental_utils import (require_cuda, DATA_STAGE2, DISEASE_CLASSES, DISEASE_GT_JSON, FDI_CLASSES, RESULTS, ROOT,
                          STAGE1_COCO, STAGE2_CLASSES, ToothClassifier, coco_map, evaluate_detector,
                          fdi_postprocess, iou_matrix, letterbox_crop, load_anatomy, load_detector, load_json,
                          read_image, write_image, xyxy_to_xywh)


def latest_per_model(csv: Path) -> pd.DataFrame:
    if not csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv)
    df = df[df["split"] == "val"]
    return df.groupby("model", as_index=False).tail(1).reset_index(drop=True)


# ======================================================================================
def stage1_test(s1: pd.DataFrame, anatomy, device) -> pd.DataFrame:
    test_json = STAGE1_COCO / "test" / "_annotations.coco.json"
    rows = []
    for _, r in s1.iterrows():
        print(f"\n[A] Stage-1 test: {r['model']}")
        det = load_detector(r["model"], r["weights"], img_size=None if pd.isna(r["img_size"]) else int(r["img_size"]),
                            variant=r["variant"], device=device)
        for pp in (False, True):
            m = evaluate_detector(det, test_json, test_json.parent, conf=0.001, postprocess=pp, anatomy=anatomy)
            rows.append({"model": r["model"], "variant": r["variant"], "fdi_postprocess": pp,
                         "mAP50": round(m["mAP50"], 4), "mAP50_95": round(m["mAP50_95"], 4),
                         "Precision": round(m["precision"], 4), "Recall": round(m["recall"], 4),
                         "F1": round(m["f1"], 4), "Params_M": r["Params_M"], "Latency_ms": r["Latency_ms"]})
            print(f"    post-process={pp}: mAP50 {m['mAP50']:.4f} mAP50:95 {m['mAP50_95']:.4f} "
                  f"P {m['precision']:.4f} R {m['recall']:.4f}")
        del det
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "stage1_test.csv", index=False)
    return df


def stage2_test(s2: pd.DataFrame, device) -> pd.DataFrame:
    import importlib
    s2mod = importlib.import_module("03_train_stage2")
    te = pd.read_csv(DATA_STAGE2 / "test.csv")
    te = te[te["source"] != "gt_jitter"]
    rows = []
    for _, r in s2.iterrows():
        print(f"\n[B] Stage-2 test: {r['model']}")
        clf = ToothClassifier(r["weights"], device=device)
        probs = []
        paths = [str(ROOT / p) for p in te["path"]]
        for i in tqdm(range(0, len(paths), 64), leave=False):
            probs.append(clf.predict_proba([read_image(p) for p in paths[i:i + 64]]))
        probs = np.concatenate(probs) if probs else np.zeros((0, len(STAGE2_CLASSES)))
        y = te["label_idx"].to_numpy()
        m = s2mod.compute_metrics(y, probs, len(STAGE2_CLASSES))
        s2mod.save_confusion(y, probs, STAGE2_CLASSES, RESULTS / f"stage2_confusion_test_{r['model']}.png",
                             f"{r['model']} — test")
        rows.append({"model": r["model"], "timm_name": r["timm_name"], "Accuracy": round(m["accuracy"], 4),
                     "Macro_F1": round(m["macro_f1"], 4), "Weighted_F1": round(m["weighted_f1"], 4),
                     "Macro_AUC": round(m["macro_auc"], 4), "Params_M": r["Params_M"], "Latency_ms": r["Latency_ms"]})
        print("    " + ", ".join(f"{k} {v}" for k, v in rows[-1].items() if k not in ("model", "timm_name")))
        del clf
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "stage2_test.csv", index=False)
    return df


# ======================================================================================
COLORS = {"Healthy": (160, 160, 160), "Caries": (0, 200, 255), "Deep Caries": (0, 90, 255),
          "Periapical Lesion": (255, 0, 200), "Impacted": (255, 200, 0)}


def draw(img, gt_teeth, preds, out_path):
    vis = img.copy()
    th = max(2, img.shape[1] // 900)
    fs = max(0.5, img.shape[1] / 3000)
    for t in gt_teeth:
        x1, y1, x2, y2 = map(int, t["bbox"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), th + 1)
        cv2.putText(vis, f"GT {t['fdi']}:{'/'.join(t['labels'])}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 0), th)
    for p in preds:
        x1, y1, x2, y2 = map(int, p["bbox"])
        c = COLORS.get(p["label"], (255, 255, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, th if p["label"] != "Healthy" else 1)
        if p["label"] != "Healthy":
            cv2.putText(vis, f"{p['fdi']}:{p['label']} {p['cls_prob']:.2f}", (x1, y2 + int(25 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, c, th)
        else:
            cv2.putText(vis, str(p["fdi"]), (x1 + 3, y1 + int(25 * fs)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, c, 1)
    cv2.putText(vis, "green = ground truth | coloured = prediction (FDI:diagnosis p)", (20, int(50 * fs)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    write_image(out_path, vis)


def end2end(det_row, cls_row, anatomy, device, args) -> pd.DataFrame:
    gt = load_json(DISEASE_GT_JSON)
    items = gt["splits"]["test"]
    det = load_detector(det_row["model"], det_row["weights"],
                        img_size=None if pd.isna(det_row["img_size"]) else int(det_row["img_size"]),
                        variant=det_row["variant"], device=device)
    clf = ToothClassifier(cls_row["weights"], device=device)
    assert list(clf.classes) == STAGE2_CLASSES, f"classifier classes {clf.classes} != {STAGE2_CLASSES}"
    dis_ids = {c: i for i, c in enumerate(DISEASE_CLASSES)}

    coco_gt = {"images": [], "annotations": [], "categories": [{"id": i, "name": c} for c, i in dis_ids.items()]}
    coco_pred, pred_rows = [], []
    per = {c: {"tp": 0, "fp": 0, "fn": 0, "tp_strict": 0} for c in DISEASE_CLASSES}
    enum_correct = enum_total = 0
    vis_dir = RESULTS / "vis"
    ann_id = 1
    for img_id, item in enumerate(tqdm(items, desc="[C] end-to-end"), start=1):
        img = read_image(item["path"])
        H, W = img.shape[:2]
        coco_gt["images"].append({"id": img_id, "file_name": Path(item["path"]).name, "width": W, "height": H})
        gt_pairs = []  # (box, disease, fdi)
        for t in item["teeth"]:
            for lab in t["labels"]:
                b = t["bbox"]
                coco_gt["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": dis_ids[lab],
                                               "bbox": xyxy_to_xywh(b), "area": (b[2] - b[0]) * (b[3] - b[1]),
                                               "iscrowd": 0})
                ann_id += 1
                gt_pairs.append((b, lab, t["fdi"]))

        d = det.predict(img, conf=args.det_conf_map)
        if not args.no_postprocess:
            d = fdi_postprocess(d, anatomy)
        crops = [letterbox_crop(img, b, clf.pad_ratio, clf.crop_size) for b in d.boxes]
        probs = clf.predict_proba(crops)
        preds = []
        for b, s, l, p in zip(d.boxes, d.scores, d.labels, probs):
            fdi = FDI_CLASSES[int(l)]
            for c, ci in dis_ids.items():  # ranking-based AP: every tooth votes for every disease
                coco_pred.append({"image_id": img_id, "category_id": ci, "bbox": xyxy_to_xywh(b),
                                  "score": float(s) * float(p[STAGE2_CLASSES.index(c)])})
            k = int(p.argmax())
            rec = {"image": Path(item["path"]).name, "bbox": [float(v) for v in b], "fdi": fdi,
                   "det_score": float(s), "label": STAGE2_CLASSES[k], "cls_prob": float(p[k]),
                   **{f"p_{c}": float(p[i]) for i, c in enumerate(STAGE2_CLASSES)}}
            pred_rows.append(rec)
            if s >= args.det_conf:
                preds.append(rec)

        # operating-point matching per disease (IoU >= 0.5)
        for c in DISEASE_CLASSES:
            g = [(b, f) for b, lab, f in gt_pairs if lab == c]
            pp = sorted([p for p in preds if p["label"] == c], key=lambda x: -x["det_score"] * x["cls_prob"])
            matched = [False] * len(g)
            gb = np.array([x[0] for x in g]).reshape(-1, 4)
            for p in pp:
                ious = iou_matrix([p["bbox"]], gb)[0] if len(gb) else np.zeros(0)
                j = next((j for j in np.argsort(-ious) if ious[j] >= 0.5 and not matched[j]), None)
                if j is None:
                    per[c]["fp"] += 1
                else:
                    matched[j] = True
                    per[c]["tp"] += 1
                    per[c]["tp_strict"] += int(p["fdi"] == g[j][1])
            per[c]["fn"] += matched.count(False)

        # enumeration accuracy of abnormal teeth (any confident detection, IoU >= 0.5)
        if preds:
            pb = np.array([p["bbox"] for p in preds])
            for t in item["teeth"]:
                ious = iou_matrix([t["bbox"]], pb)[0]
                j = int(ious.argmax())
                if ious[j] >= 0.5:
                    enum_total += 1
                    enum_correct += int(preds[j]["fdi"] == t["fdi"])
        if img_id <= args.n_vis:
            draw(img, item["teeth"], preds, vis_dir / f"{Path(item['path']).stem}_e2e.jpg")

    # ---- metrics ----
    rows = []
    for c, ci in dis_ids.items():
        m = coco_map(coco_gt, coco_pred, cat_ids=[ci])
        tp, fp, fn, tps = per[c]["tp"], per[c]["fp"], per[c]["fn"], per[c]["tp_strict"]
        P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append({"class": c, "n_gt": tp + fn, "AP50": m["mAP50"], "AP50_95": m["mAP50_95"],
                     "Precision": P, "Recall": R, "F1": 2 * P * R / max(P + R, 1e-9),
                     "Recall_FDI_strict": tps / max(tp + fn, 1)})
    df = pd.DataFrame(rows)
    allm = coco_map(coco_gt, coco_pred)
    mean_row = {"class": "MEAN (macro)", "n_gt": int(df["n_gt"].sum()), "AP50": allm["mAP50"],
                "AP50_95": allm["mAP50_95"], "Precision": df["Precision"].mean(), "Recall": df["Recall"].mean(),
                "F1": df["F1"].mean(), "Recall_FDI_strict": df["Recall_FDI_strict"].mean()}
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    df["Enumeration_Acc_abnormal_teeth"] = enum_correct / max(enum_total, 1)
    df["stage1_model"] = det_row["model"]
    df["stage2_model"] = cls_row["model"]
    df["fdi_postprocess"] = not args.no_postprocess
    df = df.round(4)
    df.to_csv(RESULTS / "end2end_report.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(RESULTS / "end2end_predictions.csv", index=False)
    print("\n[C] End-to-end test report\n" + df.to_string(index=False))
    return df


# ======================================================================================
def charts(s1_val, s1_test, s2_val, s2_test, e2e):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    pal = ["#2f6db3", "#e07b39", "#3a9e6f", "#8e5bb5", "#c94c4c", "#7f7f7f"]
    (RESULTS / "charts").mkdir(parents=True, exist_ok=True)

    def grouped(ax, df, metrics, title, ylabel="score"):
        if df is None or df.empty:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            return
        models = df["model"].tolist()
        x = np.arange(len(metrics))
        w = 0.8 / len(models)
        for i, mdl in enumerate(models):
            vals = [float(df.iloc[i][m]) for m in metrics]
            bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, label=mdl, color=pal[i % len(pal)])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{v:.3f}", ha="center",
                        va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x, [m.replace("_", " ") for m in metrics])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=len(models))

    s1 = s1_test[s1_test["fdi_postprocess"]] if s1_test is not None and not s1_test.empty else s1_val
    panels = [
        ("stage1", s1, ["mAP50", "mAP50_95", "Precision", "Recall"],
         "Stage 1 — FDI tooth detection (test" + (", +FDI post-proc)" if s1 is not s1_val else ")")),
        ("stage2", s2_test if s2_test is not None and not s2_test.empty else s2_val,
         ["Accuracy", "Macro_F1", "Weighted_F1", "Macro_AUC"], "Stage 2 — tooth pathology classification (test)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (key, df, mets, title) in zip(axes[0], panels):
        grouped(ax, df, mets, title)
        f2, a2 = plt.subplots(figsize=(7, 5))
        grouped(a2, df, mets, title)
        f2.tight_layout()
        f2.savefig(RESULTS / "charts" / f"{key}_metrics.png", dpi=300)
        plt.close(f2)

    # accuracy vs latency
    ax = axes[1, 0]
    for df, met, mk, lbl in ((s1, "mAP50_95", "o", "Stage 1 (mAP50:95)"),
                             (s2_test if s2_test is not None and not s2_test.empty else s2_val, "Macro_F1", "s",
                              "Stage 2 (Macro-F1)")):
        if df is None or df.empty:
            continue
        ax.scatter(df["Latency_ms"], df[met], s=40 + 4 * df["Params_M"].astype(float), marker=mk, alpha=0.75,
                   label=lbl)
        for _, r in df.iterrows():
            ax.annotate(f"{r['model']}\n{float(r['Params_M']):.1f}M", (r["Latency_ms"], r[met]), fontsize=8,
                        xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("latency (ms / image, batch 1)")
    ax.set_ylabel("score")
    ax.set_title("Accuracy vs. speed (marker size = params)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    if e2e is not None and not e2e.empty:
        d = e2e[e2e["class"] != "MEAN (macro)"]
        mets = ["AP50", "Precision", "Recall", "F1", "Recall_FDI_strict"]
        x = np.arange(len(d))
        w = 0.8 / len(mets)
        for i, m in enumerate(mets):
            ax.bar(x + (i - (len(mets) - 1) / 2) * w, d[m], w, label=m.replace("_", " "), color=pal[i])
        ax.set_xticks(x, d["class"], rotation=10)
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=8, ncol=3)
        ttl = f"End-to-end ({e2e['stage1_model'].iloc[0]} + {e2e['stage2_model'].iloc[0]}) — test"
        ax.set_title(ttl, fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison_charts.png", dpi=300)
    plt.close(fig)
    print(f"[D] charts saved to {RESULTS / 'comparison_charts.png'} and {RESULTS / 'charts'}")


# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det_model", default=None, help="force Stage-1 model (default: best val mAP50:95)")
    ap.add_argument("--cls_model", default=None, help="force Stage-2 model (default: best val Macro-F1)")
    ap.add_argument("--det_conf", type=float, default=0.25, help="detector operating point for P/R/F1")
    ap.add_argument("--det_conf_map", type=float, default=0.05, help="min detector conf kept for AP")
    ap.add_argument("--no_postprocess", action="store_true", help="disable anatomical FDI post-processing")
    ap.add_argument("--skip_stage1_test", action="store_true")
    ap.add_argument("--skip_stage2_test", action="store_true")
    ap.add_argument("--n_vis", type=int, default=15)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    require_cuda()

    RESULTS.mkdir(exist_ok=True)
    s1 = latest_per_model(RESULTS / "stage1_benchmark.csv")
    s2 = latest_per_model(RESULTS / "stage2_benchmark.csv")
    if s1.empty or s2.empty:
        raise SystemExit("Need results/stage1_benchmark.csv and results/stage2_benchmark.csv (run 02 and 03).")
    anatomy = load_anatomy()

    s1_test = None if args.skip_stage1_test else stage1_test(s1, anatomy, args.device)
    s2_test = None if args.skip_stage2_test else stage2_test(s2, args.device)

    det_row = (s1[s1["model"] == args.det_model].iloc[0] if args.det_model
               else s1.sort_values("mAP50_95", ascending=False).iloc[0])
    cls_row = (s2[s2["model"] == args.cls_model].iloc[0] if args.cls_model
               else s2.sort_values("Macro_F1", ascending=False).iloc[0])
    print(f"\n[C] selected Stage 1 = {det_row['model']} (val mAP50:95 {det_row['mAP50_95']}), "
          f"Stage 2 = {cls_row['model']} (val Macro-F1 {cls_row['Macro_F1']})")
    e2e = end2end(det_row, cls_row, anatomy, args.device, args)
    charts(s1, s1_test, s2, s2_test, e2e)
    print("\n[done] All results are in", RESULTS)


if __name__ == "__main__":
    main()
