"""
01_prepare_data.py — Parse DENTEX annotations, patient-level split, export Stage-1 / Stage-2 data.

DENTEX (MICCAI 2023) ships three hierarchically labelled subsets:
  (a) quadrant only                      -> NOT used (no tooth numbers)
  (b) quadrant + enumeration (ALL teeth) -> Stage 1 (32-class FDI detector)
  (c) quadrant + enumeration + diagnosis (ONLY abnormal teeth annotated)
                                         -> Stage 2 crops + end-to-end test
The parser is format-robust: it scans every *.json under data/raw/, detects the subset type from
the keys (category_id_1 / category_id_2 / category_id_3), and resolves image paths relative to
the json file.

Leakage control (patient-level split)
  DENTEX images are de-identified and contain no patient ID; each radiograph corresponds to one
  examination. We therefore (1) treat each image as a patient unit, (2) group perceptual-hash
  near-duplicates (same radiograph re-exported / appearing in several subsets) with union-find so a
  group never crosses splits, and (3) optionally honour a user-supplied image->patient CSV
  (--patient_map) if you have one. Split assignment is a deterministic hash of the group, shared
  across subsets, so an image can never be in train for Stage 1 and test for Stage 2.

Outputs
  data/stage1/coco/{train,valid,test}/_annotations.coco.json (+ images, hard-linked)
  data/stage1/yolo/{images,labels}/{train,val,test} + data.yaml
  data/stage1/anatomy.json                      (FDI ordering direction per quadrant)
  data/stage2/crops/{split}/{class}/*.png         (letterboxed ROI crops, context padding)
  data/stage2/{train,val,test}.csv
  data/stage2/disease_gt.json                     (full-image GT for 02b mining & 04 end-to-end)
  data/splits.csv, results/dataset_stats.csv
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from dental_utils import (COCO_SPLIT_DIR, DATA_RAW, DATA_STAGE1, DATA_STAGE2, DISEASE_GT_JSON, FDI_NAMES,
                          FDI_TO_IDX, RESULTS, ROOT, STAGE1_COCO, STAGE1_YOLO, STAGE2_CLASSES, ANATOMY_JSON,
                          iou_matrix, jitter_box, letterbox_crop, link_or_copy, load_json,
                          normalize_disease_name, pick_primary_label, read_image, save_json, write_image)

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
class ImageFinder:
    def __init__(self):
        self.cache = {}

    def _index(self, root: Path):
        if root not in self.cache:
            idx = defaultdict(list)
            for p in root.rglob("*"):
                if p.suffix.lower() in IMG_EXT:
                    idx[p.name].append(p)
            self.cache[root] = idx
        return self.cache[root]

    def find(self, json_path: Path, file_name: str):
        direct = (json_path.parent / file_name)
        if direct.exists():
            return direct
        name = Path(file_name).name
        for root in (json_path.parent, json_path.parent.parent):
            hits = self._index(root).get(name, [])
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:  # prefer the one whose path contains the json's parent folder name
                same = [h for h in hits if json_path.parent.name in h.parts]
                return (same or hits)[0]
        return None


def _name_to_int(name, fallback):
    s = "".join(ch for ch in str(name) if ch.isdigit())
    return int(s) if s else fallback


def parse_json(path: Path, finder: ImageFinder):
    d = load_json(path)
    if not isinstance(d, dict) or "images" not in d or "annotations" not in d:
        return None, []
    anns = d["annotations"]
    if not anns:
        return None, []
    a0 = anns[0]
    if "category_id_3" in a0:
        kind = "disease"
    elif "category_id_2" in a0:
        kind = "enum"
    elif "category_id_1" in a0:
        kind = "quadrant"
    else:
        # plain COCO with FDI names like "11" / "tooth_11"
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        if cats and all(_name_to_int(n, -1) in FDI_TO_IDX for n in cats.values()):
            kind = "enum_plain"
        else:
            return None, []
    if kind == "quadrant":
        return kind, []

    c1 = {c["id"]: _name_to_int(c["name"], c["id"] + 1) for c in d.get("categories_1", [])}
    c2 = {c["id"]: _name_to_int(c["name"], c["id"] + 1) for c in d.get("categories_2", [])}
    c3 = {c["id"]: normalize_disease_name(c["name"]) for c in d.get("categories_3", [])}
    plain = {c["id"]: _name_to_int(c["name"], -1) for c in d.get("categories", [])}

    by_img = defaultdict(list)
    for a in anns:
        by_img[a["image_id"]].append(a)

    records, missing = [], 0
    for im in d["images"]:
        p = finder.find(path, im["file_name"])
        if p is None:
            missing += 1
            continue
        teeth = []
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:
                continue
            if kind == "enum_plain":
                fdi = plain.get(a["category_id"], -1)
            else:
                q = c1.get(a["category_id_1"], a["category_id_1"] + 1)
                t = c2.get(a["category_id_2"], a["category_id_2"] + 1)
                fdi = q * 10 + t
            if fdi not in FDI_TO_IDX:
                continue
            tooth = {"bbox": [float(x), float(y), float(x + w), float(y + h)], "fdi": int(fdi)}
            if kind == "disease":
                dis = c3.get(a["category_id_3"])
                if dis is None or dis == "Healthy":
                    continue
                tooth["disease"] = dis
            teeth.append(tooth)
        records.append({"kind": "disease" if kind == "disease" else "enum", "path": p,
                        "width": int(im.get("width", 0)), "height": int(im.get("height", 0)),
                        "teeth": teeth, "source_json": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)})
    if missing:
        print(f"[warn] {path.name}: {missing} images listed in json not found on disk")
    return kind, records


# --------------------------------------------------------------------------------------
# Perceptual hash grouping (near-duplicate detection)
# --------------------------------------------------------------------------------------
def dhash_bits(path: Path) -> np.ndarray:
    import cv2
    g = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.float32)  # 256 bits


def group_near_duplicates(paths, max_hamming: int):
    bits = np.stack([dhash_bits(p) for p in tqdm(paths, desc="hashing")])
    n, nb = bits.shape
    same = bits @ bits.T + (1 - bits) @ (1 - bits).T
    ham = nb - same
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ii, jj = np.where(np.triu(ham <= max_hamming, 1))
    for i, j in zip(ii, jj):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return [find(i) for i in range(n)]


def split_of(group_key: str, seed: int, val_frac: float, test_frac: float) -> str:
    h = hashlib.sha256(f"{seed}:{group_key}".encode()).hexdigest()
    u = int(h[:12], 16) / float(16 ** 12)
    if u < test_frac:
        return "test"
    if u < test_frac + val_frac:
        return "val"
    return "train"


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", type=Path, default=DATA_RAW)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pad_ratio", type=float, default=0.12, help="context padding per side (0.10-0.15)")
    ap.add_argument("--crop_size", type=int, default=384, help="letterboxed crop size saved on disk")
    ap.add_argument("--jitter_copies", type=int, default=2, help="extra jittered crops per TRAIN tooth")
    ap.add_argument("--max_hamming", type=int, default=6, help="dHash(256-bit) distance for near-duplicates")
    ap.add_argument("--patient_map", type=Path, default=None,
                    help="optional CSV with columns file_name,patient_id to enforce true patient grouping")
    args = ap.parse_args()

    raw = args.raw_dir.resolve()
    jsons = sorted(p for p in raw.rglob("*.json"))
    if not jsons:
        raise SystemExit(f"No .json annotation files found under {raw}. See README_VI.md, Bước 2.")
    finder = ImageFinder()
    records = []
    seen = set()
    for jp in jsons:
        kind, recs = parse_json(jp, finder)
        if kind is None:
            continue
        print(f"[parse] {jp.relative_to(raw)} -> subset '{kind}', {len(recs)} images")
        for r in recs:
            key = (r["kind"], str(r["path"].resolve()))
            if key in seen:
                continue
            seen.add(key)
            records.append(r)
    enum_recs = [r for r in records if r["kind"] == "enum"]
    dis_recs = [r for r in records if r["kind"] == "disease"]
    print(f"[parse] enumeration images: {len(enum_recs)} | diagnosis images: {len(dis_recs)}")
    if not enum_recs or not dis_recs:
        raise SystemExit("Need both the quadrant_enumeration and quadrant_enumeration_disease subsets.")

    # ---- grouping & split -------------------------------------------------------------
    all_paths = sorted({str(r["path"].resolve()) for r in records})
    roots = group_near_duplicates([Path(p) for p in all_paths], args.max_hamming)
    group_of = {p: f"g{roots[i]}" for i, p in enumerate(all_paths)}
    sizes = Counter(group_of.values())
    largest = max(sizes.values())
    if largest > max(5, 0.02 * len(all_paths)):
        print(f"[warn] hash grouping produced a group of {largest} images -> threshold too loose, "
              f"falling back to exact duplicates only")
        roots = group_near_duplicates([Path(p) for p in all_paths], 0)
        group_of = {p: f"g{roots[i]}" for i, p in enumerate(all_paths)}
        sizes = Counter(group_of.values())
    n_dup = sum(s for s in sizes.values() if s > 1)
    print(f"[split] {len(all_paths)} unique files, {len(sizes)} patient groups, {n_dup} files in duplicate groups")
    # group key = path of first member (stable across runs)
    first_member = {}
    for p in all_paths:
        first_member.setdefault(group_of[p], Path(p).name + "_" + hashlib.md5(p.encode()).hexdigest()[:6])
    if args.patient_map is not None:
        pm = pd.read_csv(args.patient_map)
        name2pid = dict(zip(pm["file_name"].astype(str), pm["patient_id"].astype(str)))
        # merge hash groups that share a patient id
        pid_group = {}
        for p in all_paths:
            pid = name2pid.get(Path(p).name)
            if pid is None:
                continue
            g = group_of[p]
            if pid in pid_group:
                old = pid_group[pid]
                for q in all_paths:
                    if group_of[q] == g:
                        group_of[q] = old
            else:
                pid_group[pid] = g
    split_by_path = {p: split_of(first_member.get(group_of[p], group_of[p]), args.seed, args.val_frac,
                                 args.test_frac) for p in all_paths}
    for r in records:
        r["split"] = split_by_path[str(r["path"].resolve())]
        r["group"] = group_of[str(r["path"].resolve())]
        r["uid"] = f"{r['kind']}_{r['path'].stem}_{hashlib.md5(str(r['path'].resolve()).encode()).hexdigest()[:6]}"

    # leakage assertion
    g2s = defaultdict(set)
    for r in records:
        g2s[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in g2s.values()), "Leakage: a patient group spans several splits!"
    print("[split] leakage check passed: every patient group lives in exactly one split")

    # clean previous outputs
    for d in (DATA_STAGE1, DATA_STAGE2):
        if d.exists():
            shutil.rmtree(d)

    export_stage1(enum_recs)
    export_stage2(dis_recs, args)

    rows = [{"uid": r["uid"], "kind": r["kind"], "split": r["split"], "group": r["group"],
             "path": str(r["path"]), "n_annotations": len(r["teeth"])} for r in records]
    pd.DataFrame(rows).to_csv(ROOT / "data" / "splits.csv", index=False)
    write_stats(enum_recs, dis_recs)
    print("\n[done] Data preparation complete.")


def export_stage1(enum_recs):
    coco = {s: {"images": [], "annotations": [], "info": {"description": "DENTEX enumeration (FDI)"},
                "licenses": [], "categories": [{"id": i, "name": n, "supercategory": "tooth"}
                                                for i, n in enumerate(FDI_NAMES)]}
            for s in ("train", "val", "test")}
    ann_id = 1
    for r in tqdm(enum_recs, desc="stage1 export"):
        s = r["split"]
        W, H = r["width"], r["height"]
        if not W or not H:
            H, W = read_image(r["path"]).shape[:2]
            r["width"], r["height"] = W, H
        fname = r["uid"] + r["path"].suffix.lower()
        img_id = len(coco[s]["images"]) + 1
        coco[s]["images"].append({"id": img_id, "file_name": fname, "width": W, "height": H})
        link_or_copy(r["path"], STAGE1_COCO / COCO_SPLIT_DIR[s] / fname)
        link_or_copy(r["path"], STAGE1_YOLO / "images" / s / fname)
        lines = []
        for t in r["teeth"]:
            x1, y1, x2, y2 = t["bbox"]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            c = FDI_TO_IDX[t["fdi"]]
            coco[s]["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": c,
                                           "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                                           "iscrowd": 0})
            ann_id += 1
            lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        lp = STAGE1_YOLO / "labels" / s / (r["uid"] + ".txt")
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("\n".join(lines), encoding="utf-8")
    for s, d in coco.items():
        save_json(d, STAGE1_COCO / COCO_SPLIT_DIR[s] / "_annotations.coco.json")
    yaml_txt = (f"path: {STAGE1_YOLO.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: {len(FDI_NAMES)}\nnames:\n" + "".join(f"  {i}: '{n}'\n" for i, n in enumerate(FDI_NAMES)))
    (STAGE1_YOLO / "data.yaml").write_text(yaml_txt, encoding="utf-8")

    # anatomy: direction of increasing tooth number along x, per quadrant (majority vote over train images)
    votes = defaultdict(list)
    for r in enum_recs:
        if r["split"] != "train":
            continue
        for q in (1, 2, 3, 4):
            pts = [((t["bbox"][0] + t["bbox"][2]) / 2, t["fdi"] % 10) for t in r["teeth"] if t["fdi"] // 10 == q]
            if len(pts) >= 3:
                xs, ts = np.array(pts).T
                c = np.corrcoef(pd.Series(xs).rank(), pd.Series(ts).rank())[0, 1]
                if np.isfinite(c):
                    votes[q].append(np.sign(c))
    direction = {str(q): int(np.sign(np.sum(v))) if v else 0 for q, v in votes.items()}
    agreement = {str(q): float(np.mean(np.array(v) == np.sign(np.sum(v)))) if v else 0 for q, v in votes.items()}
    save_json({"x_direction": direction, "agreement": agreement}, ANATOMY_JSON)
    print(f"[stage1] anatomy x-direction per quadrant: {direction} (agreement {agreement})")
    for s in ("train", "val", "test"):
        print(f"[stage1] {s}: {len(coco[s]['images'])} images, {len(coco[s]['annotations'])} teeth")


def merge_teeth(teeth):
    """Merge multiple diagnoses on the same tooth (same FDI, overlapping boxes) into one record."""
    merged = []
    for t in teeth:
        for m in merged:
            if m["fdi"] == t["fdi"] and iou_matrix([m["bbox"]], [t["bbox"]])[0, 0] > 0.3:
                if t["disease"] not in m["labels"]:
                    m["labels"].append(t["disease"])
                break
        else:
            merged.append({"bbox": t["bbox"], "fdi": t["fdi"], "labels": [t["disease"]]})
    for m in merged:
        m["label"] = pick_primary_label(m["labels"])
    return merged


def export_stage2(dis_recs, args):
    rng = np.random.default_rng(args.seed)
    rows = {s: [] for s in ("train", "val", "test")}
    gt = {s: [] for s in ("train", "val", "test")}
    for r in tqdm(dis_recs, desc="stage2 crops"):
        s = r["split"]
        img = read_image(r["path"])
        H, W = img.shape[:2]
        teeth = merge_teeth(r["teeth"])
        gt[s].append({"uid": r["uid"], "path": str(r["path"]), "width": W, "height": H, "teeth": teeth})
        for k, t in enumerate(teeth):
            boxes = [t["bbox"]]
            if s == "train":
                boxes += [jitter_box(t["bbox"], rng) for _ in range(args.jitter_copies)]
            for j, b in enumerate(boxes):
                crop = letterbox_crop(img, b, args.pad_ratio, args.crop_size)
                cls_dir = t["label"].replace(" ", "_")
                out = DATA_STAGE2 / "crops" / s / cls_dir / f"{r['uid']}_{t['fdi']}_{k}_{j}.png"
                write_image(out, crop)
                rows[s].append({"path": str(out.relative_to(ROOT)), "label": t["label"],
                                "label_idx": STAGE2_CLASSES.index(t["label"]), "fdi": t["fdi"],
                                "image_uid": r["uid"], "source": "gt" if j == 0 else "gt_jitter",
                                "all_labels": "|".join(t["labels"])})
    for s, rr in rows.items():
        pd.DataFrame(rr).to_csv(DATA_STAGE2 / f"{s}.csv", index=False)
    save_json({"classes": STAGE2_CLASSES, "pad_ratio": args.pad_ratio, "crop_size": args.crop_size,
               "splits": gt}, DISEASE_GT_JSON)
    for s in rows:
        c = Counter(x["label"] for x in rows[s] if x["source"] == "gt")
        print(f"[stage2] {s}: {len(gt[s])} images, {sum(c.values())} diseased teeth {dict(c)}"
              f" (+{sum(1 for x in rows[s] if x['source'] != 'gt')} jitter crops)")
    print("[stage2] NOTE: 'Healthy' crops are mined after Stage 1 with 02b_mine_healthy_crops.py")


def write_stats(enum_recs, dis_recs):
    out = []
    for s in ("train", "val", "test"):
        er = [r for r in enum_recs if r["split"] == s]
        dr = [r for r in dis_recs if r["split"] == s]
        row = {"split": s, "stage1_images": len(er), "stage1_teeth": sum(len(r["teeth"]) for r in er),
               "stage2_images": len(dr)}
        cnt = Counter(t["label"] for r in dr for t in merge_teeth(r["teeth"]))
        for c in STAGE2_CLASSES[1:]:
            row[f"teeth_{c}"] = cnt.get(c, 0)
        out.append(row)
    fdi_cnt = Counter(t["fdi"] for r in enum_recs for t in r["teeth"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(RESULTS / "dataset_stats.csv", index=False)
    pd.DataFrame([{"fdi": f, "count": fdi_cnt.get(int(f), 0)} for f in FDI_NAMES]).to_csv(
        RESULTS / "dataset_fdi_distribution.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
