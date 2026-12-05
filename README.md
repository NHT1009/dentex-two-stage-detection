# Tooth Localization and Abnormality Classification in Panoramic Dental X-rays

*English | [Tiếng Việt](README.vi.md)*

A two-stage deep learning pipeline trained and evaluated on the DENTEX (MICCAI 2023) dataset.

Given a panoramic dental X-ray, the system returns **the location of every tooth, its FDI tooth number, and a diagnosis for each tooth**.

| Stage | Task | 3 models compared |
|---|---|---|
| **1. Detection + numbering** | Localise every tooth (bounding box) and classify it into one of 32 FDI numbers (11–18, 21–28, 31–38, 41–48) | YOLO26-s · RF-DETR-M · D-FINE-S |
| **2. Disease classification** | Crop each tooth ROI → 5 classes: *Healthy, Caries, Deep Caries, Periapical Lesion, Impacted* | ConvNeXt-V2-T · SwinV2-B · CAFormer-S36 |

```
Panoramic image ──► [Stage 1: detector] ──► bbox + FDI number ──► anatomical FDI post-processing
                                                                        │
                                            ROI crop (+12% margin, letterbox)
                                                                        ▼
                                      [Stage 2: classifier] ──► per-tooth diagnosis
```

![Summary of results](results/comparison_charts.png)

---

## 1. Main results (held-out **test** split, never seen during training)

Trained on **a single RTX 3060 Laptop GPU (6 GB)**: Stage 1 up to 40 epochs, Stage 2 up to 30 epochs (with early stopping), ≈ 5 h 40 min in total.

### 1.1. Stage 1: Tooth detection + FDI numbering (32 classes)

| Model | FDI post-proc. | mAP50 | mAP50-95 | Precision | Recall | F1 | Params | Latency |
|---|---|---|---|---|---|---|---|---|
| YOLO26-s | ✗ | 0.938 | 0.529 | 0.910 | 0.942 | 0.925 | 10.0 M | **13.7 ms** |
| YOLO26-s | ✓ | 0.872 | 0.490 | 0.909 | 0.909 | 0.909 | | |
| RF-DETR-M | ✗ | 0.941 | 0.519 | 0.802 | 0.949 | 0.869 | 33.5 M | 53.5 ms |
| RF-DETR-M | ✓ | 0.827 | 0.447 | 0.869 | 0.876 | 0.872 | | |
| **D-FINE-S** | ✗ | **0.950** | **0.543** | 0.639 | **0.976** | 0.772 | 10.2 M | 72.2 ms |
| **D-FINE-S** | ✓ | 0.917 | 0.520 | **0.921** | 0.937 | **0.929** | | |

*Latency: single-image inference (batch 1) on an RTX 3060 Laptop. Source: [`results/stage1_test.csv`](results/stage1_test.csv).*

### 1.2. Stage 2: Disease classification on per-tooth crops (5 classes)

| Model | Architecture family | Accuracy | Macro-F1 | Weighted-F1 | Macro AUC | Params | Latency |
|---|---|---|---|---|---|---|---|
| ConvNeXt-V2-T | Pure CNN | 0.844 | 0.713 | 0.861 | 0.949 | 27.9 M | **11.6 ms** |
| **SwinV2-B** | Hierarchical ViT | **0.873** | 0.709 | **0.881** | **0.955** | 86.9 M | 39.9 ms |
| **CAFormer-S36** | Hybrid Conv + Attention | 0.859 | **0.727** | 0.872 | 0.935 | 37.3 M | 25.7 ms |

*Source: [`results/stage2_test.csv`](results/stage2_test.csv). Confusion matrices: `results/stage2_confusion_test_*.png`.*

### 1.3. Full system (end-to-end): D-FINE + SwinV2

A diseased tooth counts as correct only if it is **in the right place (IoU ≥ 0.5) and has the right diagnosis**. The *Recall FDI strict* column additionally requires **the correct tooth number**.

| Disease | Teeth (test) | AP50 | AP50-95 | Precision | Recall | F1 | Recall FDI strict |
|---|---|---|---|---|---|---|---|
| Caries | 328 | 0.397 | 0.263 | 0.350 | 0.494 | 0.410 | 0.454 |
| Deep Caries | 112 | 0.470 | 0.271 | 0.673 | 0.330 | 0.443 | 0.313 |
| Periapical Lesion | 25 | 0.442 | 0.258 | 0.485 | 0.640 | 0.552 | 0.560 |
| Impacted | 104 | **0.889** | **0.484** | **0.844** | **0.885** | **0.864** | **0.885** |
| **Macro average** | 569 | **0.549** | **0.319** | 0.588 | 0.587 | **0.567** | 0.553 |

**FDI numbering accuracy on detected diseased teeth: 95.4 %.** Source: [`results/end2end_report.csv`](results/end2end_report.csv); all predictions are in [`results/end2end_predictions.csv`](results/end2end_predictions.csv).

![Example prediction](results/vis/train_283_e2e.jpg)
*Green = ground truth, other colours = predictions shown as `FDI:disease probability`, thin grey boxes = teeth predicted as Healthy. The image belongs to our test split (file names keep their original DENTEX names). 14 more examples in [`results/vis/`](results/vis).*

---

## 2. Discussion

**Stage 1**
- All three detectors reach mAP50 ≈ 0.94–0.95. The differences lie in **localisation precision (mAP50-95)** and **speed**. D-FINE is best on mAP50-95 (0.543) with only 10 M parameters. YOLO26 is ≈ 5× faster than D-FINE at nearly the same accuracy, making it the better choice for real-time deployment.
- **FDI post-processing ablation:** enabling post-processing lowers mAP, because each tooth keeps exactly one prediction (the low-score alternative boxes that mAP still rewards are removed), but **Precision rises sharply** (D-FINE: 0.639 → 0.921, F1: 0.772 → 0.929). The practical output is much cleaner: no two teeth share the same number. D-FINE benefits most because it produces the most duplicate boxes.

**Stage 2**
- The three architectures are very close (Macro-F1 0.709–0.727). SwinV2 is best on Accuracy and AUC, CAFormer is the most balanced across classes, and ConvNeXt-V2 is the fastest and smallest.
- Macro-F1 is well below Accuracy because of class imbalance: *Healthy* dominates, while *Periapical Lesion* has only 104 training teeth.
- The confusion matrices show two main error pairs: **Deep Caries → Caries** (the two differ only in lesion depth) and **Healthy ↔ Caries** (small caries are very hard to see on panoramic films). *Impacted* is almost never confused (97/104).
- Models converge early: early stopping halts at epoch 13–23, with best epochs between 5 and 15. Training loss approaches 0 while validation stops improving, i.e. the models start to overfit — typical for a small dataset.

**End-to-end**
- *Impacted* reaches F1 0.86 because impacted teeth have a distinctive shape. The caries classes only reach ≈ 0.41–0.44 because errors from both stages compound and the classes are hard to separate. This is consistent with the reported difficulty of the DENTEX challenge.

**Limitations**
1. The *Healthy* class has no direct labels. It is inferred with the Stage 1 detector (teeth that are not one of the 4 diseases), so it may contain a few diseased teeth missed by the annotators.
2. DENTEX has no patient IDs, so the data is split per image with near-duplicate image grouping (see Section 3.3).
3. Evaluation uses a single dataset; there is no external validation.
4. The official DENTEX test set uses a different label scheme (LabelMe, Turkish labels, a different disease taxonomy) and is therefore not used. Our test set is 15 % of the labelled data, held out by image group.

---

## 3. Dataset: DENTEX (MICCAI 2023)

| Item | Details |
|---|---|
| Paper | *DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays*, Hamamci et al., arXiv [2305.19112](https://doi.org/10.48550/arXiv.2305.19112) (2023) |
| Method paper | Hamamci et al., *Diffusion-Based Hierarchical Multi-Label Object Detection to Analyze Panoramic Dental X-rays*, MICCAI 2023, LNCS pp. 389–399 |
| Challenge | https://dentex.grand-challenge.org |
| Download | Hugging Face [`ibrahimhamamci/DENTEX`](https://huggingface.co/datasets/ibrahimhamamci/DENTEX) · Zenodo [7812323](https://zenodo.org/records/7812323) |
| Licence | **CC BY-NC-SA 4.0**: non-commercial use only, attribution required. For this reason the repository **does not contain the images** |
| Image type | Panoramic X-rays of patients aged ≥ 12 from 3 institutions; annotated by dentists |

**Why DENTEX:** it is a public, peer-reviewed (MICCAI) benchmark and the only one that provides **both** FDI tooth numbering and per-tooth diagnosis, which maps directly onto a two-stage architecture.

### 3.1. Subsets used

| Subset | Images | Labels | Used for |
|---|---|---|---|
| Quadrant + Enumeration | 634 | **all teeth**: bbox + FDI | Stage 1 |
| Quadrant + Enumeration + Diagnosis | 705 train + 50 val | **abnormal teeth only**: bbox + FDI + disease | Stage 2 + end-to-end |

`FDI = quadrant × 10 + tooth number` (quadrant 1 = upper right … 4 = lower right, from the patient's perspective).

### 3.2. Statistics after splitting (source: [`results/dataset_stats.csv`](results/dataset_stats.csv))

| Split | S1 images | S1 teeth | S2 images | Caries | Deep Caries | Periapical | Impacted | Healthy (mined) |
|---|---|---|---|---|---|---|---|---|
| train | 422 | 12 099 | 514 | 1 556 | 375 | 104 | 416 | 5 127 |
| val | 107 | 3 014 | 120 | 382 | 83 | 38 | 124 | 1 191 |
| test | 105 | 2 982 | 121 | 323 | 109 | 25 | 104 | 2 661 |

Distribution per FDI number: [`results/dataset_fdi_distribution.csv`](results/dataset_fdi_distribution.csv).

### 3.3. Preventing data leakage
DENTEX has no patient IDs, and the same film can appear in several subsets. `01_prepare_data.py` handles this as follows:
1. Compute a **perceptual hash (256-bit dHash)** for every image and group near-duplicates (Hamming ≤ 6) with union-find. Result: 1 389 images grouped into 1 100 groups.
2. Split **70/15/15 by group**, deterministically with seed 42, shared by both stages. A film can never be in Stage 1 train and Stage 2 test at the same time.
3. An `assert` checks that each group belongs to exactly one split. The full split list: [`data/splits.csv`](data/splits.csv).

---

## 4. Method

| CLI name | Model | Input size | Library |
|---|---|---|---|
| `yolo26` | YOLO26-s (real-time CNN, end-to-end NMS-free) | 1024 | `ultralytics` |
| `rfdetr` | RF-DETR Medium (DINOv2 backbone + DETR) | 576 | `rfdetr` |
| `dfine` | D-FINE-S (DETR + Fine-grained Distribution Refinement) | 640 | `transformers` |
| `convnextv2` | `convnextv2_tiny.fcmae_ft_in22k_in1k` | 224 | `timm` |
| `swinv2` | `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` | 256 | `timm` |
| `caformer` | `caformer_s36.sail_in22k_ft_in1k` | 224 | `timm` |

**Key design decisions**
- **No horizontal flip in Stage 1.** Flipping a panoramic image swaps the patient's left and right sides (tooth 16 becomes 26) and corrupts the labels. YOLO uses `fliplr=0, mosaic=0`, RF-DETR uses `aug_config={}`, and D-FINE uses custom augmentation without flipping.
- **Anatomical FDI post-processing** (`dental_utils.fdi_postprocess`): (1) class-agnostic NMS so each tooth carries a single number; (2) unique assignment with the Hungarian algorithm, so each FDI number appears at most once and duplicate labels are moved to the adjacent number in the same arch; (3) reordering by position, with tooth numbers increasing away from the midline (direction learned from the training labels).
- **ROI crops:** 12 % margin, letterboxed to a square. For training, each tooth gets 2 extra **bbox-jittered** copies to simulate detector error.
- **Healthy class** (`02b_mine_healthy_crops.py`): using the best detector, keep teeth with confidence ≥ 0.5, IoU ≤ 0.2 with every diseased tooth, and an FDI number different from any diseased tooth.
- **Stage 2 training:** Focal Loss (γ = 2, α = inverse square-root class frequency), CLAHE, ±10° rotation, AdamW + cosine warmup, AMP, early stopping on Macro-F1 (patience 8).
- **Unified evaluation:** all 3 detectors are scored by the same evaluator (pycocotools mAP; P/R at conf 0.25, IoU 0.5).

---

## 5. Repository layout

```
├── dental_utils.py            # shared utilities: IO, cropping, mAP, FDI post-processing, wrappers for the 3 detectors
├── 01_prepare_data.py         # parse JSON, group-aware split, export COCO/YOLO, crop ROIs
├── 02_train_stage1.py         # --model yolo26 | rfdetr | dfine
├── 02b_mine_healthy_crops.py  # build the Healthy class with the best detector
├── 03_train_stage2.py         # --model convnextv2 | swinv2 | caformer
├── 04_evaluate_end2end.py     # test evaluation, end-to-end metrics, charts, example images
├── predict.py                 # run the trained pipeline on your own X-ray images
├── run_all.py                 # run the whole pipeline automatically (resume, OOM handling)
├── requirements.txt
├── data/splits.csv            # train/val/test split list
├── results/                   # all CSVs, charts, confusion matrices, example images
├── runs/stage1/yolo26/        # YOLO26 training curves
├── logs/                      # training logs for every step
└── report/                    # project report (English PDF)
```

---

## 6. Reproducing the results

**Requirements:** Python 3.11, an NVIDIA GPU (tested with 6 GB VRAM), a driver supporting CUDA 12.8.

```powershell
git clone https://github.com/NHT1009/dentex-two-stage-detection.git
cd dentex-two-stage-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Download the data** (≈ 12 GB) into `data/raw/DENTEX/` and extract it in place:
```powershell
hf download ibrahimhamamci/DENTEX --repo-type dataset --local-dir data/raw/DENTEX
cd data\raw\DENTEX; tar -xf training_data.zip; tar -xf validation_data.zip; cd ..\..\..
```

**Run the whole pipeline** (≈ 6 hours on an RTX 3060 Laptop):
```powershell
python run_all.py            # 01 → 02 (3 detectors) → 02b → 03 (3 classifiers) → 04
python run_all.py --status   # show progress
```
Or run each step on its own, e.g. `python 02_train_stage1.py --model dfine --epochs 40` or `python 03_train_stage2.py --model swinv2 --grad_ckpt --epochs 30`. The scripts require a GPU and stop with instructions if CUDA is not found.

**Running out of VRAM:** `run_all.py` automatically halves `batch_size` and doubles `grad_accum`. You can also pass a smaller `--batch_size`, `--grad_accum`, `--grad_ckpt` or `--img_size` manually.

### 6.1. Inference on your own images

After training, `predict.py` runs the full two-stage pipeline on one or more X-ray images. By default it picks the best detector (by mAP50-95) and the best classifier (by Macro-F1) from the benchmark CSVs:

```powershell
python predict.py image.png
python predict.py image1.png image2.png --det_model yolo26 --cls_model convnextv2 --det_conf 0.4
```

It prints a per-tooth table (FDI number, detection score, diagnosis, probability) and saves an annotated image to `predict_out/`. If the image is part of the DENTEX diagnosis set, the ground-truth labels are also drawn in green.

**Trained weights** are not included in the repository because some files exceed 100 MB. They can be provided via GitHub Releases on request.

---

## 7. Report

The [`report/`](report) folder contains the project report in English: [`Report_DENTEX.pdf`](report/Report_DENTEX.pdf).

**Supervisor:** Huỳnh Vinh Nam (ICT Department, USTH) · **Group 40**

| Member | Student ID |
|---|---|
| Nguyễn Hồng Trường | 23BA14300 |
| Bùi Ngọc Đức | 23BA14062 |
| Đỗ Minh Tân | 23BA14256 |
| Đỗ Hữu Long | 23BA14174 |
| Lưu Quang Anh | 2410043 |
| Nguyễn Nhật Hưng | 23BA14132 |

---

## 8. Citation

```bibtex
@article{hamamci2023dentex,
  title   = {DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays},
  author  = {Hamamci, Ibrahim Ethem and Er, Sezgin and Simsar, Enis and others},
  journal = {arXiv preprint arXiv:2305.19112},
  year    = {2023}
}
```
The DENTEX data is licensed under CC BY-NC-SA 4.0. The code in this repository is intended for educational and research purposes only.
