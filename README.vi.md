# Định vị răng và phân loại bất thường trên ảnh X-quang răng toàn cảnh

*Tooth Localization and Abnormality Classification in Panoramic Dental X-rays*: hệ thống học sâu 2 giai đoạn trên bộ dữ liệu DENTEX (MICCAI 2023).

*[English](README.md) | Tiếng Việt*

Hệ thống nhận ảnh X-quang toàn cảnh (panoramic) và trả về **vị trí từng răng, số răng theo chuẩn FDI và chẩn đoán bệnh của từng răng**.

| Giai đoạn | Nhiệm vụ | 3 mô hình so sánh |
|---|---|---|
| **1. Phát hiện + đánh số** | Tìm khung (bbox) của từng răng, phân loại 32 số FDI (11–18, 21–28, 31–38, 41–48) | YOLO26-s · RF-DETR-M · D-FINE-S |
| **2. Phân loại bệnh** | Cắt ROI từng răng → 5 lớp: *Healthy, Caries, Deep Caries, Periapical Lesion, Impacted* | ConvNeXt-V2-T · SwinV2-B · CAFormer-S36 |

```
Ảnh panoramic ──► [Giai đoạn 1: detector] ──► bbox + số FDI ──► hậu xử lý FDI theo giải phẫu
                                                                     │
                                         crop ROI (+12% lề, letterbox)
                                                                     ▼
                                   [Giai đoạn 2: classifier] ──► bệnh của từng răng
```

![Kết quả tổng hợp](results/comparison_charts.png)

---

## 1. Kết quả chính (tập **test**, chưa từng dùng khi train)

Huấn luyện trên **1 GPU RTX 3060 Laptop 6 GB**: Giai đoạn 1 tối đa 40 epoch, Giai đoạn 2 tối đa 30 epoch (có early stopping), tổng thời gian ≈ 5 giờ 40 phút.

### 1.1. Giai đoạn 1: Phát hiện răng + đánh số FDI (32 lớp)

| Mô hình | Hậu xử lý FDI | mAP50 | mAP50-95 | Precision | Recall | F1 | Params | Latency |
|---|---|---|---|---|---|---|---|---|
| YOLO26-s | ✗ | 0.938 | 0.529 | 0.910 | 0.942 | 0.925 | 10.0 M | **13.7 ms** |
| YOLO26-s | ✓ | 0.872 | 0.490 | 0.909 | 0.909 | 0.909 | | |
| RF-DETR-M | ✗ | 0.941 | 0.519 | 0.802 | 0.949 | 0.869 | 33.5 M | 53.5 ms |
| RF-DETR-M | ✓ | 0.827 | 0.447 | 0.869 | 0.876 | 0.872 | | |
| **D-FINE-S** | ✗ | **0.950** | **0.543** | 0.639 | **0.976** | 0.772 | 10.2 M | 72.2 ms |
| **D-FINE-S** | ✓ | 0.917 | 0.520 | **0.921** | 0.937 | **0.929** | | |

*Latency: suy luận 1 ảnh (batch 1) trên RTX 3060 Laptop. Nguồn: [`results/stage1_test.csv`](results/stage1_test.csv).*

### 1.2. Giai đoạn 2: Phân loại bệnh trên crop từng răng (5 lớp)

| Mô hình | Họ kiến trúc | Accuracy | Macro-F1 | Weighted-F1 | Macro AUC | Params | Latency |
|---|---|---|---|---|---|---|---|
| ConvNeXt-V2-T | CNN thuần | 0.844 | 0.713 | 0.861 | 0.949 | 27.9 M | **11.6 ms** |
| **SwinV2-B** | ViT phân cấp | **0.873** | 0.709 | **0.881** | **0.955** | 86.9 M | 39.9 ms |
| **CAFormer-S36** | Lai Conv + Attention | 0.859 | **0.727** | 0.872 | 0.935 | 37.3 M | 25.7 ms |

*Nguồn: [`results/stage2_test.csv`](results/stage2_test.csv). Ma trận nhầm lẫn: `results/stage2_confusion_test_*.png`.*

### 1.3. Hệ thống hoàn chỉnh (end-to-end): D-FINE + SwinV2

Một răng bệnh chỉ được tính là đúng khi **đúng vị trí (IoU ≥ 0.5) và đúng bệnh**. Cột *Recall FDI strict* yêu cầu thêm **đúng số răng**.

| Bệnh | Số răng (test) | AP50 | AP50-95 | Precision | Recall | F1 | Recall FDI strict |
|---|---|---|---|---|---|---|---|
| Caries | 328 | 0.397 | 0.263 | 0.350 | 0.494 | 0.410 | 0.454 |
| Deep Caries | 112 | 0.470 | 0.271 | 0.673 | 0.330 | 0.443 | 0.313 |
| Periapical Lesion | 25 | 0.442 | 0.258 | 0.485 | 0.640 | 0.552 | 0.560 |
| Impacted | 104 | **0.889** | **0.484** | **0.844** | **0.885** | **0.864** | **0.885** |
| **Trung bình (macro)** | 569 | **0.549** | **0.319** | 0.588 | 0.587 | **0.567** | 0.553 |

**Độ chính xác đánh số FDI trên các răng bệnh được phát hiện: 95.4 %.** Nguồn: [`results/end2end_report.csv`](results/end2end_report.csv); toàn bộ dự đoán ở [`results/end2end_predictions.csv`](results/end2end_predictions.csv).

![Ví dụ dự đoán](results/vis/train_283_e2e.jpg)
*Xanh lá = nhãn thật (GT), các màu khác = dự đoán `FDI:bệnh xác suất`, khung xám mảnh = các răng được dự đoán là Healthy. Ảnh thuộc tập test của chúng tôi (tên file giữ nguyên tên gốc trong DENTEX). Thêm 14 ảnh khác trong [`results/vis/`](results/vis).*

---

## 2. Nhận xét và phân tích

**Giai đoạn 1**
- Cả 3 detector đều đạt mAP50 ≈ 0.94–0.95. Khác biệt nằm ở **độ chính xác định vị (mAP50-95)** và **tốc độ**. D-FINE tốt nhất về mAP50-95 (0.543) với chỉ 10 M tham số. YOLO26 nhanh gấp ≈ 5 lần D-FINE nhưng độ chính xác gần tương đương, nên phù hợp triển khai thời gian thực.
- **Ablation hậu xử lý FDI:** khi bật hậu xử lý, mAP giảm vì mỗi răng chỉ còn đúng một dự đoán (mất các dự đoán thay thế có điểm thấp mà mAP vẫn tính), nhưng **Precision tăng mạnh** (D-FINE: 0.639 → 0.921, F1: 0.772 → 0.929). Đầu ra thực tế "sạch" hơn: không còn hai răng mang cùng một số. D-FINE hưởng lợi nhiều nhất vì nó sinh nhiều hộp trùng nhất.

**Giai đoạn 2**
- Ba kiến trúc chênh nhau rất ít (Macro-F1 0.709–0.727). SwinV2 tốt nhất về Accuracy và AUC, CAFormer cân bằng giữa các lớp nhất, còn ConvNeXt-V2 nhanh nhất và nhỏ nhất.
- Macro-F1 thấp hơn Accuracy khá nhiều vì dữ liệu mất cân bằng: *Healthy* chiếm phần lớn, còn *Periapical Lesion* chỉ có 104 răng train.
- Ma trận nhầm lẫn cho thấy hai cặp lỗi chính: **Deep Caries → Caries** (hai bệnh chỉ khác nhau ở độ sâu tổn thương) và **Healthy ↔ Caries** (sâu răng nhỏ rất khó thấy trên phim toàn cảnh). *Impacted* gần như không nhầm (97/104).
- Mô hình hội tụ sớm: early stopping dừng ở epoch 13–23, với epoch tốt nhất từ 5 đến 15. Train loss tiến gần 0 trong khi val không tăng, tức mô hình bắt đầu overfit, một đặc điểm của bộ dữ liệu nhỏ.

**End-to-end**
- *Impacted* đạt F1 0.86 vì răng mọc ngầm có hình thái rõ ràng. Các bệnh sâu răng chỉ đạt khoảng 0.41–0.44 vì lỗi của 2 giai đoạn cộng dồn và các lớp khó tách biệt. Nhận định này phù hợp với độ khó đã được báo cáo của DENTEX challenge.

**Hạn chế**
1. Lớp *Healthy* không có nhãn trực tiếp. Nó được suy ra bằng detector Giai đoạn 1 (răng không thuộc 4 bệnh), nên có thể lẫn một ít răng bệnh mà người gán nhãn bỏ sót.
2. DENTEX không có mã bệnh nhân, nên dữ liệu được chia theo ảnh và có gom nhóm ảnh trùng gần đúng (xem mục 3.3).
3. Chỉ đánh giá trên một bộ dữ liệu, chưa kiểm định ngoài (external validation).
4. Tập test chính thức của DENTEX dùng hệ nhãn khác (LabelMe, nhãn tiếng Thổ Nhĩ Kỳ, phân loại bệnh khác) nên không được dùng. Tập test ở đây là 15 % dữ liệu có nhãn, được tách riêng theo nhóm ảnh.

---

## 3. Bộ dữ liệu: DENTEX (MICCAI 2023)

| Mục | Thông tin |
|---|---|
| Bài báo | *DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays*, Hamamci et al., arXiv [2305.19112](https://doi.org/10.48550/arXiv.2305.19112) (2023) |
| Bài báo phương pháp | Hamamci et al., *Diffusion-Based Hierarchical Multi-Label Object Detection to Analyze Panoramic Dental X-rays*, MICCAI 2023, LNCS tr. 389–399 |
| Challenge | https://dentex.grand-challenge.org |
| Tải về | Hugging Face [`ibrahimhamamci/DENTEX`](https://huggingface.co/datasets/ibrahimhamamci/DENTEX) · Zenodo [7812323](https://zenodo.org/records/7812323) |
| Giấy phép | **CC BY-NC-SA 4.0**: chỉ dùng phi thương mại, phải trích dẫn. Vì vậy repo này **không chứa ảnh** |
| Loại ảnh | X-quang toàn cảnh, bệnh nhân ≥ 12 tuổi, từ 3 cơ sở; nhãn do bác sĩ nha khoa gán |

**Vì sao chọn DENTEX:** đây là benchmark công khai, có bình duyệt (MICCAI), duy nhất có **đồng thời** đánh số răng FDI và chẩn đoán bệnh ở mức từng răng, khớp đúng với kiến trúc 2 giai đoạn.

### 3.1. Tập con được dùng

| Tập con | Số ảnh | Nhãn | Dùng cho |
|---|---|---|---|
| Quadrant + Enumeration | 634 | **toàn bộ răng**: bbox + FDI | Giai đoạn 1 |
| Quadrant + Enumeration + Diagnosis | 705 train + 50 val | **chỉ răng bất thường**: bbox + FDI + bệnh | Giai đoạn 2 + end-to-end |

`FDI = quadrant × 10 + số răng` (quadrant 1 = hàm trên phải … 4 = hàm dưới phải, theo phía bệnh nhân).

### 3.2. Thống kê sau khi chia (nguồn: [`results/dataset_stats.csv`](results/dataset_stats.csv))

| Split | Ảnh GĐ1 | Răng GĐ1 | Ảnh GĐ2 | Caries | Deep Caries | Periapical | Impacted | Healthy (mined) |
|---|---|---|---|---|---|---|---|---|
| train | 422 | 12 099 | 514 | 1 556 | 375 | 104 | 416 | 5 127 |
| val | 107 | 3 014 | 120 | 382 | 83 | 38 | 124 | 1 191 |
| test | 105 | 2 982 | 121 | 323 | 109 | 25 | 104 | 2 661 |

Phân bố theo số FDI: [`results/dataset_fdi_distribution.csv`](results/dataset_fdi_distribution.csv).

### 3.3. Chống rò rỉ dữ liệu
DENTEX không có mã bệnh nhân, và cùng một phim có thể xuất hiện ở nhiều tập con. Script `01_prepare_data.py` xử lý như sau:
1. Tính **perceptual hash (dHash 256-bit)** cho mọi ảnh, rồi gom các ảnh gần trùng (Hamming ≤ 6) bằng union-find. Kết quả: 1 389 ảnh được gom thành 1 100 nhóm.
2. Chia **70/15/15 theo nhóm**, tất định với seed 42, dùng chung cho cả hai giai đoạn. Một phim không thể vừa nằm trong train Giai đoạn 1 vừa nằm trong test Giai đoạn 2.
3. Dùng `assert` để kiểm tra mỗi nhóm chỉ thuộc đúng một split. Danh sách chia đầy đủ: [`data/splits.csv`](data/splits.csv).

---

## 4. Phương pháp

| Mã CLI | Mô hình | Kích thước vào | Thư viện |
|---|---|---|---|
| `yolo26` | YOLO26-s (CNN real-time, end-to-end không NMS) | 1024 | `ultralytics` |
| `rfdetr` | RF-DETR Medium (DINOv2 backbone + DETR) | 576 | `rfdetr` |
| `dfine` | D-FINE-S (DETR + Fine-grained Distribution Refinement) | 640 | `transformers` |
| `convnextv2` | `convnextv2_tiny.fcmae_ft_in22k_in1k` | 224 | `timm` |
| `swinv2` | `swinv2_base_window12to16_192to256.ms_in22k_ft_in1k` | 256 | `timm` |
| `caformer` | `caformer_s36.sail_in22k_ft_in1k` | 224 | `timm` |

**Các quyết định thiết kế chính**
- **Không lật ngang ở Giai đoạn 1.** Lật ảnh panoramic sẽ đổi phía trái/phải của bệnh nhân (răng 16 thành 26), làm hỏng nhãn. YOLO dùng `fliplr=0, mosaic=0`, RF-DETR dùng `aug_config={}`, D-FINE dùng augmentation tự viết không lật.
- **Hậu xử lý FDI theo giải phẫu** (`dental_utils.fdi_postprocess`): (1) NMS không phân lớp để một răng chỉ mang một số; (2) gán duy nhất bằng thuật toán Hungarian, mỗi số FDI xuất hiện tối đa một lần, nhãn trùng được dời sang số kề trong cùng cung hàm; (3) sắp lại thứ tự theo vị trí, số răng tăng dần khi đi xa đường giữa (hướng được học từ nhãn train).
- **Crop ROI:** thêm 12 % lề, letterbox thành ảnh vuông. Với tập train, mỗi răng sinh thêm 2 bản **bbox jitter** để mô phỏng sai số của detector.
- **Lớp Healthy** (`02b_mine_healthy_crops.py`): dùng detector tốt nhất, lấy các răng có độ tin cậy ≥ 0.5, IoU ≤ 0.2 với mọi răng bệnh, và không trùng số FDI với răng bệnh.
- **Giai đoạn 2:** Focal Loss (γ = 2, α = nghịch đảo căn bậc hai tần suất lớp), CLAHE, xoay ±10°, AdamW + cosine warmup, AMP, early stopping theo Macro-F1 (patience 8).
- **Đánh giá thống nhất:** cả 3 detector được chấm bằng cùng một bộ đánh giá (pycocotools mAP; P/R tại conf 0.25, IoU 0.5).

---

## 5. Cấu trúc repo

```
├── dental_utils.py            # tiện ích chung: IO, crop, mAP, hậu xử lý FDI, wrapper 3 detector
├── 01_prepare_data.py         # parse JSON, chia theo nhóm ảnh, xuất COCO/YOLO, crop ROI
├── 02_train_stage1.py         # --model yolo26 | rfdetr | dfine
├── 02b_mine_healthy_crops.py  # tạo lớp Healthy bằng detector tốt nhất
├── 03_train_stage2.py         # --model convnextv2 | swinv2 | caformer
├── 04_evaluate_end2end.py     # đánh giá test, end-to-end, biểu đồ, ảnh minh hoạ
├── run_all.py                 # chạy toàn bộ pipeline tự động (resume, tự xử lý OOM)
├── requirements.txt
├── data/splits.csv            # danh sách chia train/val/test
├── results/                   # toàn bộ CSV, biểu đồ, ma trận nhầm lẫn, ảnh minh hoạ
├── runs/stage1/yolo26/        # đường cong huấn luyện YOLO26
└── logs/                      # log huấn luyện của từng bước
```

---

## 6. Tái tạo kết quả

**Yêu cầu:** Python 3.11, GPU NVIDIA (đã thử trên 6 GB VRAM), driver hỗ trợ CUDA 12.8.

```powershell
git clone https://github.com/NHT1009/dentex-two-stage-detection.git
cd dentex-two-stage-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Tải dữ liệu** (≈ 12 GB) vào `data/raw/DENTEX/` rồi giải nén tại chỗ:
```powershell
hf download ibrahimhamamci/DENTEX --repo-type dataset --local-dir data/raw/DENTEX
cd data\raw\DENTEX; tar -xf training_data.zip; tar -xf validation_data.zip; cd ..\..\..
```

**Chạy toàn bộ pipeline** (≈ 6 giờ trên RTX 3060 Laptop):
```powershell
python run_all.py            # 01 → 02 (3 detector) → 02b → 03 (3 classifier) → 04
python run_all.py --status   # xem tiến độ
```
Hoặc chạy từng bước, ví dụ `python 02_train_stage1.py --model dfine --epochs 40` hay `python 03_train_stage2.py --model swinv2 --grad_ckpt --epochs 30`. Các script bắt buộc dùng GPU và sẽ dừng kèm hướng dẫn sửa nếu không thấy CUDA.

**Trọng số đã huấn luyện:** không đưa vào repo vì có file > 100 MB. Có thể cung cấp qua GitHub Releases khi cần.

**Khi tràn VRAM:** `run_all.py` tự giảm `batch_size` một nửa và tăng gấp đôi `grad_accum`. Có thể chạy thủ công với `--batch_size`, `--grad_accum`, `--grad_ckpt`, `--img_size` nhỏ hơn.

---

## 7. Trích dẫn

```bibtex
@article{hamamci2023dentex,
  title   = {DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays},
  author  = {Hamamci, Ibrahim Ethem and Er, Sezgin and Simsar, Enis and others},
  journal = {arXiv preprint arXiv:2305.19112},
  year    = {2023}
}
```
Dữ liệu DENTEX thuộc giấy phép CC BY-NC-SA 4.0. Mã nguồn trong repo này chỉ dùng cho mục đích học tập và nghiên cứu.
