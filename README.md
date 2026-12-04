# CS406 Lab 05 — Mask Wearing Detection (YOLO11s)

**Sinh viên / Student** · Nguyễn Tuấn Kiệt · **MSSV / Student ID** · 24520016

[English summary](#english-summary)

## Bài toán và dữ liệu

YOLO11s phát hiện từng khuôn mặt trong ảnh, vẽ hộp giới hạn và phân loại theo hai lớp. Chính sách nhãn được khai báo trong [configs/dataset_policy.yaml](configs/dataset_policy.yaml).

| Lớp YOLO | Nhãn gốc | Ý nghĩa |
| --- | --- | --- |
| `0` · `with_mask` | `with_mask` | Đeo khẩu trang đúng quy cách |
| `1` · `without_mask` | `without_mask`, `mask_weared_incorrect` | Không đeo hoặc đeo sai quy cách, như hở mũi hay kéo xuống cằm |

Nhãn gốc `mask_weared_incorrect` được giữ riêng trong cột `raw_label` để phân tích lỗi. [Manifest đối tượng](manifests/objects_manifest.csv).

MaskFaceDataset gồm 853 ảnh PNG, 853 tệp XML Pascal VOC và 4.072 hộp giới hạn. Tập train, val và test lần lượt có 597, 128 và 128 ảnh (seed `406`). Các ảnh trùng hoặc gần trùng được xếp cùng tập. [Tải MaskFaceDataset từ Google Drive](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view) · [Thống kê dữ liệu](manifests/dataset_summary.json).

Dữ liệu thô, dữ liệu đã xử lý, ảnh kiểm tra ngoài tập và trọng số được lưu cục bộ, bên ngoài Git. Repo chứa mã, cấu hình, manifest, hình báo cáo và ảnh mẫu của app.

## Kết quả / Results

Các chỉ số chính thức của Ultralytics bên dưới lấy từ checkpoint ở epoch 74. Hai cột cuối là mAP tại IoU 0.50 và mAP trung bình trên dải IoU 0.50–0.95. [Manifest đánh giá](manifests/evaluation_summary.json) · [Manifest huấn luyện](manifests/training_run.json).

| Tập / Split | Lớp / Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| val | Tất cả / All | 92.83% | 87.96% | 90.86% | 62.47% |
| val | `with_mask` | 93.33% | 92.58% | 94.29% | 66.39% |
| val | `without_mask` | 92.32% | 83.33% | 87.44% | 58.54% |
| test | Tất cả / All | **94.35%** | **86.28%** | **91.08%** | **62.76%** |
| test | `with_mask` | 95.52% | 92.40% | 95.54% | 66.79% |
| test | `without_mask` | 93.18% | 80.16% | 86.62% | 58.72% |

| Chỉ số / Metric | Giá trị / Value |
| --- | ---: |
| Ngưỡng tin cậy / Confidence `conf_opt` | 0.325 |
| NMS IoU | 0.50 |
| Macro-F1 tại ngưỡng `0.325` (`val` / `test`) | 90.29% / 88.69% |
| Độ trễ CPU trung bình / Mean CPU latency (ms/image) | 188.91 ms |
| Độ trễ CPU trung vị / Median CPU latency (ms/image) | 172.90 ms |

`conf_opt` được chọn theo macro-F1 trên val và áp dụng nguyên giá trị trên test. Độ trễ được đo từng ảnh với `imgsz=640` trên 25 ảnh test sau 3 lượt làm nóng, tính từ ảnh đã giải mã qua tiền xử lý, suy luận và NMS. [Thiết lập và số đo trong manifest](manifests/evaluation_summary.json).

### Hình minh họa / Figures

![Dự đoán trên tập test / Predictions on held-out test images](report/figures/fig05_test_predictions.png)

![Ca lỗi và vùng phóng to / Failure cases and zoomed regions](report/figures/fig07_failure_cases_zoom.png)

![Giao diện Gradio / Gradio prototype](report/figures/fig08_gradio_prototype_overview.png)

## Tái lập / Reproduction

### 1. Cài đặt và chuẩn bị dữ liệu / Setup and data preparation

Chạy từ thư mục gốc với Python 3.10 trở lên. Ví dụ dùng PowerShell. Trên macOS/Linux, kích hoạt môi trường bằng `source .venv/bin/activate`.

```powershell
uv venv --seed
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tải và giải nén vào `data/raw/` để có hai thư mục `images/` và `annotations/`. Script chuẩn bị chuyển nhãn sang YOLO và ghi các tập đã chia vào `data/processed/yolo_mask_det/`.

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
gdown 1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF -O data/raw/MaskFaceDataset.zip
python -m zipfile -e data/raw/MaskFaceDataset.zip data/raw
python scripts/prepare_dataset.py
```

### 2. Huấn luyện / Training

**Cục bộ / Local.** Lệnh sau dùng GPU có chỉ số `0`. Với CPU, dùng `--device cpu`. Sao chép checkpoint từ đường dẫn `Best checkpoint` mà script in ra vào `weights/best.pt`. Nếu muốn tạo lại đồ thị huấn luyện, chép `results.csv` của cùng lần chạy vào `outputs/kaggle_output/export/`. Với lần chạy cục bộ mới, dùng thư mục export sạch để đánh giá đúng checkpoint và để script tự tính các chỉ số Ultralytics trên CPU.

```powershell
python scripts/train.py --device 0
```

**Kaggle.** Cài CLI nếu cần, rồi chuẩn bị dữ liệu đã xử lý và notebook để đưa lên Kaggle.

```powershell
python -m pip install -e ".[kaggle]"
python scripts/kaggle_ops.py stage-dataset
python scripts/kaggle_ops.py stage-kernel
```

Dùng `outputs/kaggle_stage/dataset/` làm nguồn cho một Kaggle Dataset với cấu trúc `dataset.yaml`, `images/` và `labels/`. Đính kèm dataset vào [notebook huấn luyện](notebooks/kaggle_train_yolo11s.ipynb), bật GPU và Internet rồi chạy tất cả các ô. Nếu dùng CLI để đăng dataset và notebook bằng tài khoản riêng, cập nhật tài khoản và mã dataset trong hai tệp metadata ở `outputs/kaggle_stage/` trước khi đăng. Sau khi chạy, tải thư mục `/kaggle/working/export/` về `outputs/kaggle_output/export/` và chép `best.pt` vào `weights/best.pt`. Giữ `results.csv`, `args.yaml`, `training_time.json`, `val_metrics.json` và `test_metrics.json` cùng bản export để tái lập kết quả đã ghi.

### 3. Đánh giá, tạo hình và đóng gói / Evaluate, render and package

Sau khi chuẩn bị dữ liệu và đặt `weights/best.pt`, chạy các lệnh sau. Bước tải ảnh ngoài tập dùng Wikimedia Commons. Bước tạo hình đánh giá đọc `results.csv` từ thư mục export ở trên. Có thể tái lập phép đánh giá bằng checkpoint phát hành và export tương ứng. Một lần huấn luyện mới có thể cho số đo khác.

```powershell
python scripts/evaluate.py
python scripts/fetch_unseen_images.py
python scripts/test_unseen_images.py
python scripts/make_eda_figures.py
python scripts/make_eval_figures.py
python scripts/build_overleaf_zip.py
```

Lệnh cuối kiểm tra nguồn LaTeX và tạo `CS406_Lab05_MaskWearingDetection_Overleaf.zip` từ hình và bảng có trong `report/`. Nhập ZIP vào Overleaf để biên dịch `main.tex`. Các bảng có sẵn mô tả lần huấn luyện được công bố trong manifest.

## Ứng dụng Gradio / Gradio app

```powershell
python -m app.gradio_app
```

Mở địa chỉ Gradio in trên terminal, chọn ảnh mẫu hoặc tải ảnh lên rồi bấm **Phát hiện**. Nếu thiếu `weights/best.pt`, lần phát hiện đầu tiên tự tải `best.pt` từ GitHub Release `v1.0.0` và kiểm tra SHA-256 trước khi dùng. Có thể đặt checkpoint đúng SHA-256 vào `weights/best.pt` để chạy cục bộ. [GitHub Release v1.0.0](https://github.com/kevin1238874/CS406-Mask-Wearing-Detection/releases/tag/v1.0.0).

## Cấu trúc repo / Repository layout

```text
.
├── app/           Gradio và ảnh mẫu / Gradio and sample images
├── configs/       Chính sách nhãn và cấu hình huấn luyện / Label and training config
├── manifests/     Phân tập, thống kê và kết quả / Splits, audits and results
├── notebooks/     Notebook huấn luyện Kaggle / Kaggle training notebook
├── report/        LaTeX, hình và bảng / LaTeX sources, figures and tables
├── scripts/       Chuẩn bị dữ liệu, huấn luyện và đánh giá / Data, training and evaluation
├── src/maskdet/   Thư viện Python / Python package
├── tests/         Kiểm thử / Tests
├── pyproject.toml
└── requirements.txt
```

## Hạn chế và nguồn ảnh

- Mặt rất nhỏ trong đám đông, mặt nghiêng và vùng mặt bị che khuất dễ bị bỏ sót hoặc định vị lệch. Kiểu đeo hở mũi hoặc kéo xuống cằm có thể bị nhầm thành `with_mask`.
- Vật thể giống khẩu trang có thể gây báo nhầm. Kiểm tra trên ảnh Wikimedia Commons mang tính định tính, và tỷ lệ hiển thị trong app chỉ mô tả các khuôn mặt đã phát hiện.
- Tác giả, giấy phép và nguồn ảnh ngoài tập và ảnh mẫu được liệt kê tại [manifests/external_images.json](manifests/external_images.json) và [app/examples/ATTRIBUTION.md](app/examples/ATTRIBUTION.md).

## English summary

This lab uses YOLO11s to detect faces and classify whether a mask is worn correctly. `with_mask` means correctly worn. `without_mask` includes bare faces and the original `mask_weared_incorrect` label, which is retained as `raw_label` for error analysis. MaskFaceDataset has 853 PNG/XML pairs and 4,072 boxes. The train, validation, and test splits contain 597, 128, and 128 images, with duplicates and near-duplicates kept in the same split. Dataset files and checkpoints are stored outside Git. [Dataset download](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view) · [Object manifest](manifests/objects_manifest.csv).

The Results tables give the exact aggregate and class-level metrics for the epoch-74 checkpoint. The operating confidence was selected by validation macro-F1 and frozen for the test set. CPU timings cover single-image preprocessing, inference, and NMS on 25 decoded test images after three warmups. [Evaluation manifest](manifests/evaluation_summary.json).

Follow the shared Reproduction commands from the repository root. Set up the environment, download and extract the dataset into `data/raw/`, then prepare the YOLO splits. Train locally and copy the printed best checkpoint to `weights/best.pt`, or stage the dataset and notebook for Kaggle. On Kaggle, attach the dataset and enable GPU and Internet, then download the notebook's `export` folder to `outputs/kaggle_output/export/`. Evaluation figure generation needs that run's `results.csv`. The final command packages the checked-in LaTeX report, figures, and tables for Overleaf.

Launch the demo with `python -m app.gradio_app`. On the first detection, it downloads and verifies the release's `best.pt` if no local checkpoint exists. [GitHub Release v1.0.0](https://github.com/kevin1238874/CS406-Mask-Wearing-Detection/releases/tag/v1.0.0).

Tiny, occluded, and profile faces are harder to detect and localize. Improperly worn masks can be mislabeled as `with_mask`, and mask-like objects can trigger false positives. The external image check is qualitative. [Wikimedia image sources and licenses](manifests/external_images.json) · [App example attributions](app/examples/ATTRIBUTION.md).
