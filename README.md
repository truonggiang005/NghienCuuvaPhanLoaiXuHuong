# So sánh BERT và LLM trên Dữ liệu Phân loại Xu hướng Mạng xã hội

Project so sánh hai hướng tiếp cận (**Fine-tuned BERT** vs. **LLM Zero-shot & Few-shot**) trên toàn bộ dữ liệu có nhãn bên trong file nén `Bộ dữ liệu nghiên cứu phân loại xu hướng.zip` (chỉ sử dụng văn bản và nhãn, bỏ qua ảnh).

## 1. Cấu trúc dữ liệu thực tế trong file `.zip`

Trong file nén gồm 2 bộ dữ liệu dự đoán độ phổ biến/xu hướng (đều chứa nhãn liên tục, không phải ViMACSA tiếng Việt):

1. **SMTPD (`basic_view_pn.csv`)**:
   - **282,481** dòng thô (**282,161** `video_id` duy nhất sau khử trùng lặp), 0 giá trị thiếu.
   - Văn bản đa ngôn ngữ (`zh`, `en/latin`, `ko`, `ru`, `ja`, `vi`): `title`, `tags`, `description`, `category` (15 danh mục làm `aspect`).
   - Nhãn gốc: chuỗi 30 ngày `Day 1`..`Day 30` -> tổng hợp bằng `mean(Day 1..Day 30)`.
2. **SMPD (`train_allmetadata_json.zip` & `test_allmetadata_json.zip`)**:
   - Tập train có nhãn: **305,613** mẫu (`Title`, `Alltags`, `Category`, `Subcategory`, `Concept` làm văn bản và `aspect`), nhãn gốc `train_label.txt`.
   - Tập test `test_allmetadata_json.zip` (180,581 mẫu) **không có nhãn gold**, nên không thể dùng cho đánh giá có giám sát.

### Quy chuẩn hóa thành bài toán phân loại chung (`prepare_data.py`)
- Toàn bộ **587,774** mẫu có nhãn từ SMTPD + SMPD được hợp nhất thành bảng thống nhất (`id`, `source`, `aspect`, `text`, `raw_score`, `gold`).
- Chia **80% train / 10% val / 10% test** phân tầng (`seed=42`).
- Ngưỡng chia 3 lớp cân bằng (`low`, `medium`, `high`) theo tertile được **fit riêng theo từng nguồn (`smtpd`, `smpd`) chỉ trên tập `train`** để tránh rò rỉ dữ liệu.
- Mặc định `bert_train.py` dùng **`bert-base-multilingual-cased`** (phù hợp dữ liệu đa ngôn ngữ, đồng bộ với baseline trong `SMTPD-main/smp_model.py`); vẫn hỗ trợ `--model-name vinai/phobert-base-v2` + `underthesea` khi chạy dữ liệu tiếng Việt.

## 2. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

Nếu máy có GPU NVIDIA, khuyến nghị cài bản PyTorch hỗ trợ CUDA phù hợp với driver trước khi chạy `bert_train.py`.

## 3. Hướng dẫn chạy từng bước

### Bước 1: Chuẩn bị dữ liệu & chia tập `data/splits/` (80/10/10, `seed=42`)

```bash
python prepare_data.py
```

Tùy chọn:
- `--zip-path <đường_dẫn_zip>` hoặc đặt biến môi trường `DATA_ZIP_PATH`
- `--force` để tạo lại splits nếu đã tồn tại

Đầu ra:
- `data/splits/train.csv`, `data/splits/val.csv`, `data/splits/test.csv`
- `data/splits/fewshot_examples.json` (5 ví dụ cân bằng nhãn lấy từ `train`)
- `data/splits/dataset_report.json`

### Bước 2: Huấn luyện và đánh giá baseline BERT (`bert_train.py`)

Chạy trên toàn bộ dữ liệu (hoặc thêm `--max-train-samples` / `--max-val-samples` / `--max-test-samples` nếu muốn chạy thử nghiệm nhanh có kiểm soát):

```bash
python bert_train.py --lr 2e-5 --batch-size 16 --epochs 4 --max-len 256 --seed 42
```

Đầu ra:
- `models/bert_best/` (checkpoint có `Macro-F1` cao nhất trên `val`)
- `predictions/bert_test.csv` (`id, text, aspect, gold, pred_bert`)
- `predictions/bert_metrics.json` (thời gian train, `ms/sample` suy luận, peak VRAM)

### Bước 3: Suy luận LLM Zero-shot và Few-shot (`llm_predict.py`)

Cấu hình biến môi trường (hoặc tạo file `.env` từ `.env.example`, không hardcode key):

```bash
# PowerShell
$env:LLM_API_KEY="sk-..."
$env:LLM_MODEL="gpt-4o-mini"
# Tùy chọn nếu dùng endpoint tương thích OpenAI (Gemini, OpenRouter, vLLM...)
$env:LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
```

Kiểm tra prompt trước (không gọi API):

```bash
python llm_predict.py --dry-run-prompts
```

Chạy cả 2 chế độ (dùng cache SQLite `cache/llm_cache.sqlite`, `temperature=0`, JSON ép nhãn, retry 1 lần nếu parse lỗi):

```bash
python llm_predict.py --mode both --match-predictions predictions/bert_test.csv
```

Đầu ra:
- `predictions/llm_zeroshot.csv` (`id, text, aspect, gold, pred_llm`)
- `predictions/llm_fewshot.csv` (`id, text, aspect, gold, pred_llm`)
- `predictions/llm_metrics.json` (thời gian, token, chi phí ước tính)

### Bước 4: Tổng hợp đánh giá & vẽ biểu đồ (`evaluate.py`)

```bash
python evaluate.py
```

Đầu ra:
- `results/summary.md` (bảng Accuracy, Macro-F1, F1 theo nhãn & aspect, McNemar test, 20 mẫu BERT sai/LLM đúng & ngược lại, bảng chi phí/tái lập, nhận xét)
- `results/evaluation_report.json`
- `results/bert_wrong_llm_right.csv`, `results/bert_right_llm_wrong.csv`
- `results/figures/cm_*.png` và `results/figures/model_comparison.png`
