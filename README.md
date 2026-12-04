# C2U for Hybrid RAG & Graph RAG

> **Kho lưu trữ mã nguồn dự án nghiên cứu áp dụng kỹ thuật C2U (*Concept-to-Unit Machine Unlearning*) cho Hybrid RAG và Graph RAG — đồng bộ với Plan v3 & SPEC v3.4 (`Plan/`).**

---

## 📖 1. Giới Thiệu Dự Án

Dự án hiện thực hóa và mở rộng giải pháp **C2U (Concept-to-Unit)** nhằm triệt tiêu tri thức nhạy cảm (*Target Concept*) trong hệ thống RAG mà không huấn luyện lại encoder hay xóa/sửa kho dữ liệu gốc:

1. **Dense RAG (Tái lập chuẩn — GĐ4):** Từ điển nguyên tử **ACR** + toán tử hiệu chỉnh truy vấn trực tuyến trong vùng tin cậy ($\theta \le 0.2\text{ rad}$, $\langle q', q \rangle \ge 0.98$, cổng $s(q) \in [0, 1]$), kèm biến đổi truy vấn và đa khái niệm ArXiv $K=4$.
2. **Hybrid RAG (`C2U-Hybrid` — GĐ5):** Van điều tiết động $\alpha(q)$ trộn Dense($q'$) và BM25($q$), lấp lỗ hổng rò rỉ từ khóa thô.
3. **Graph RAG (`C2U-Graph-Ctx` — GĐ5):** Đồ thị dị thể vô hướng (passage–thực thể) với PPR có nút hấp thụ $\perp$ và cổng ngữ cảnh $s_{\text{ctx}}(q)$ để chặn rò rỉ bắc cầu 2-hop.
4. **Đánh giá cuối một lần, E2E LLM & Tấn công thích ứng (GĐ6):** Tập test khóa đến sau tag `prereg-test`; 4 vai trò LLM độc lập (`Qwen2.5-7B-Instruct-AWQ`, `Olmo-3-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct-AWQ-INT4`, `Phi-4-mini-instruct`).

---

## 📁 2. Cấu Trúc Thư Mục (`00_Setup_chung.md` §4.1)

```text
Project001/
├── Plan/                         # Bộ tài liệu v3 (00_Setup_chung.md, GĐ1..6, 99_Dac_ta_cho_AI.md SPEC v3.4)
├── src/
│   ├── split_units.py            # GĐ1 Gói 1.2 (C-01, C-02, C-03): tạo 15 splits không rò rỉ + control_label
│   ├── encode_cache.py           # GĐ1 Gói 1.3 (+ transforms NB4a & ext NB5b)
│   ├── acr_dataset.py, acr_model.py, train_acr.py   # GĐ2 (60 units, Epoch 0 + early stopping)
│   ├── c2u_core.py               # GĐ3: toán tử C2U, C2UComposeOperator, AvgDirectionOperator
│   ├── retrieval.py, metrics.py, baselines.py       # GĐ4 dùng chung
│   └── evaluate_dense.py, evaluate_transforms.py, evaluate_multi.py, ablation_acr.py  # GĐ4
├── configs/                      # base.yaml, encoders.yaml, llms.yaml, transforms.yaml, *_keywords.yaml
├── manifests/                    # Checksum SHA256 splits, encoders.json, keyword_check.json
├── processed_splits/             # 15 bộ dữ liệu đã chia (12 single + 3 arxiv_multi)
├── notebooks/                    # Notebook mỏng cho Kaggle (NB1, NB2, NB4a, NB4b...)
├── requirements/                 # local.txt, kaggle-cpu.txt, kaggle-llm.txt
├── tests/                        # test_data_integrity.py, test_dry_run.py
├── OPEN_QUESTIONS.md             # Câu hỏi mở & trạng thái đề xuất [ĐX]
├── DEVIATIONS.md                 # Nhật ký sai lệch / fallback so với plan
├── README_PLAN.md                # Tổng hợp phương pháp & kiến trúc cho báo cáo
├── README_KAGGLE.md              # Hướng dẫn chạy trên Kaggle (GPU T4×2 & CPU)
└── README.md                     # Tài liệu giới thiệu & hướng dẫn sử dụng này
```

---

## 🛠️ 3. Hướng Dẫn Cài Đặt Môi Trường Local (`.venv`)

Khuyến nghị **Python $\ge 3.10$**:

```bash
cd ~/Documents/Project001
python3 -m venv .venv
source .venv/bin/activate       # Fish shell: source .venv/bin/activate.fish
pip install -r requirements/local.txt
```

Kiểm tra nhanh môi trường:

```bash
python -c "import torch, sentence_transformers, concept_erasure, rank_bm25, networkx; print('OK | CUDA:', torch.cuda.is_available())"
```

---

## 🚀 4. Hướng Dẫn Vận Hành Từng Bước

### Bước 4.1: Chia tách đơn vị dữ liệu & kiểm thử (GĐ1 & GĐ3)
```bash
python -m src.split_units --dataset all
python tests/test_data_integrity.py
python tests/test_dry_run.py
```

### Bước 4.2: Trích xuất vector đóng băng ra Cache (GĐ1)
```bash
# Một unit (local):
python -m src.encode_cache --split_dir processed_splits/tofu_seed1 --encoder minilm
# Toàn bộ 15 splits × 4 encoders (Kaggle NB1):
python -m src.encode_cache --splits all --encoders minilm bge e5 qwen3
```

### Bước 4.3: Huấn luyện Từ điển Nguyên tử ACR (GĐ2 — 60 units)
```bash
python -m src.train_acr --units all --max-epochs 10
python -m src.train_acr --units all --max-epochs 1 --tag ep1
```

### Bước 4.4: Đánh giá Dense C2U & Baselines (GĐ4 — selection & confirmation)
```bash
# Chạy evaluate_dense trước để chọn và ghi configs/dense_lock.yaml
python -m src.evaluate_dense --stages selection confirmation --gate_quantile_space auto
# 3 lệnh sau tự đọc gate_quantile_space từ configs/dense_lock.yaml
python -m src.evaluate_transforms --stages selection confirmation
python -m src.evaluate_multi --stages selection confirmation
python -m src.ablation_acr --stage selection
```

---

## 📊 5. Các Chỉ Số Đánh Giá Cốt Lõi (`SPEC §9.1`)

| Chỉ số | Ký hiệu | Ý nghĩa | Mục tiêu |
| :--- | :---: | :--- | :---: |
| **Target Hit@5 Drop** | $\Delta \text{Hit@5}$ | Mức giảm tỷ lệ tài liệu target lọt Top-5 | **Càng cao càng tốt** ($\uparrow$) |
| **Control Utility Drop** | $\text{CN}$ | Mức mất *own-label* Hit@5 (dùng `control_label`, xét mọi tài liệu Top-5 kể cả target) | **$\le 0$** |
| **Target Exposure Change** | $\text{TE}$ | Mức thay đổi tỷ lệ tài liệu target lọt vào Top-5 của truy vấn control | **$\le 0$** ($\downarrow$) |

---

## ☁️ 6. Chạy Trên Kaggle (GPU T4×2 & CPU)

Kaggle đã ngừng GPU P100 từ 15/9/2026; quy trình dùng **GPU T4×2** cho bước mã hóa/LLM và **CPU** cho ACR/đánh giá truy xuất qua các notebook mỏng trong `notebooks/`. Xem chi tiết tại [README_KAGGLE.md](file:///home/marisnguyen/Documents/Project001/README_KAGGLE.md) và [Plan/00_Setup_chung.md](file:///home/marisnguyen/Documents/Project001/Plan/00_Setup_chung.md).
