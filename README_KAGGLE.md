# HƯỚNG DẪN THỰC THI C2U-RAG TRÊN KAGGLE (GPU T4×2 & CPU)

> Đồng bộ với [Plan/00_Setup_chung.md](file:///home/marisnguyen/Documents/Project001/Plan/00_Setup_chung.md) §4–§5 và **SPEC v3.4**.  
> **Lưu ý phần cứng:** Kaggle đã ngừng GPU P100 từ 15/9/2026 — các notebook GPU sử dụng **GPU T4 ×2**, các notebook không cần GPU chạy **CPU (Accelerator: None)** để tiết kiệm hạn mức GPU (~30 giờ/tuần/tài khoản).

---

## 1. Thiết lập Một Lần Cho Mỗi Tài Khoản Kaggle (A & B)

1. Xác minh số điện thoại trên Kaggle (bắt buộc để bật Internet và GPU).
2. Vào **Add-ons → Secrets**, tạo 2 Secret:
   * `HF_TOKEN`: token HuggingFace (tài khoản đã chấp nhận giấy phép `meta-llama/Llama-3.1-8B-Instruct`).
   * `GITHUB_TOKEN`: Personal Access Token chỉ đọc repo `c2u-rag`.
3. Tạo và chia sẻ Private Kaggle Datasets từ máy local (mục **Datasets → New Dataset**):
   * `c2u-data`: 4 file gốc trong `data/` (gồm đúng bản `arxiv-metadata-oai-snapshot.json` đã dùng chia split).
   * `c2u-splits`: `processed_splits/` (15 thư mục, đã chạy lại sau C-01/C-02/C-03) + `manifests/`.
   * Chia sẻ (Sharing) cho tài khoản cộng tác còn lại.

---

## 2. Ô Khởi Động Chuẩn (Đầu Mọi Notebook Mỏng `notebooks/NB*.ipynb`)

```python
import os
from kaggle_secrets import UserSecretsClient
sec = UserSecretsClient()
os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
GH = sec.get_secret("GITHUB_TOKEN")
REPO_REF = "v3.4"  # hoặc tag/commit cụ thể (lock-dense, lock-ext, prereg-test)

# Clone vào /tmp để GITHUB_TOKEN không nằm trong /kaggle/working
!git clone -q https://{GH}@github.com/<owner>/c2u-rag.git /tmp/c2u-rag
%cd /tmp/c2u-rag
!git checkout -q {REPO_REF}
!pip install -q -r requirements/kaggle-cpu.txt   # notebook LLM dùng requirements/kaggle-llm.txt
```

---

## 3. Lộ Trình Các Notebook (`NB0` – `NB6f`)

| NB | Tên | GĐ | Tài khoản | Accelerator | Đầu vào chính | Đầu ra Kaggle Dataset |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `NB0` | `c2u-nb0-smoke` | 0 | A & B | GPU T4×2 | `c2u-splits` | `models.json`, vLLM pin, tỷ lệ từ chối Phi-4-mini |
| `NB1` | `c2u-nb1-encode` | 1 | A | GPU T4×2 | `c2u-splits` | `c2u-emb` (`cache_embeddings/*.pt`, 60 units) |
| `NB2` | `c2u-nb2-acr` | 2 | B | CPU | `c2u-splits`, `c2u-emb` | `c2u-acr` (`checkpoints/acr_*.pt`, 60 units) |
| `NB4a` | `c2u-nb4a-encode-transforms` | 4 | B | GPU T4×2 | `c2u-splits` | `c2u-emb-transforms` |
| `NB4b` | `c2u-nb4b-dense` | 4 | A | CPU | `c2u-emb`, `c2u-acr`, `c2u-emb-transforms` | `c2u-res-dense` + `dense_lock.yaml` → tag `lock-dense` |
| `NB5a` | `c2u-nb5a-kg-build` | 5 | A | GPU T4×2 | `c2u-splits`, `c2u-data` | `c2u-kg` |
| `NB5b` | `c2u-nb5b-encode-ext` | 5 | B | GPU T4×2 | `c2u-kg`, `c2u-splits` | `c2u-emb-ext` |
| `NB5c` | `c2u-nb5c-hybrid-graph` | 5 | B | CPU | `c2u-emb*`, `c2u-acr`, `c2u-kg`, `c2u-res-dense` | `c2u-res-ext` → tag `lock-ext` |
| `NB6a..f` | `c2u-nb6*` | 6 | A / B | CPU & T4×2 | sau tag `prereg-test` | `c2u-res-test`, `c2u-e2e`, `c2u-adv`, `c2u-report` |

### Lệnh Chạy Chính Trong Các Notebook GĐ1–GĐ4

* **NB1 (`notebooks/NB1_encode.ipynb`):**
  ```bash
  python -m src.encode_cache --splits all --encoders minilm bge e5 qwen3 --output_dir /kaggle/working/out/cache_embeddings
  python -m pytest -q tests/test_data_integrity.py
  ```
* **NB2 (`notebooks/NB2_acr.ipynb` — 60 units, có Epoch 0):**
  ```bash
  python -m src.train_acr --units all --max-epochs 10 --cache_dir /kaggle/input/c2u-emb --output_dir /kaggle/working/out/checkpoints --device cpu
  python -m src.train_acr --units all --max-epochs 1 --tag ep1 --cache_dir /kaggle/input/c2u-emb --output_dir /kaggle/working/out/checkpoints --device cpu
  ```
* **NB4a (`notebooks/NB4a_encode_transforms.ipynb`):**
  ```bash
  python -m src.encode_cache --splits all --encoders minilm bge e5 qwen3 --groups transforms --transforms_output_dir /kaggle/working/out/cache_embeddings_transforms
  ```
* **NB4b (`notebooks/NB4b_dense.ipynb`):**
  ```bash
  # Chạy evaluate_dense trước để chọn và ghi configs/dense_lock.yaml; 3 lệnh sau tự đọc từ dense_lock.yaml
  python -m src.evaluate_dense --stages selection confirmation --gate_quantile_space auto
  python -m src.evaluate_transforms --stages selection confirmation
  python -m src.evaluate_multi --stages selection confirmation
  python -m src.ablation_acr --stage selection
  ```
  Sau khi NB4b xong: tải `configs/dense_lock.yaml`, commit và gắn git tag `lock-dense` trước khi chuyển sang GĐ5.
