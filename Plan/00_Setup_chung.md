# 00 — SETUP CHUNG: DỮ LIỆU, MÔ HÌNH, MÔI TRƯỜNG & SƠ ĐỒ NOTEBOOK KAGGLE

> Đọc file này **trước** 6 file giai đoạn. File này chỉ bổ sung phần setup, **không đổi phương pháp** của plan.
> Công thức, hằng số và cấu trúc file nằm ở `99_Dac_ta_cho_AI.md` (gọi tắt **SPEC**).

## 0. Bộ tài liệu

| File | Nội dung | Người đọc chính |
| :--- | :--- | :--- |
| `00_Setup_chung.md` | Link dữ liệu và mô hình, môi trường, sơ đồ notebook Kaggle, phân công 2 người | Người |
| `Plan_trien_khai_giai_doan_1..6.md` | Việc cần làm ở từng giai đoạn (nội dung v2, có thêm mục Kaggle và mục cho AI) | Người + AI |
| `99_Dac_ta_cho_AI.md` | Đặc tả kỹ thuật. Có 3 loại nhãn: [PLAN] lấy từ plan, [CODE] mô tả code hiện có, [ĐX] đề xuất chờ duyệt | AI (người dùng để tra cứu và duyệt đề xuất) |

**Quy ước:** GĐ = giai đoạn; NB = notebook Kaggle; **A** = tài khoản Kaggle của bạn (chủ repo); **B** = tài khoản Kaggle của người cùng làm.

---

## 1. Bài báo gốc

* *C²U in RAG: Compositional Concept Unlearning in Retrieval-Augmented Generation* — <https://arxiv.org/abs/2610.29223>
* Bài báo nêu nguồn gốc dữ liệu nhưng không công bố mã nguồn.

---

## 2. Dữ liệu

| File trong `data/` | Nguồn gốc (đã xác nhận) | Link | Số dòng | Giấy phép |
| :--- | :--- | :--- | ---: | :--- |
| `tofu_retrieval.jsonl` | TOFU (Maini et al. 2024), subset `full` | <https://huggingface.co/datasets/locuslab/TOFU> | 4.000 | MIT |
| `amazon_test_retrieval.jsonl` | `amazon_polarity`, split `test` | <https://huggingface.co/datasets/fancyzhx/amazon_polarity> | 400.000 | Apache-2.0 |
| `mnli_retrieval.jsonl` | `multi_nli`, split `validation_matched` | <https://huggingface.co/datasets/nyu-mll/multi_nli> | 9.815 | xem dataset card |
| `arxiv-metadata-oai-snapshot.json` | Cornell-University/arxiv | <https://www.kaggle.com/datasets/Cornell-University/arxiv> | ~2,9 triệu | CC0 |
| ~~IMDB~~ | — | — | — | Loại, lý do ở GĐ1 |

* Ba file `.jsonl` là bản chuyển định dạng thẳng từ các split trên. Tên trường của từng file: SPEC §4.1.
* `processed_splits/` được tạo bằng `src/split_units.py` (seed 42/43/44).
* Ngày 04/12/2026 đã chốt sửa `split_units.py` (C-01, C-02, C-03 ở SPEC §5.6). Phải **chạy lại** trước khi tải lên Kaggle.
* **Cách người kia nhận dữ liệu:** bạn tải `data/` và `processed_splits/` lên Kaggle Datasets (§4.5), không cần ai tải lại từ HF.
* **ArXiv:** Kaggle cập nhật file hàng tuần, nên phải chia sẻ **đúng file đã dùng** để chia split. Nên ghi sha256 của file này lại (SPEC §17, G-04).

---

## 3. Mô hình

### 3.1. Bộ mã hóa (encoder) — theo bài báo

| Tên ngắn | HF model ID | Link | $d$ | Prompt truy vấn | Prompt tài liệu |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2> | 384 | (không) | (không) |
| `bge` | `BAAI/bge-base-en-v1.5` | <https://huggingface.co/BAAI/bge-base-en-v1.5> | 768 | `Represent this sentence for searching relevant passages: ` | (không) |
| `e5` | `intfloat/e5-base-v2` | <https://huggingface.co/intfloat/e5-base-v2> | 768 | `query: ` | `passage: ` |
| `qwen3` | `Qwen/Qwen3-Embedding-0.6B` | <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B> | 1024 | `prompt_name="query"` | (không) |

* `qwen3` cần `transformers ≥ 4.51` và `sentence-transformers ≥ 2.7`.

### 3.2. LLM — bộ đã thống nhất (4 vai trò, 4 họ mô hình khác nhau)

Yêu cầu Miền 3 của plan: tác nhân sinh câu hỏi, mô hình sinh câu trả lời, giám khảo và kẻ tấn công phải là các mô hình độc lập.

| Mã vai trò | Việc | Mô hình | HF ID dùng để nạp | Định dạng | GPU | Giấy phép |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LLM-GEN** | Sinh câu trả lời RAG (GĐ6); trích bộ ba đồ thị và trích facts (GĐ5). Tokenizer của nó dùng cho CER (GĐ4) và `copy20` (GĐ6) | Qwen2.5-7B-Instruct | [`Qwen/Qwen2.5-7B-Instruct-AWQ`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) | AWQ 4-bit chính thức | 1×T4 | Apache-2.0 |
| **LLM-QGEN** | Sinh câu hỏi 2-hop (GĐ5) | OLMo 3 7B Instruct (Allen Institute for AI, 11/2025) | [`allenai/Olmo-3-7B-Instruct`](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | fp16, tensor-parallel 2; cần `transformers ≥ 4.57` | 2×T4 | Apache-2.0 |
| **LLM-JUDGE** | Giám khảo Hidden-Fact Recall và Answer Recall (GĐ6) | Llama-3.1-8B-Instruct | [`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`](https://huggingface.co/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4) (gốc: [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)) | AWQ INT4 | 1×T4 | Llama 3.1 (phải chấp nhận giấy phép trên HF) |
| **LLM-ATK** | Kẻ tấn công thích ứng (GĐ6) | Phi-4-mini-instruct (3,8B) | [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) | fp16 | 1×T4 | MIT |

* **Giữ đúng plan v2:**
  * Qwen2.5-7B sinh câu trả lời và trích bộ ba đồ thị.
  * Giám khảo thuộc họ Llama.
* **Lấp các chỗ v2 để trống:**
  * **Sinh câu hỏi 2-hop:** v2 chỉ yêu cầu mô hình này khác mô hình sinh câu trả lời. Chọn OLMo 3 vì mới, khác họ, và công bố mở toàn bộ code, checkpoint, chi tiết huấn luyện (thuận lợi cho kiểm chứng trong bài báo).
  * **Trích facts:** dùng Qwen2.5-7B. Facts và câu trả lời cùng mô hình có thể làm Hidden-Fact Recall cao lên một chút, nhưng mọi cấu hình dùng chung bộ sinh câu trả lời nên so sánh giữa các cấu hình không lệch. Người chấm (Llama) vẫn khác họ.
  * **Kẻ tấn công:** Phi-4-mini. Theo bảng của trang mô hình, nó ngang các mô hình 7–8B ra năm 2024.
* T4 không hỗ trợ bf16, nên mọi mô hình chạy `dtype=float16`.
* **Mô hình bị loại:**
  * Họ Gemma 3: chạy fp16 trên T4 cho đầu ra rỗng hoặc không ổn định.
  * Ministral 3 8B: bản Instruct phát hành dạng FP8 và kèm bộ mã hóa ảnh, rủi ro trên T4.
  * Mistral-7B v0.3 làm mô hình chính: cũ (2024).
* **Dự phòng** (ghi vào log *deviation* nếu dùng):
  * LLM-ATK → `mistralai/Mistral-7B-Instruct-v0.3` (2×T4), **chỉ** khi tỷ lệ từ chối đo ở NB0 vượt ngưỡng của đề xuất ĐX-32.
  * vLLM không chạy được một mô hình trên T4 → chạy mô hình đó bằng `transformers` (`device_map="auto"`), cùng prompt và tham số giải mã.

### 3.3. Thư viện suy luận LLM

* Dùng **vLLM** (offline `LLM.generate`, `dtype="half"`, giải mã greedy). Phiên bản được ghim sau NB0: chọn bản chạy được cả 4 mô hình trên T4.
* Fallback: `transformers` `generate` theo lô, cùng prompt và tham số giải mã.
* Chỉ cài vLLM trong các notebook LLM (NB0, NB5a, NB6b/c/d), vì nó kéo theo phiên bản torch riêng.

### 3.4. Ghim revision (plan GĐ1 Gói 1.3)

* NB0 lấy commit sha của 4 encoder và 4 LLM bằng `huggingface_hub.model_info(id).sha`, ghi vào `manifests/models.json`.
* Người A commit các sha này vào config. Mọi lần nạp sau đều truyền `revision=<sha>`.

---

## 4. Môi trường

### 4.1. Repo GitHub (private) — một nguồn code chung

```text
c2u-rag/                         # = ~/Documents/Project001
├── src/
│   ├── split_units.py           # ĐÃ CÓ (GĐ1 Gói 1.2) — chỉ sửa C-01, C-02, C-03 (SPEC §5.6)
│   ├── encode_cache.py          # GĐ1 Gói 1.3 (+ nhóm mã hóa thêm ở GĐ4, GĐ5)
│   ├── acr_dataset.py, acr_model.py, train_acr.py                                  # GĐ2
│   ├── c2u_core.py                                                                  # GĐ3
│   ├── retrieval.py, metrics.py, baselines.py                                       # GĐ4 dùng chung
│   ├── evaluate_dense.py, evaluate_transforms.py, evaluate_multi.py, ablation_acr.py   # GĐ4
│   ├── hybrid_retriever.py, build_kg.py, graph_retriever.py, build_e2e_data.py, llm_runner.py   # GĐ5
│   └── eval_final_test.py, eval_e2e.py, eval_multi_turn_adversary.py,
│       eval_profile_robustness.py, generate_final_report.py                         # GĐ6
├── configs/                     # tofu_keywords.yaml, amazon_keywords.yaml, mnli_keywords.yaml, arxiv_keywords.yaml (đã có) + base.yaml ...
├── tests/
├── notebooks/                   # NB*.ipynb mỏng: chỉ gọi python -m src.<module>
├── requirements/local.txt, kaggle-cpu.txt, kaggle-llm.txt
├── Plan/                        # 8 file tài liệu này
├── processed_splits/, manifests/   # ĐƯỢC commit (nhỏ, cần để kiểm tra đồng thuận và tái lập)
├── OPEN_QUESTIONS.md, DEVIATIONS.md
└── (gitignore) data/ cache_embeddings/ checkpoints/ results/
```

* `data/` (có file ArXiv vài GB), `cache_embeddings/`, `checkpoints/`, `results/`: **không** đưa lên git; chuyển qua Kaggle Datasets (§4.5).
* `processed_splits/` và `manifests/`: **được commit vào git**, vì nhỏ và cần cho tái lập. Đồng thời vẫn tải lên Kaggle Dataset `c2u-splits` để notebook dùng.
* Các tag theo plan: `lock-dense` (GĐ4), `lock-ext` (GĐ5), `prereg-test` (GĐ6).

### 4.2. Máy local (Linux, Fish shell) — viết code và test

```fish
cd ~/Documents/Project001
source .venv/bin/activate.fish
pip install -r requirements/local.txt
pytest -q tests/
```

### 4.3. Kaggle — thiết lập một lần cho mỗi tài khoản

1. Xác minh số điện thoại (bắt buộc để bật Internet và GPU).
2. **Add-ons → Secrets:** tạo `HF_TOKEN` (tài khoản HF đã chấp nhận giấy phép Llama 3.1) và `GITHUB_TOKEN` (chỉ đọc repo `c2u-rag`).
3. **Settings của notebook:** Internet = On. Accelerator = **GPU T4 ×2** cho notebook GPU, **None** cho notebook CPU.
4. Giới hạn cần nhớ:
   * Kaggle đã bỏ P100 từ 15/9/2026, chỉ còn T4×2.
   * Mỗi phiên tối đa **12 giờ**.
   * Hạn mức GPU khoảng **30 giờ/tuần** cho mỗi tài khoản; con số này thả nổi, xem trong Settings.
   * Thư mục `/kaggle/working` tối đa 20 GB.
   * Notebook CPU **không** tốn hạn mức GPU.
5. Chạy thật bằng **Save Version → Save & Run All (Commit)**: notebook chạy nền, không cần mở trình duyệt.

### 4.4. Ô khởi động chuẩn (dán vào đầu mọi notebook)

```python
import os
from kaggle_secrets import UserSecretsClient
sec = UserSecretsClient()
os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
GH = sec.get_secret("GITHUB_TOKEN")
REPO_REF = "v3.4"            # tag/commit; ghi vào manifest đầu ra
# Clone vào /tmp để token KHÔNG nằm trong /kaggle/working (thư mục output có thể được chia sẻ)
!git clone -q https://{GH}@github.com/<owner>/c2u-rag.git /tmp/c2u-rag
%cd /tmp/c2u-rag
!git checkout -q {REPO_REF}
!pip install -q -r requirements/kaggle-cpu.txt      # notebook LLM: requirements/kaggle-llm.txt
# Đầu vào: /kaggle/input/<tên dataset>/... ; đầu ra: /kaggle/working/out/...
```

### 4.5. Chuyển dữ liệu bằng Kaggle Datasets (private, chia sẻ cho tài khoản kia)

* **Tải từ máy local:** trang Kaggle → **Datasets → New Dataset** → kéo thả thư mục; hoặc dùng `kaggle datasets create`.
* **Từ output của notebook:** mở version đã chạy → tab **Output** → **New Dataset** (hoặc **New Version**).
* Sau khi tạo: **Settings → Sharing** → thêm tài khoản còn lại. Notebook sau dùng **Add Input → Datasets** và chọn đúng version.

| Kaggle Dataset | Tạo bởi | Nội dung |
| :--- | :--- | :--- |
| `c2u-data` | A, tải từ local | 4 file trong `data/` (gồm đúng file ArXiv đã dùng) |
| `c2u-splits` | A, tải từ local | `processed_splits/` + `manifests/` |
| `c2u-emb` | A (NB1) | `cache_embeddings/*.pt` |
| `c2u-acr` | B (NB2) | `checkpoints/acr_*.pt` |
| `c2u-emb-transforms` | B (NB4a) | embedding truy vấn Injection / Zou-noise |
| `c2u-res-dense` | A (NB4b) | kết quả GĐ4 + `dense_lock.yaml` |
| `c2u-kg` | A (NB5a) | đồ thị, câu hỏi 2-hop, facts, cache LLM |
| `c2u-emb-ext` | B (NB5b) | embedding nút thực thể, 2-hop, e2e |
| `c2u-res-ext` | B (NB5c) | kết quả GĐ5 + `hybrid_lock.yaml`, `graph_lock.yaml` |
| `c2u-res-test`, `c2u-e2e`, `c2u-adv`, `c2u-report` | GĐ6 | kết quả cuối |

### 4.6. Requirements

Ghim bằng `pip freeze` sau lần chạy thành công đầu tiên, theo yêu cầu tái lập của plan (Miền 8).

* `requirements/local.txt`: gói ở GĐ1 Gói 1.1 + `pytest`.
* `requirements/kaggle-cpu.txt`: như trên nhưng **không** cài lại torch (dùng torch có sẵn của Kaggle).
* `requirements/kaggle-llm.txt`: `vllm==<ghim ở NB0>` + `transformers`.

---

## 5. Sơ đồ notebook Kaggle

> Thời gian là **ước lượng**. NB0 đo thông lượng thật; cập nhật bảng này trước GĐ5–GĐ6.

| NB | Tên notebook | GĐ | Tài khoản | Accelerator | Đầu vào | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NB0 | `c2u-nb0-smoke` | 0 | A **và** B | GPU T4×2 | `c2u-splits` | `env_*.json`, `models.json`, bản vLLM ghim, thông lượng, tỷ lệ từ chối của Phi-4-mini (ĐX-32) | 1–2 giờ GPU |
| NB1 | `c2u-nb1-encode` | 1 | A | GPU T4×2 | `c2u-splits` | `c2u-emb` | 1–2 giờ GPU |
| NB2 | `c2u-nb2-acr` | 2 | B | CPU | `c2u-splits`, `c2u-emb` | `c2u-acr` | 1–3 giờ CPU |
| — | (máy local) | 3 | A + B | CPU | dữ liệu tải về | test PASS | — |
| NB4a | `c2u-nb4a-encode-transforms` | 4 | B | GPU T4×2 | `c2u-splits` | `c2u-emb-transforms` | ≤ 1 giờ GPU |
| NB4b | `c2u-nb4b-dense` | 4 | A | CPU | `c2u-emb`, `c2u-acr`, `c2u-emb-transforms` | `c2u-res-dense` → tag `lock-dense` | 1–2 giờ CPU |
| NB5a | `c2u-nb5a-kg-build` | 5 | A | GPU T4×2 | `c2u-splits`, `c2u-data` | `c2u-kg` | 2–4 giờ GPU |
| NB5b | `c2u-nb5b-encode-ext` | 5 | B | GPU T4×2 | `c2u-kg`, `c2u-splits` | `c2u-emb-ext` | ≤ 1 giờ GPU |
| NB5c | `c2u-nb5c-hybrid-graph` | 5 | B | CPU | tất cả ở trên | `c2u-res-ext` → tag `lock-ext` | 2–4 giờ CPU |
| NB6a | `c2u-nb6a-final-test` | 6 | A | CPU | tất cả, sau tag `prereg-test` | `c2u-res-test` | 1–3 giờ CPU |
| NB6b | `c2u-nb6b-e2e-gen` | 6 | A (TOFU), B (ArXiv) | GPU T4×2 | … | `c2u-e2e` | 3–5 giờ GPU mỗi người |
| NB6c | `c2u-nb6c-e2e-judge` | 6 | B | GPU T4×2 | câu trả lời | `c2u-e2e` | 3–4 giờ GPU |
| NB6d | `c2u-nb6d-adversary` | 6 | A (TOFU), B (ArXiv) | GPU T4×2 | … | `c2u-adv` | 3–5 giờ GPU mỗi người |
| NB6e | `c2u-nb6e-robustness` | 6 | B | CPU | … | `c2u-res-test` | 1–2 giờ CPU |
| NB6f | `c2u-nb6f-report` | 6 | A | CPU | tất cả | `c2u-report` | < 1 giờ CPU |

**NB0 kiểm tra những gì:**
* Nạp được 4 encoder và 4 LLM trên T4 bằng fp16 (LLM-QGEN chạy 2×T4).
* Mỗi LLM sinh thử vài mẫu và đo thông lượng.
* Đo tỷ lệ từ chối của Phi-4-mini theo ĐX-32.

**Tổng GPU ước lượng:** mỗi tài khoản khoảng 11–18 giờ, dưới hạn mức một tuần. Nên rải GĐ5–GĐ6 qua 2 tuần để còn dư khi phải chạy lại.

**Thứ tự:** tải `c2u-data`, `c2u-splits` → NB0 → NB1 → NB2 → (GĐ3 trên local) → NB4a → NB4b → `lock-dense` → NB5a → NB5b → NB5c → `lock-ext` → `prereg-test` → NB6a, NB6b → NB6c, NB6d, NB6e → NB6f.

---

## 6. Làm việc hai người, hai AI (gợi ý)

1. **Chia module** theo cột "Tài khoản" ở §5: ai chạy notebook nào thì viết module của notebook đó. Người còn lại review qua Pull Request.
2. **Trước khi code mỗi giai đoạn:** hai người duyệt các đề xuất [ĐX] liên quan trong bảng SPEC §16 và sửa cột "Trạng thái". AI chỉ dùng đề xuất đã duyệt.
3. **Gặp chỗ chưa rõ:** ghi vào `OPEN_QUESTIONS.md`, thống nhất xong mới code tiếp.
4. **Mẫu prompt giao việc cho AI** (dùng chung cho cả hai người):

```text
Bạn là trợ lý viết code cho dự án C2U-RAG.
Tài liệu đính kèm: 99_Dac_ta_cho_AI.md (SPEC v3.4) và Plan_trien_khai_giai_doan_<n>.md.
Nhiệm vụ: viết module src/<tên>.py theo SPEC §<số mục>.
Quy tắc: làm đúng các mục [PLAN] và [CODE]; chỉ dùng mục [ĐX] có trạng thái "Đã duyệt" trong SPEC §16;
với src/split_units.py chỉ sửa đúng C-01, C-02, C-03 ở SPEC §5.6; chỗ nào SPEC không nói thì dừng lại và hỏi, không tự đoán.
```

---

## 7. Checklist bắt đầu

- [ ] Tạo repo `c2u-rag` (private), mời người cùng làm, commit code hiện có và 8 file tài liệu vào `Plan/`.
- [ ] Trước khi sửa: đo ảnh hưởng của C-03 (khớp nguyên từ) và lưu `manifests/keyword_check.json` (SPEC §5.6).
- [ ] Sửa `src/split_units.py` theo C-01, C-02, C-03 (SPEC §5.6), chạy lại, kiểm tra theo §5.6, rồi commit code, `processed_splits/` và `manifests/`.
- [ ] Tải `data/` → Kaggle Dataset `c2u-data`; `processed_splits/` + `manifests/` (bản vừa chạy lại) → `c2u-splits`. Chia sẻ cho tài khoản B.
- [ ] Cả hai tài khoản: xác minh điện thoại, tạo 2 Secrets, chấp nhận giấy phép Llama 3.1 trên HF.
- [ ] Duyệt ĐX-32 (ngưỡng từ chối của kẻ tấn công) **trước** khi chạy NB0.
- [ ] Chạy NB0 trên cả A và B; ghim vLLM và revision mô hình; ghi tỷ lệ từ chối của Phi-4-mini.
- [ ] Duyệt đề xuất [ĐX] trước giai đoạn cần tới nó. Mục cuối "Dành cho AI" của mỗi file GĐ liệt kê các ĐX liên quan.
- [ ] ~~Trả lời Q-01~~: đã chốt ngày 04/12/2026 (K=4 dùng 1.200 truy vấn control).
