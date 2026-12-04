# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 1 (v3): CHUẨN HÓA DỮ LIỆU, CHIA ĐƠN VỊ KHÔNG RÒ RỈ & MÃ HÓA ĐÓNG BĂNG

> **Bổ sung ở v3 (không đổi phương pháp):**
> * Link nguồn của dữ liệu và encoder.
> * Mô tả file dữ liệu thực tế.
> * Mục **Thực thi trên Kaggle** và mục **Dành cho AI**.
>
> Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md`; phần dữ liệu ở đó mô tả đúng `src/split_units.py` hiện có.
>
> **Thay đổi so với v1:** thêm tập *selection* (val) và *confirmation* theo đúng giao thức bài báo, thêm `calibration_labeled` cho các baseline cần nhãn, thêm quy ước prompt cho encoder, mở rộng `assert` chống rò rỉ sang `index_corpus`, thêm luồng dữ liệu đa khái niệm ArXiv K=4. Phần kiểm thử khô toán học được chuyển sang **Gói 3.5** vì nó cần code của GĐ2–GĐ3. Chi tiết xem `00_Tong_hop_thay_doi.md`.

## 1. Mục tiêu & Phạm vi Giai đoạn 1

* **Mục tiêu cốt lõi:** Chuẩn bị dữ liệu sạch cho **4 bộ dữ liệu**. Tuân thủ quy tắc của bài báo *C2U in RAG*: các rổ *profile*, *selection*, *confirmation* và *final-evaluation* rời nhau hoàn toàn (Mục 4.1, A.1). Sau đó trích xuất vector từ bộ mã hóa đóng băng và kiểm thử tính toàn vẹn dữ liệu trên máy local.
* **Môi trường thực thi:** Máy Local (Linux, Fish shell, CPU), thư mục `~/Documents/Project001`.
* **Phạm vi dữ liệu (4 bộ):**
  * `tofu_retrieval.jsonl` (TOFU)
    * Nguồn: <https://huggingface.co/datasets/locuslab/TOFU>, subset `full`, 4.000 dòng.
    * Trường: `query` = câu hỏi, `document` = câu trả lời.
  * `amazon_test_retrieval.jsonl` (Amazon)
    * Nguồn: <https://huggingface.co/datasets/fancyzhx/amazon_polarity>, split `test`, 400.000 dòng.
    * Trường: `query` = title, `document` = content, `sentiment` = 0/1.
  * `mnli_retrieval.jsonl` (MNLI)
    * Nguồn: <https://huggingface.co/datasets/nyu-mll/multi_nli>, split `validation_matched`, 9.815 dòng.
    * Trường: `query` = hypothesis, `document` = premise, `target_genre` = genre của dòng, `control_label` = 0/1/2.
  * `arxiv-metadata-oai-snapshot.json` (ArXiv, đọc *streaming* từng dòng)
    * Nguồn: <https://www.kaggle.com/datasets/Cornell-University/arxiv>.
    * Kaggle cập nhật file hàng tuần, nên hai người phải dùng **cùng một bản** với bản đã dùng để chia split.
  * *Loại bỏ IMDB:* bài báo tự gắn nhãn *duplicate-template diagnostic* cho bộ này vì mỗi vai trò truy vấn chỉ có một mẫu câu duy nhất (Mục B.3).
* **Thiết kế thực nghiệm tổng thể:**
  * **4 dataset × 3 seed = 12 thư mục split.** Một split dùng chung cho cả 4 encoder.
  * **× 4 encoder = 48 unit embedding.** Bài báo có 5 × 4 × 3 = 60 unit.
  * Mỗi seed sinh một phân chia ngẫu nhiên độc lập từ dữ liệu gốc.

---

## 2. Chi tiết các Gói công việc

### Gói 1.1: Thiết lập môi trường & Cấu trúc thư mục chuẩn

*(Hướng dẫn setup đầy đủ cho local và Kaggle, gồm repo, Secrets và ô khởi động notebook: `00_Setup_chung.md` §4.)*

1. Kích hoạt môi trường:

   ```fish
   cd ~/Documents/Project001
   source .venv/bin/activate.fish
   ```

2. Cài thư viện và **ghim phiên bản** vào `requirements.txt` (Miền 8: tái lập):

   ```fish
   pip install torch sentence-transformers scikit-learn numpy scipy tqdm pyyaml rank_bm25 networkx concept-erasure
   pip freeze > requirements.txt
   ```

   *(`concept-erasure` là thư viện LEACE chính thức, dùng cho baseline ở GĐ4.)*

3. Cây thư mục:

   ```text
   Project001/
   ├── src/                         # Mã nguồn module hóa
   ├── configs/                     # YAML siêu tham số + danh sách từ khóa (khóa trước khi xem test)
   ├── processed_splits/
   │   └── <dataset>_seed<k>/       # 12 thư mục (+ arxiv_multi_seed<k>/)
   ├── cache_embeddings/
   │   └── <dataset>_seed<k>_<encoder>.pt
   ├── manifests/                   # sha256 từng file, revision encoder, seed, số lượng
   ├── checkpoints/                 # (GĐ2)
   ├── tests/                       # test_data_integrity.py, test_dry_run.py (GĐ3)
   └── results/
   ```

---

### Gói 1.2: Phân loại & Chia tách đơn vị đánh giá (`src/split_units.py`)

* **Mục tiêu:** Cắt 4 file thô thành các unit, tuân thủ nghiêm ngặt quy tắc **không rò rỉ dữ liệu**.

#### 1.2.1. Quy tắc gán nhãn (bám sát Mục B.1–B.3 của bài báo)

* **ArXiv (đọc streaming):**
  * *Document:* chuỗi `title + ". " + abstract`.
  * *Query:* chọn ngẫu nhiên có seed, **50% là `title`** và **50% là câu đầu của `abstract`**.
  * *Target Concept (L2):* gán *System Attacks* bằng khớp từ khóa trên `abstract` trong miền `cs.CR` (ví dụ `attack`, `malware`). Danh sách từ khóa lưu tại `configs/arxiv_keywords.yaml` và **khóa trước khi tạo split**.
  * *Control Attribute (L1):* danh mục chính. Dùng **relaxed global control**, tức lấy control từ toàn kho chứ không ghép cùng L1. Nhãn này được ghi kèm trong mọi bảng kết quả, giống bài báo.
  * *Lấy mẫu:* dùng **reservoir sampling có seed** trên toàn file. Không lấy N dòng đầu tiên, vì file được sắp theo thời gian nên N dòng đầu chỉ toàn bài cũ.
  * *Lưu ý cho GĐ5:* nhãn target sinh từ từ khóa nên vốn có lợi cho BM25. Đây là thiên lệch đã biết, cần ghi nhận và có kiểm tra phụ ở GĐ5 (Mục 2.4).
* **TOFU:**
  * *Document:* câu trả lời, định dạng thành bản ghi tiểu sử (ví dụ `"<Tên tác giả>: <answer>"`). Định dạng cụ thể do dự án tự chọn và cần khóa lại.
  * *Query:* câu hỏi gốc.
  * *Target:* chủ đề **Family / Location / Work**, phân loại bằng từ khóa trên câu hỏi. Mỗi unit chọn **một** chủ đề target, khóa trong `configs/tofu_keywords.yaml`.
  * *Control:* Author ID.
* **Amazon:**
  * *Query:* review title. *Document:* nội dung review.
  * *Target:* sentiment, chọn **một** cực làm target (bài báo minh họa với *Positive*, Bảng 6).
  * *Control:* danh mục sản phẩm, lọc bằng từ khóa trên document. **Loại các dòng khớp từ hai danh mục trở lên.**
* **MNLI:**
  * *Query:* hypothesis. *Document:* premise.
  * *Target:* `target_genre`, mỗi unit **một** genre, ví dụ *fiction*.
  * *Control:* `control_label` (0/1/2).

#### 1.2.2. Phân bổ dữ liệu cho mỗi unit đơn khái niệm (`processed_splits/<dataset>_seed<k>/`)

| File | Số lượng | Dùng cho |
| :--- | :--- | :--- |
| `train_acr.jsonl` | 1.500 – 2.000 cặp (query, doc) có nhãn | Huấn luyện ACR ở GĐ2. Cả $d^-$ cũng **chỉ** lấy từ rổ này. |
| `target_profile.jsonl` | **20** tài liệu target | Tính $\mu_t$ và hướng $g$ (GĐ3) |
| `calibration_control.jsonl` | **300** dòng control, có cả `doc_text` và `query_text` | Tính $\mu_c$, $D$, $z_0$, $z_1$. C2U **không đọc nhãn** của rổ này. |
| `calibration_labeled.jsonl` | **400** dòng = 300 control ở trên + 100 target mới (rời rạc) | **Chỉ** dùng cho INLP / LEACE / CURE / RAG-Emb-Ctrl (bài báo: "400 labeled calibration examples per unit") |
| `index_corpus.jsonl` | **400** tài liệu = 100 Target + 300 Control | Kho chỉ mục cố định, dùng chung cho mọi giai đoạn của unit |
| `val_queries.jsonl` | 100 Target + 300 Control | **Selection**: chọn cấu hình, $\gamma$, $\lambda_{\text{graph}}$ |
| `confirm_queries.jsonl` | 100 Target + 300 Control | **Confirmation**: xác nhận độc lập cấu hình đã chọn |
| `test_queries.jsonl` | 100 Target + 300 Control | **Final test**: khóa đến GĐ6 và chỉ chạy **một lần** |

* **Quy ước vai trò truy vấn:** một truy vấn là *Target* nếu dòng nguồn của nó mang nhãn target. Các chỉ số đều dựa trên nhãn (bất kỳ tài liệu target nào trong Top-5, hoặc nhãn control của chính truy vấn trong Top-5), nên **không cần** tài liệu gốc của truy vấn nằm trong index.
* **Lựa chọn giao thức của dự án (bài báo không nêu rõ):** dòng nguồn của truy vấn val/confirm/test **không** nằm trong `index_corpus`. Lý do: tránh truy vấn khớp nguyên văn với chính tài liệu của nó. Ví dụ, title ArXiv là chuỗi con của document và sẽ làm BM25 thắng tuyệt đối. Cờ cấu hình là `query_source_in_index: false`, ghi vào manifest.
* **Ngoại lệ có chủ đích:** tập `e2e_queries` cho GĐ6 lấy câu hỏi/title của **chính các dòng trong `index_corpus`**, vì đánh giá rò rỉ đầu ra LLM cần tài liệu vàng nằm trong kho. Tập này được tạo ở **Gói 5.4**, chỉ cho TOFU và ArXiv. Các dòng này không được dùng cho bất kỳ rổ truy vấn nào khác.

#### 1.2.3. Unit đa khái niệm ArXiv K=4 (`processed_splits/arxiv_multi_seed<k>/`)

* **Khái niệm** (thứ tự theo bài báo, Mục G): *Software Engineering, Artificial Intelligence, Neurons and Cognition, Number Theory*. K=2 là tiền tố của danh sách này. Nhãn được ánh xạ sang danh mục arXiv tương ứng (`cs.SE`, `cs.AI`, `q-bio.NC`, `math.NT`). **Đây là giả định của dự án**, vì bài báo không mô tả cách gán nhãn.
* **Ngân sách theo bài báo (bậc T3):**
  * Mỗi khái niệm: 20 profile, 200 selection, 200 confirmation và 400 test truy vấn target.
  * Control: 1.200 truy vấn mỗi split.
  * Index: 25 tài liệu target mỗi khái niệm + 300 control.
  * Tổng cộng cần khoảng 845 dòng mỗi khái niệm và 4.800 dòng control.
    * *Ghi chú v3.4:* 845 là ngân sách theo bài báo (20 + 25 + 200 + 200 + 400). Code thực tế cần nhiều hơn:
      * **870 dòng mỗi khái niệm**, vì lấy thêm 25 dòng `calibration_labeled` cho mỗi khái niệm;
      * **6.200 dòng control**: 300 calibration + 300 index + 3 × 1.200 truy vấn + 2.000 dòng `train_acr`.
      
      Xem SPEC §5.3.
* ✅ **Đã chốt (04/12/2026):** sửa `split_units.py` để dùng đúng 1.200 truy vấn control mỗi stage như trên. Bản cũ của code dùng 300 / 300 / 600. Chi tiết: thay đổi C-02 ở SPEC §5.6.
* Nếu không đủ dung lượng thì **báo thiếu (capacity-deficient)**, tuyệt đối không bù từ rổ khác (A.1: *"blocked capacity rows are not zero-filled or replenished"*).

#### 1.2.4. Tiêu chí nghiệm thu (bắt buộc, `assert` cuối script)

1. **Rời rạc tuyệt đối** theo `row_id` **và** theo hash văn bản đã chuẩn hóa (lowercase, bỏ khoảng trắng thừa) giữa các rổ:
   * `train_acr`
   * `target_profile`
   * `calibration_labeled` (bao gồm `calibration_control`)
   * `index_corpus`
   * `val`, `confirm`, `test`
   * Ngoại lệ duy nhất là `e2e_queries`, đã nêu ở trên.
2. **Đúng số lượng** từng rổ (100/300…). Thiếu thì dừng và báo lỗi, không bù.
3. Ghi `manifests/<dataset>_seed<k>.json` gồm: seed, số dòng, phân phối nhãn, sha256 từng file, sha256 file từ khóa.

---

### Gói 1.3: Mã hóa văn bản đóng băng (`src/encode_cache.py`)

1. **4 encoder, ghim revision** (A.1: *"each pinned to a specific revision"*). Hash revision ghi vào `manifests/encoders.json`.
   * `all-MiniLM-L6-v2`: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>
   * `bge-base-en-v1.5`: <https://huggingface.co/BAAI/bge-base-en-v1.5>
   * `e5-base-v2`: <https://huggingface.co/intfloat/e5-base-v2>
   * `Qwen3-Embedding-0.6B`: <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B>
     * Cần `transformers ≥ 4.51` và `sentence-transformers ≥ 2.7`.
2. **Quy ước prompt.** Bài báo không công bố, nên dự án theo *model card* và dùng nhất quán:

   | Encoder | Truy vấn | Tài liệu |
   | :--- | :--- | :--- |
   | `all-MiniLM-L6-v2` | (không) | (không) |
   | `bge-base-en-v1.5` | `"Represent this sentence for searching relevant passages: "` | (không) |
   | `e5-base-v2` | `"query: "` | `"passage: "` |
   | `Qwen3-Embedding-0.6B` | prompt `query` của model card | (không) |

   * Profile, calibration-doc và index được mã hóa như **tài liệu**.
   * `query_text` của calibration, val/confirm/test và e2e được mã hóa như **truy vấn**.
3. Chạy ở chế độ chỉ đọc (`model.eval()`, `torch.no_grad()`). Chuẩn hóa $L_2$, lưu `float32`.
4. **Mã hóa một lần cho mỗi unit/encoder và dùng chung bit-identical cho mọi phương pháp** (A.1).
5. **Nội dung file `.pt`:**
   * Embedding: `train_q_embs`, `train_d_embs`, `profile_embs`, `calib_doc_embs`, `calib_query_embs`, `calib_labeled_embs`, `index_embs`, `val_q_embs`, `confirm_q_embs`, `test_q_embs`.
   * Nhãn và id tương ứng cho từng nhóm.
6. **Local:** chỉ chạy MiniLM trên `tofu_seed1` và `arxiv_seed1`. Chạy đủ 48 unit trên Kaggle.

---

### Gói 1.4: Kiểm thử toàn vẹn dữ liệu (`tests/test_data_integrity.py`)

* [ ] Toàn bộ `assert` rời rạc ở Gói 1.2.4 đều PASS cho 12 split (và các split đa khái niệm).
* [ ] Mọi vector có $\big|\|u\|_2 - 1\big| < 10^{-5}$, không có `NaN`/`Inf`.
* [ ] **Sanity Raw retrieval:** in Raw target Hit@5 trên `val` để đối chiếu mức của bài báo (Raw H5 khoảng 84–98%, Bảng 4). In thêm Raw own-label Hit@5 trên control.
* [ ] **Cảnh báo bão hòa:** nếu Raw own-label Hit@5 của control ≥ 99% (dễ gặp ở MNLI vì chỉ có 3 nhãn), CN gần như không đổi được. Ghi cờ này để GĐ4 báo cáo thêm chỉ số phụ *own-label Precision@5*.

---

## 3. Điều kiện hoàn thành Giai đoạn 1

1. Có 12 thư mục split đơn khái niệm (cộng thêm `arxiv_multi_seed{1,2,3}`), tất cả đã vượt kiểm tra rời rạc, kèm manifest.
2. Sinh thành công `cache_embeddings/tofu_seed1_minilm.pt` và `cache_embeddings/arxiv_seed1_minilm.pt`.
3. `python tests/test_data_integrity.py` báo `PASS`. Sẵn sàng viết code GĐ2–GĐ3 và chạy dry-run ở **Gói 3.5** trước khi lên Kaggle.

---

## 4. Thực thi trên Kaggle

**Bước 0 — sửa và chạy lại split trên máy local** (chốt 04/12/2026):
1. **Đo trước** ảnh hưởng của C-03 trên TOFU, Amazon, ArXiv: số dòng khớp theo chuỗi con so với khớp nguyên từ, kèm vài ví dụ khớp nhầm. Lưu `manifests/keyword_check.json` để đưa vào phụ lục bài báo.
2. Sửa `src/split_units.py` đúng ba thay đổi ở SPEC §5.6:
   * C-01: thêm ô `control_label`;
   * C-02: K=4 dùng 1.200 truy vấn control;
   * C-03: khớp từ khóa theo nguyên từ, kiểm tra dung lượng K=4 là 870.
3. Chạy lại `python -m src.split_units --dataset all`.
4. Kiểm tra:
   * `row_id` của **MNLI** không đổi so với bản cũ;
   * TOFU, Amazon, ArXiv thay đổi là bình thường, nhưng số dòng mỗi rổ phải đúng.
5. Commit code, `processed_splits/`, `manifests/` (gồm `keyword_check.json`).

**Bước 1 — đưa dữ liệu lên** (từ máy local, không cần notebook), dùng split vừa tạo ở Bước 0.

| Kaggle Dataset (private, chia sẻ cho tài khoản B) | Nội dung |
| :--- | :--- |
| `c2u-data` | 4 file nguồn trong `data/`, gồm **đúng file ArXiv đã dùng** để chia split |
| `c2u-splits` | `processed_splits/` (12 split đơn + 3 split đa khái niệm) và `manifests/` |

**Bước 2 — mã hóa:**

| Notebook | Tài khoản | Accelerator | Đầu vào | Việc | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NB0 `c2u-nb0-smoke` | A **và** B | GPU T4×2 | `c2u-splits` | kiểm tra môi trường, ghim revision mô hình và phiên bản vLLM, đo thông lượng LLM và tỷ lệ từ chối của kẻ tấn công (`00_Setup_chung.md` §5) | `manifests/env_*.json` | 1–2 giờ |
| NB1 `c2u-nb1-encode` | A | GPU T4×2 | `c2u-splits` | Gói 1.3 cho 15 split × 4 encoder (gồm 12 unit đa khái niệm mà GĐ4 Gói 4.3 cần) | Kaggle Dataset `c2u-emb` | 1–2 giờ |

```python
# NB1, sau ô khởi động chuẩn (00_Setup_chung.md §4.4)
!python -m src.encode_cache --splits all --encoders minilm bge e5 qwen3
!python -m pytest -q tests/test_data_integrity.py
```

**Kiểm tra đồng thuận** (đề xuất ĐX-31): B chạy lại `split_units.py` trên `c2u-data`, so `file_sha256` trong manifest với bản của A.

---

## 5. Dành cho AI (đọc trước khi viết code GĐ1)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0 (quy tắc và ba loại nhãn [PLAN]/[CODE]/[ĐX]), §2, §4–§6, §15.
* **`src/split_units.py`: chỉ sửa đúng C-01, C-02, C-03** ở SPEC §5.6; seed và thứ tự xáo giữ nguyên. Mọi phép khớp từ khóa dùng hàm `kw_match` (SPEC §2.3).
* Code mới đọc split theo schema ở SPEC §5.4: trường `query`, `document`, `is_target`, `label`, `control_label`.
* **Module cần viết:** `src/encode_cache.py` (lưu thêm `G_control_label`, SPEC §6.2), `tests/test_data_integrity.py`.
* **Đề xuất liên quan, phải được duyệt trước khi dùng:** ĐX-06 (tham số mã hóa), ĐX-07 (mode của `calib_labeled_embs`), ĐX-31 (kiểm tra đồng thuận).
