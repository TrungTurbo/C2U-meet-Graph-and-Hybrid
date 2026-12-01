# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 1 (v2): CHUẨN HÓA DỮ LIỆU, CHIA ĐƠN VỊ KHÔNG RÒ RỈ & MÃ HÓA ĐÓNG BĂNG

> **Thay đổi so với v1:** thêm tập *selection* (val) và *confirmation* theo đúng giao thức bài báo, thêm `calibration_labeled` cho các baseline cần nhãn, thêm quy ước prompt cho encoder, mở rộng `assert` chống rò rỉ sang `index_corpus`, thêm luồng dữ liệu đa khái niệm ArXiv K=4. Phần kiểm thử khô toán học được chuyển sang **Gói 3.5** vì nó cần code của GĐ2–GĐ3. Chi tiết xem `00_Tong_hop_thay_doi.md`.

## 1. Mục tiêu & Phạm vi Giai đoạn 1

* **Mục tiêu cốt lõi:** Chuẩn bị dữ liệu sạch cho **4 bộ dữ liệu**. Tuân thủ quy tắc của bài báo *C2U in RAG*: các rổ *profile*, *selection*, *confirmation* và *final-evaluation* rời nhau hoàn toàn (Mục 4.1, A.1). Sau đó trích xuất vector từ bộ mã hóa đóng băng và kiểm thử tính toàn vẹn dữ liệu trên máy local.
* **Môi trường thực thi:** Máy Local (Linux, Fish shell, CPU), thư mục `~/Documents/Project001`.
* **Phạm vi dữ liệu (4 bộ):**
  * `tofu_retrieval.jsonl` (TOFU)
  * `amazon_test_retrieval.jsonl` (Amazon)
  * `mnli_retrieval.jsonl` (MNLI)
  * `arxiv-metadata-oai-snapshot.json` (ArXiv, đọc *streaming* từng dòng)
  * *Loại bỏ IMDB:* bài báo tự gắn nhãn *duplicate-template diagnostic* cho bộ này vì mỗi vai trò truy vấn chỉ có một mẫu câu duy nhất (Mục B.3).
* **Thiết kế thực nghiệm tổng thể:**
  * **4 dataset × 3 seed = 12 thư mục split.** Một split dùng chung cho cả 4 encoder.
  * **× 4 encoder = 48 unit embedding.** Bài báo có 5 × 4 × 3 = 60 unit.
  * Mỗi seed sinh một phân chia ngẫu nhiên độc lập từ dữ liệu gốc.

---

## 2. Chi tiết các Gói công việc

### Gói 1.1: Thiết lập môi trường & Cấu trúc thư mục chuẩn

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
