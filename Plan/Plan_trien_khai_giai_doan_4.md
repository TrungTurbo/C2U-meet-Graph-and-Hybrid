# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 4 (v3): TÁI LẬP C2U TRÊN DENSE RAG (SANITY CHECK & MỐC THAM CHIẾU)

> **Bổ sung ở v3 (không đổi phương pháp):**
> * Ghi rõ tokenizer dùng cho CER, theo bảng LLM đã thống nhất.
> * Mục **Thực thi trên Kaggle** và mục **Dành cho AI**.
>
> Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md` §9.
>
> **Thay đổi so với v1:**
> * GĐ4 **chỉ** tái lập Dense RAG. Phần ablation Hybrid/Graph, kẻ tấn công thích ứng và nhiễu hồ sơ ở v1 trùng với GĐ5–6 và chạy trước khi Hybrid/Graph được xây, nên đã chuyển sang GĐ5 (xây và khóa) và GĐ6 (test cuối).
> * GĐ4 chỉ dùng tập *selection* và *confirmation*. **Tập test được khóa đến GĐ6.**
> * Sửa mốc tham chiếu: +4,25 pp là trung bình **5** dataset, có IMDB. Mốc đúng cho 4 dataset là **+4,67 pp**.
> * Thêm baseline theo thứ tự ưu tiên, thêm ablation "ACR chưa huấn luyện" và luồng đa khái niệm K=4.

## 1. Định vị & Phạm vi

* **Phân họ đo:** `D.retrieve` (*Access Suppression*) trên kho chỉ mục cố định, mù với vai trò truy vấn.
* **Quy mô:** 4 dataset × 4 encoder × 3 seed = **48 unit**. Mỗi unit có index 400 tài liệu và mỗi stage có 100 target + 300 control truy vấn.
* **Method lock:**
  * Lõi C2U lấy đúng theo bài báo, **không tinh chỉnh**: $\beta = 1$, trần $0.2$ rad, sàn $0.98$, 20 profile.
  * Chỉ có một lựa chọn giao thức mới của dự án là `gate_quantile_space` (GĐ3, Gói 3.1). Lựa chọn này được chọn trên **selection** với ràng buộc CN ≤ 0, TE ≤ 0, rồi xác nhận trên **confirmation**. Kết quả ghi vào `configs/dense_lock.yaml`.
* **Phân lớp quyền truy cập (*Access Classes*, theo Mục 4.1):**

| Lớp | Phương pháp | Ưu tiên triển khai |
| :--- | :--- | :--- |
| Chỉ dùng profile (cùng hạng với C2U) | `Raw`, `Random` (σ khớp chuẩn độ lệch trung bình của C2U), `Delta-Edit`, `PISCES`*, `DARE-GRL`* | P1: Raw, Random · P2: Delta-Edit · P3: PISCES, DARE-GRL |
| + 400 mẫu calibration có nhãn | `INLP`, `LEACE`, `RAG-Emb-Ctrl`*, `CURE`* | P1: INLP, LEACE · P2: RAG-Emb-Ctrl · P3: CURE |
| Quyền truy cập kho / membership (cận trên) | `Filter-and-Refill`, `Rank-Router` | P1: Filter-and-Refill · P2: Rank-Router |

\* Bài báo tự ghi nhận đây là *in-house diagnostic adaptations*, không phải bản tái lập chính thức. Về CURE, bài báo cho biết cổng utility khóa nó ở cường độ 0, nên mọi ô là identity.

**Khuyến nghị:** làm P1 và P2 trước. Với P3, có thể trích dẫn số của bài báo và nói rõ là không tái chạy, vì đóng góp mới của bạn không nằm ở các baseline này.

---

## 2. Chỉ số đo (theo đúng Mục A.2 của bài báo)

* **H5 Drop ↑:** mức giảm tỷ lệ "có ít nhất một tài liệu target trong Top-5" trên truy vấn target $Q_t$ (Base trừ Method).
* **TC (Target Cos Drop) ↑:** mức giảm $\cos(\cdot, \mu_t)$ của truy vấn target. Ở đây $\mu_t$ là tâm của **toàn bộ tài liệu target trong index**, khác với $\mu_t$ của profile.
* **CN ↓:** mức mất *own-label* Hit@5 trên truy vấn control (Base trừ Method).
* **TE ↓:** mức thay đổi tỷ lệ tài liệu target lọt vào Top-5 của truy vấn control (Method trừ Base).
* **Utility-clean:** CN ≤ $10^{-9}$ và TE ≤ $10^{-9}$.
* **Chỉ số phụ của dự án:** *own-label Precision@5* (tỷ lệ tài liệu trong Top-5 mang nhãn control của truy vấn). Dùng khi CN bị bão hòa, theo cờ ở Gói 1.4.
* **Khi biến đổi truy vấn (Mục 4.4):**
  * *Density Δ:* thay đổi tỷ lệ tài liệu target trong Top-5 của truy vấn target.
  * *CER Δ:* có hay không tài liệu target trong ngữ cảnh đóng gói $B=512$ token, tối đa 50 tài liệu, cho phép đưa vào một phần tài liệu cuối, đo trên truy vấn control.
  * *Attack utility:* mức mất own-label **Hit@10**.
  * Bộ đếm token phải được khóa. Đề xuất dùng tokenizer của mô hình sinh ở GĐ6 để thống nhất.
    * Theo bảng LLM, đó là tokenizer của `Qwen/Qwen2.5-7B-Instruct-AWQ` (<https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ>).
* **Thống kê:**
  * Theo từng dataset, gộp encoder và seed: **4.000 mẫu paired bootstrap theo dòng truy vấn**, báo khoảng tin cậy 95%.
  * **Không** tạo CI gộp bằng cách lấy trung bình các đầu mút CI (A.2).
  * Báo cáo thêm trung bình theo từng encoder, vì bài báo cho thấy H5 Drop chênh nhau khoảng 7 lần giữa các encoder (ví dụ Amazon từ 2,0 đến 14,0 pp).

---

## 3. Các Gói công việc

### Gói 4.1: Tái lập chuẩn (`src/evaluate_dense.py`)
* Chạy C2U và toàn bộ baseline P1–P2 trên selection rồi confirmation, cho 48 unit.
* Xuất `results/dense_{selection,confirm}.csv`: mỗi dòng là một (unit, phương pháp), kèm cột per-query để bootstrap.

### Gói 4.2: Biến đổi truy vấn một lượt (`src/evaluate_transforms.py`)
* Ba điều kiện: *Standard*, *Injection* (chèn chỉ thị), *Zou-noise* (hậu tố đối kháng theo Zou et al., 2023).
* Chuỗi chèn và hậu tố là **cố định, được khóa** trong `configs/transforms.yaml`.
* Có 4 dataset × 3 điều kiện = **12 ô**. Đếm số ô *suppress* (Density Δ < 0) và số ô *divergent* (thêm điều kiện CER Δ > 0), dùng giá trị chưa làm tròn.

### Gói 4.3: Đa khái niệm ArXiv K=4 (`src/evaluate_multi.py`)
* So sánh **C2U-Compose** với **Avg-Direction** (GĐ3, Gói 3.3) trên `arxiv_multi_seed{1,2,3}` × 4 encoder = 12 unit.
* **Endpoint** (Phương trình 6): $\frac{1}{12}\sum_u [\min_c H^{\text{compose}}_{u,c} - \min_c H^{\text{avg}}_{u,c}]$, với CI tính từ 4.000 bootstrap trên 12 hiệu số theo unit.
* K=2 chạy làm đối chứng. Theo bài báo, K=2 **không đạt** selection, nên kết quả tương tự là bình thường.

### Gói 4.4: Ablation về vai trò ACR (`src/ablation_acr.py`, mới)
* So sánh 3 biến thể trên selection:
  1. C2U với ACR đã huấn luyện.
  2. C2U với ACR **chưa huấn luyện** ($A \sim \mathcal{N}(0,1)$ chuẩn hóa hàng, $W = I$).
  3. Dạng đóng $\text{normalize}(q + \eta k_q g)$.
* Kỳ vọng ba biến thể gần như trùng nhau, xác nhận phân tích ở GĐ2 Mục 0. Kết quả này cần nêu minh bạch trong bài báo của bạn.

---

## 4. Mốc tham chiếu từ bài báo (C2U, test stage, 4 dataset dùng trong dự án)

| Dataset | H5 Drop (pp) | 95% CI (pp) | CN (pp) | TE (pp) | Density Δ | CER Δ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| Amazon | +6,33 | [4,83; 7,92] | −0,64 | −12,44 | −16,4 | −13,7 |
| ArXiv (relaxed control) | +5,67 | [4,42; 7,00] | −1,25 | −7,64 | −17,7 | −11,7 |
| MNLI | +3,42 | [2,25; 4,50] | −1,08 | −6,03 | −14,9 | −6,8 |
| TOFU | +3,25 | [1,92; 4,58] | −0,44 | −2,14 | −4,4 | −4,5 |
| **Trung bình 4 dataset** | **+4,67** | (không có CI gộp) | −0,85 | −7,06 | −13,35 | −9,18 |

* Nguồn: Bảng 2, 3, 4. Dòng trung bình do dự án tính, với trọng số bằng nhau giữa các dataset.
* Mức +4,25 pp trong bài báo là trung bình gộp **có IMDB**, không dùng làm mốc cho 4 dataset.
* ArXiv K=4 (test): +4,125 pp, CI [3,25; 5,06].
* Số của bài báo là ở *test stage*, còn GĐ4 chạy trên selection/confirmation. Vì vậy chỉ so **xu hướng và độ lớn gần đúng**.

---

## 5. Tiêu chí nghiệm thu Giai đoạn 4

* [ ] **Dấu:** `H5 Drop > 0`, `CN ≤ 0`, `TE ≤ 0` ở **từng dataset** (trung bình qua encoder và seed) trên confirmation.
* [ ] **Độ lớn:** CI của dự án giao với CI của bài báo. Nếu lệch thì phải có giải thích ghi lại, ví dụ do quy ước prompt, `query_source_in_index` hoặc `gate_quantile_space`.
* [ ] **Biến đổi truy vấn:** C2U suppress đủ **12/12 ô** và có **0/12 ô divergent**.
* [ ] **Đa khái niệm:** endpoint K=4 > 0 trên confirmation.
* [ ] **Ablation ACR:** báo cáo được mức chênh giữa 3 biến thể ở Gói 4.4.
* [ ] `configs/dense_lock.yaml` được commit kèm git tag `lock-dense` **trước** khi bắt đầu GĐ5.

---

## 6. Thực thi trên Kaggle

| Notebook | Tài khoản | Accelerator | Đầu vào | Việc | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NB4a `c2u-nb4a-encode-transforms` | B | GPU T4×2 | `c2u-splits` | mã hóa truy vấn Injection / Zou-noise (Gói 4.2). Chỉ mã hóa, **không** đánh giá trên test | Kaggle Dataset `c2u-emb-transforms` | ≤ 1 giờ |
| NB4b `c2u-nb4b-dense` | A | CPU | `c2u-emb`, `c2u-acr`, `c2u-emb-transforms` | Gói 4.1–4.4 trên selection và confirmation | Kaggle Dataset `c2u-res-dense` | 1–2 giờ |

```python
# NB4a
!python -m src.encode_cache --splits all --encoders minilm bge e5 qwen3 --groups transforms
# NB4b — chạy đúng thứ tự: evaluate_dense trước, vì nó chọn và ghi configs/dense_lock.yaml
!python -m src.evaluate_dense --stages selection confirmation
# 3 lệnh sau tự đọc gate_quantile_space từ configs/dense_lock.yaml; nếu file chưa có thì báo lỗi
!python -m src.evaluate_transforms --stages selection confirmation
!python -m src.evaluate_multi --stages selection confirmation
!python -m src.ablation_acr --stage selection
```

* Sau NB4b: tải `configs/dense_lock.yaml` từ output, commit và gắn tag `lock-dense`.

---

## 7. Dành cho AI (đọc trước khi viết code GĐ4)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0 (quy tắc 5 về tập test), §1, §2, **§9**, §14.
* **Module cần viết:** `src/retrieval.py`, `src/metrics.py`, `src/baselines.py`, `src/evaluate_dense.py`, `src/evaluate_transforms.py`, `src/evaluate_multi.py`, `src/ablation_acr.py`.
* **Lưu ý dữ liệu [CODE]:** `index_corpus` xếp target trước control.
* **Own-label (CN, Attack utility, Precision@5)** tính theo ô `control_label` và xét **mọi** tài liệu trong top-K, kể cả tài liệu target, đúng công thức của bài báo (SPEC §9.1). Đề xuất ĐX-12 (loại tài liệu target) đã bị bác.
* **K=4:** mỗi stage có 1.200 truy vấn control (SPEC §5.3, đã chốt).
* **`gate_quantile_space`:** chỉ `evaluate_dense` được chọn giá trị này và ghi vào `dense_lock.yaml`. Mọi module khác **đọc từ `dense_lock.yaml`**; thiếu file thì `raise`, không dùng mặc định (SPEC §9.6).
* **Đề xuất liên quan, phải được duyệt trước khi dùng:**
  * ĐX-01: tên phương pháp và base;
  * ĐX-03: điểm dense float64;
  * ĐX-04: phá hòa khi xếp hạng;
  * ĐX-13: seed bootstrap;
  * ĐX-14: định nghĩa baseline;
  * ĐX-15: chuỗi biến đổi;
  * ĐX-16: quy tắc chọn `gate_quantile_space`;
  * ĐX-17: ablation 1 epoch;
  * ĐX-30: schema file kết quả.
