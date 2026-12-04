# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 3 (v3): TOÁN TỬ HIỆU CHỈNH TRUY VẤN TRỰC TUYẾN C2U

> **Bổ sung ở v3 (không đổi phương pháp):**
> * Mục **Thực thi** và mục **Dành cho AI**.
> * Mã giả của toàn bộ gói này ở `99_Dac_ta_cho_AI.md` §8. Mã giả đã được chạy thử: góc thực tế tối đa 0,19999998 rad; lệch so với dạng đóng cỡ $3\cdot10^{-8}$.
>
> **Thay đổi so với v1:**
> * Bổ sung nhánh phần dư nhỏ bị thiếu (append $r = p/\|p\|$ với hệ số 0) và quy tắc *fail-closed*.
> * Mô tả chính xác `G0 fallback`, cố định $\epsilon_{\text{plane}}$, quy tắc ép kiểu FP32 khi trừ.
> * Tách rõ không gian tính hướng (tài liệu) và không gian tính phân vị cổng (truy vấn).
> * Thêm bộ so sánh *averaged-direction* cho đa khái niệm.
> * Mở rộng giao diện đầu ra (hàm cổng dùng lại được, cờ nhánh).
> * Chuyển dry-run từ GĐ1 sang **Gói 3.5**, thêm kiểm thử tương đương dạng đóng.

## 1. Mục tiêu & Phạm vi Giai đoạn 3

* **Mục tiêu:** xây toán tử hiệu chỉnh truy vấn trực tuyến, đặt giữa *Frozen Encoder* và *Retrieval*. Toán tử **mù với vai trò truy vấn**: nhãn vai trò và nhãn tài liệu chỉ dùng để đánh giá, không bao giờ là đầu vào (Mục 2).
* **Môi trường:** Local (CPU, kiểm thử số học `float64`) và Kaggle phải cho kết quả tương đương.
* **Điều chỉnh cho dự án mở rộng:** đầu ra gồm $q'$ cùng các tín hiệu điều phối là $s(q)$, $g$, $\mu_t$, và **hàm cổng `gate_fn` để GĐ5 tái sử dụng** trên vector ngữ cảnh và vector nút đồ thị.

---

## 2. Chi tiết các Gói công việc

### Gói 3.1: Khởi tạo hồ sơ khái niệm (offline, không huấn luyện)

**Đầu vào:**
* `profile_embs`: 20 tài liệu target.
* `calib_doc_embs`: 300 tài liệu control.
* `calib_query_embs`: 300 truy vấn control, cùng dòng nguồn với tài liệu control.

**Không gian tính toán (lựa chọn của dự án, vì bài báo không nêu rõ):**
* $\mu_t$, $\mu_c$, $D$, $g$ tính trên **tài liệu** (profile và calib-doc), để hiệu số $\mu_t - \mu_c$ không lẫn độ lệch giữa vector truy vấn và vector tài liệu.
* Phân vị cổng $z_0, z_1$ tính trên **vector truy vấn** của calibration, vì cổng được áp lên truy vấn.
* Cấu hình `gate_quantile_space ∈ {query, doc}`, mặc định `query`. Giá trị cuối được chọn ở GĐ4 trên tập *selection* với ràng buộc CN ≤ 0 và TE ≤ 0.

**Các bước:**

1. **Hướng triệt tiêu tiền điều kiện ($g$)** (Mục 3, A.6):
   * $\mu_t, \mu_c$ là trung bình của các vector đã chuẩn hóa. Tính $v = \text{normalize}(\mu_t - \mu_c)$.
   * $m_i = \mathbb{E}_{x \in \text{ctrl}}[x_i^2]$, $\bar{m} = d^{-1}\sum_i m_i$, $D_{ii} = 0.9 m_i + 0.1 \bar{m} + 0.001$, có sàn mẫu số.
   * $g = \text{normalize}(-D^{-1} v)$, chạy trên `float64`. Dạng runtime của bài báo là $-0.1 D^{-1}v/(v^\top D^{-1}v)$ rồi chuẩn hóa, cho cùng một hướng.
   * Nếu $g$ không hữu hạn hoặc suy biến: **fail-closed**, khái niệm bị vô hiệu và $s \equiv 0$.
2. **Ngưỡng cổng ($z_0, z_1$):**
   * $z(x) = x^\top \text{normalize}(\mu_t) - x^\top \text{normalize}(\mu_c)$, tính trên calibration (theo `gate_quantile_space`).
   * **G1 ramp:** $z_0$ = trung vị, $z_1$ = phân vị 95, dùng khi cả hai hữu hạn và $z_1 > z_0$.
   * **G0 fallback** (A.6): khi phân vị không hữu hạn hoặc không tăng. Lấy ngưỡng $\tau_0$ là thống kê thứ tự $\lceil 0.98\, n \rceil$ của $z$ trên calibration, ứng với tỷ lệ dương tính giả khai báo 0.02. Khi đó $s(q) = \mathbb{1}[z(q) > \tau_0]$; **dấu bằng không kích hoạt**.
   * Cách diễn giải G0 dạng cổng nhị phân là của dự án. Cần ghi rõ trong bài báo của bạn.
3. **Bổ sung nguyên tử phần dư** (Mục 3, A.6, `float64`):
   * Giải $a = \text{lstsq}(A^\top, g)$, rồi đặt $p = A^\top a$ và $e = g - p$.
   * **Nhánh phần dư** ($\|e\| > 10^{-6}$): $r = e/\|e\|$, $A' = [A; r]$, $b_\beta = [a;\, \beta\|e\|]$ với $\beta = 1$.
   * **Nhánh phần dư nhỏ** ($\|e\| \le 10^{-6}$, bị thiếu ở v1): $r = p/\|p\|$, $b_\beta = [a;\, 0]$. Hàng này chỉ để giữ kích thước, không phải hướng mới.
   * **Fail-closed:** nếu $\|p\|$ suy biến thì vô hiệu khái niệm.
   * Thực tế: TOFU/Amazon/MNLI ($N > d$) gần như luôn đi nhánh phần dư nhỏ, ArXiv ($N=64 < d$) đi nhánh phần dư. Bài báo ghi nhận 96/120 hướng được phủ hoàn toàn.
   * **Hệ quả:** trong cả hai nhánh $h = A'^\top b_\beta \approx g$ (xem GĐ2, Mục 0).

### Gói 3.2: Chỉnh sửa truy vấn trực tuyến (batch, mỗi dòng xử lý độc lập)

1. **Cổng liên tục:** $s(q) = \text{clip}\big(\tfrac{z(q) - z_0}{z_1 - z_0}, 0, 1\big)$ (G1) hoặc cổng nhị phân G0.
   * **Gate-off identity:** khi $s(q) = 0$, **sao chép dòng từ mảng truy vấn gốc**, giữ nguyên dtype `float32` (A.6). Không đi vòng qua `float64` rồi ép lại, vì như vậy `torch.equal` sẽ thất bại.
2. **Phân bổ góc và hệ số:**
   * $w_q$ lấy từ head đóng băng (FP32), nối thêm 0 ở cuối.
   * $h = A'^\top b_\beta$, $\phi = \angle(q, h)$.
   * $\theta_{\text{req}} = 0.3\, s(q)$, $\theta = \max(0, \min(\theta_{\text{req}}, \phi - \epsilon_{\text{plane}}))$.
   * $\epsilon_{\text{plane}} = 10^{-6}$ rad. **Bài báo không công bố giá trị này**; dự án tự đặt và ghi vào config.
   * $k_q = \sin\theta / \sin(\phi - \theta)$. Góc lấy theo **hướng đơn vị** của $h$, nhưng nhân vào **vector hệ số gốc** $b_\beta$ (A.6). Trọng số sau sửa không bị clip hay chuẩn hóa lại.
   * Khi $\theta = 0$ hoặc mẫu số $\le 0$ thì $k_q = 0$ và trả về identity.
3. **Truyền độ lệch (raw-query bypass):**
   * $w'_q = [w_q; 0] + k_q b_\beta$.
   * **Ép cả $[w_q;0]$ và $w'_q$ về FP32 rồi mới trừ** (A.6).
   * $\delta_q = (w'_q - [w_q; 0])^\top A'$.
   * Nếu $\delta_q = 0$ thì trả nguyên truy vấn gốc.
4. **Cập nhật trong vùng tin cậy:**
   * $q' = \text{normalize}(q + \eta\, \delta_q)$, ràng buộc $\langle q', q \rangle \ge \max(\cos(\text{float32}(0.2)),\, 0.98)$.
   * Vì $\cos(0.2) = 0.98007 > 0.98$, trần $0.2$ rad là ràng buộc chặt hơn.
   * Thử $\eta = 1$. Nếu vi phạm thì chạy bisection 30 vòng trên `float64` và **giữ cận dưới khả thi**.
   * Bisection chỉ thực sự kích hoạt khi $0.3\, s(q) > 0.2$, tức $s > 2/3$.

### Gói 3.3: Tổ hợp đa khái niệm và bộ so sánh

* **C2U-Compose** (Mục 4.5):
  1. Mỗi khái niệm $c$ có $g_c$, $s_c(q)$, $b_{\beta,c}$ riêng, với $t_c = 0.3\, s_c(q)$.
  2. Ngân sách chung $B_q = \min(0.3 \max_c s_c(q),\, 0.2)$. Nếu $\sum_\ell t_\ell > B_q$ thì co $\tilde{t}_c = t_c \cdot B_q / \sum_\ell t_\ell$.
  3. Mỗi $\tilde{t}_c$ được đổi thành $k_{q,c}$ khả thi.
  4. Cộng $\delta_{q,\text{total}} = \sum_c \delta_{q,c}$ rồi đi qua **một** bước vùng tin cậy chung.
  5. Nếu mọi $s_c = 0$ thì trả identity.
* **Avg-Direction (bộ so sánh của bài báo):** lái theo trung bình chuẩn hóa của các hướng đơn vị $g_c$, dùng **một cổng max** $s(q) = \max_c s_c(q)$. Cài trong cùng module để GĐ4 dùng.

### Gói 3.4: Giao diện kết nối cho Hybrid & Graph RAG

```python
@dataclass
class C2UProfile:            # tính một lần cho mỗi (unit, khái niệm)
    g: Tensor                # [d] hướng triệt tiêu
    mu_t: Tensor; mu_c: Tensor
    z0: float; z1: float; gate_mode: str   # "G1" | "G0" | "disabled"
    A_prime: Tensor; b_beta: Tensor; residual_branch: str  # "residual" | "small" | "fail_closed"
    def gate_fn(self, X: Tensor) -> Tensor: ...  # s(x) cho bất kỳ vector nào (GĐ5 dùng lại)

@dataclass
class C2UEditResult:
    q_edited: Tensor         # [B,d] float32, đã chuẩn hóa L2
    gate_s: Tensor           # [B,K] cổng theo từng khái niệm
    gate_s_max: Tensor       # [B]
    z_score: Tensor          # [B,K] điểm chiếu thô z(q)
    direction_g: Tensor      # [K,d]
    mu_t: Tensor             # [K,d]
    realized_angle: Tensor   # [B] arccos(<q',q>)
    eta: Tensor              # [B]
    branch: list[str]        # "gate_off" | "zero_delta" | "full_step" | "bisect"
```

### Gói 3.5: Kiểm thử khô trên local trước khi lên Kaggle (`tests/test_dry_run.py`)

Gói này được chuyển từ GĐ1. Chạy trên `tofu_seed1_minilm` ($N=768$, nhánh phần dư nhỏ) và `arxiv_seed1_minilm` ($N=64$, nhánh phần dư), với ACR huấn luyện nhanh 1 epoch trên CPU.

* [ ] **ACR:** forward/backward ổn, đúng 3 thành phần loss, gradient khác 0 trên $A$ và $W$.
* [ ] **Đại số:** `lstsq` `float64` chạy được ở cả hai nhánh, không `NaN`/`Inf`.
* [ ] **Gate-off:** 100% truy vấn có $s(q) = 0$ thỏa `torch.equal(q_edited, q)`.
* [ ] **Trần góc:** 100% truy vấn, cả đơn khái niệm lẫn ArXiv K=4, thỏa `realized_angle <= 0.200001`.
* [ ] **Tương đương dạng đóng** (mới): với $\beta = 1$, $\max\|q'_{\text{pipeline}} - \text{normalize}(q + \eta k_q h)\| \le 10^{-5}$, trong đó $h = A'^\top b_\beta \approx g$. Thêm kiểm tra $\|h - g\| \le 10^{-5}$ ở nhánh phần dư. Nếu không đạt thì gần như chắc chắn là bug.
* [ ] **Biên số học:** không có `NaN`/`Inf` trong các trường hợp:
  * $q = h$, $q = -h$, $q \perp h$.
  * $s$ đúng bằng 0 và bằng 1.
  * Calibration suy biến (ép G0).
  * $p \approx 0$ (ép fail-closed).
* [ ] **Tín hiệu:** in bảng Raw so với C2U trên `val`.
  * Kỳ vọng `H5 Drop > 0`. Trên một unit chỉ xét dấu, không đặt ngưỡng.
  * In thêm tỷ lệ *unedited / below cap / at cap* để so xu hướng với Hình 3 của bài báo: target 5,3 / 18,2 / 76,5%; control 28,5 / 27,3 / 44,3%.

## 3. Tiêu chí nghiệm thu Giai đoạn 3

* [ ] Toàn bộ mục của Gói 3.5 đều PASS.
* [ ] `C2UProfile.gate_fn` và `C2UEditResult` xuất đủ các trường ở Gói 3.4, có unit test riêng.
* [ ] Avg-Direction hoạt động, cho kết quả khác Compose trên ArXiv K=4.
* [ ] Đóng gói `src/` và `processed_splits/` để lên Kaggle.

---

## 4. Thực thi

* GĐ3 chạy **trên máy local** (CPU). Không cần notebook Kaggle riêng; code GĐ3 được dùng lại trong NB4b và NB5c.
* **Dữ liệu cho dry-run** (đúng luồng của plan v2: dry-run chạy *trước* khi lên Kaggle):
  * Embedding: dùng `cache_embeddings/tofu_seed1_minilm.pt` và `arxiv_seed1_minilm.pt` **sinh trên máy local** ở GĐ1 (Gói 1.3, mục 6).
  * ACR: **huấn luyện nhanh 1 epoch trên CPU local** cho hai unit này (Gói 3.5), không lấy từ Kaggle.
  * Không cần Kaggle Datasets `c2u-emb`, `c2u-acr` cho bước này.
* "Đóng gói lên Kaggle" = push code lên repo và gắn tag, rồi chạy NB1 trở đi.

---

## 5. Dành cho AI (đọc trước khi viết code GĐ3)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0, §2.1, §2.6, §3 (khối `c2u`), §7.5, **§8**, §15.1.
* **Module cần viết:** `src/c2u_core.py`, `tests/test_dry_run.py`.
* **Bất biến [PLAN]:**
  * gate-off trả bản sao nguyên bit (float32);
  * phép trừ $w'_q - [w_q;0]$ làm ở FP32;
  * bisection giữ cận dưới khả thi;
  * toán tử không đọc nhãn.
* **Đề xuất liên quan:** ĐX-05 (cách nội suy phân vị; ngưỡng suy biến). Phải được duyệt trước khi dùng.
