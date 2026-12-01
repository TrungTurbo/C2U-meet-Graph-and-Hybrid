# TỔNG HỢP THAY ĐỔI PLAN v1 → v2 (đối chiếu với bài báo C²U in RAG, arXiv:2610.29223v1)

## 1. Cấu trúc mới của 6 giai đoạn

| GĐ | v1 | v2 |
| :--- | :--- | :--- |
| 1 | Dữ liệu, mã hóa, dry-run toán học | Dữ liệu (thêm selection/confirmation), mã hóa (thêm prompt), kiểm thử **toàn vẹn dữ liệu** |
| 2 | Huấn luyện ACR | Như cũ, đã sửa rò rỉ, và nêu rõ vai trò thực tế của ACR |
| 3 | Toán tử C2U | Như cũ, thêm các nhánh còn thiếu, thêm **dry-run** (chuyển từ GĐ1 sang) |
| 4 | Benchmark tất cả (trùng với GĐ5–6) | **Chỉ tái lập Dense** trên selection/confirmation |
| 5 | Mở rộng Hybrid/Graph | **Xây và khóa** Hybrid/Graph trên selection/confirmation, chuẩn bị dữ liệu E2E |
| 6 | Kiểm chứng hậu tích hợp (trùng với GĐ4) | **Mở test một lần**, đo E2E LLM, tấn công thích ứng, độ bền, báo cáo |

## 2. Lỗi nghiêm trọng đã sửa

1. **ACR bị triệt tiêu tại $\beta = 1$** (GĐ2 Mục 0, GĐ3, GĐ4 Gói 4.4).
   * Ta có $h = p + \beta e = g$ và $\delta_q = k_q h$, nên $q' = \text{normalize}(q + \eta k_q g)$.
   * Bài báo xác nhận: *"At the selected β = 1, projected and residual components recover full g in exact arithmetic"* (Mục 3), và *"Coverage … is not evidence of atom necessity"* (A.6).
   * Đây **không phải** do hiểu sai bài báo, mà là đặc tính của phương pháp.
   * Plan v2 vẫn tái lập ACR, đồng thời thêm kiểm thử tương đương dạng đóng và ablation "ACR chưa huấn luyện".
2. **Rò rỉ dữ liệu:**
   * $d^-$ từng được lấy từ kho chỉ mục. Đã chuyển về chỉ lấy từ `train_acr`.
   * `assert` chống rò rỉ chưa bao gồm `index_corpus`. Đã bổ sung.
3. **Thiếu tập Validation.** Bài báo có *selection* và *confirmation* rời nhau (Mục 4.1). v2 thêm `val_queries` và `confirm_queries`, và khóa test đến GĐ6.
4. **Graph RAG không kích hoạt đúng kịch bản cần bảo vệ.** Truy vấn 2-hop chỉ nhắc thực thể an toàn nên $s(q) \approx 0$, khiến hệ số phạt nhân với $s(q)$ gần như bằng 0. v2 thêm **cổng ngữ cảnh** $s_{\text{eff}} = \max(s(q), s_{\text{ctx}}(q))$, và giữ thiết kế cũ làm ablation `C2U-Graph-QGate`.
5. **PPR tự chuẩn hóa lại trọng số cạnh**, làm mất tác dụng của phạt (ví dụ khi một nút chỉ có một cạnh ra). v2 thêm nút hấp thụ và tự cài PPR.
6. **Mốc tái lập sai:** +4,25 pp là trung bình gộp **có IMDB**. Mốc cho 4 dataset là **+4,67 pp** (GĐ4 Mục 4).
7. **Thiếu nhánh phần dư nhỏ** ($\|e\| \le 10^{-6}$): cần append $r = p/\|p\|$ với hệ số 0 và có quy tắc fail-closed (Mục 3, A.6). Đây chính là nhánh mà TOFU/Amazon/MNLI ($N > d$) sẽ đi vào.

## 3. Các điểm khác đã chỉnh

* **GĐ1:**
  * Thêm `calibration_labeled` (400 mẫu) cho INLP/LEACE, như bài báo dùng.
  * Thêm quy ước prompt cho bge/e5/Qwen3.
  * Ghim revision encoder.
  * Lấy mẫu ArXiv bằng reservoir sampling.
  * Thêm dữ liệu ArXiv K=4 theo đúng ngân sách bậc T3 của bài báo.
  * Không bù khi thiếu dung lượng.
* **GĐ2:**
  * Khởi tạo $A \sim \mathcal{N}(0,1)$ và mỗi hàng là vector đơn vị (A.3).
  * Cache embedding.
  * Thêm mốc tái lập 1 epoch.
  * Tên checkpoint có seed (48 file).
  * Bỏ tiêu chí "các loss giảm đều".
* **GĐ3:**
  * Mô tả G0 fallback.
  * Ép kiểu FP32 trước khi trừ trọng số (A.6).
  * Gate-off sao chép từ mảng gốc.
  * Thêm bộ so sánh Avg-Direction.
  * Thêm `gate_fn` dùng lại được.
* **GĐ4:**
  * Thêm chỉ số TC.
  * Thêm attack utility Hit@10.
  * Có 12 ô biến đổi truy vấn.
  * Baseline có thứ tự ưu tiên P1/P2/P3.
  * Thêm chỉ số phụ Precision@5 khi CN bão hòa.
* **GĐ5:**
  * Chuẩn hóa cả hai thang điểm và định nghĩa tập ứng viên.
  * Thêm `C2U-Hybrid-Hard`.
  * Phân tầng ArXiv theo từ khóa.
  * $\rho(v)$ có tâm hóa.
  * $V_t$ định nghĩa trên passage.
  * Thêm tập `2hop_control` (bắt buộc để đo utility của Graph).
  * Dùng bản LLM 4-bit cho T4.
  * Kỳ vọng được đặt thực tế: trần của Hybrid xấp xỉ Dense-C2U.
* **GĐ6:**
  * Đăng ký trước giả thuyết H1–H5.
  * Định nghĩa chính xác `copy20` / Hidden-Fact / Answer Recall.
  * Giám khảo khác họ mô hình với mô hình sinh.
  * Kẻ tấn công biết cơ chế phòng thủ.
  * Ước lượng chi phí sinh văn bản.
  * Hiệu chỉnh Holm.
* **Cách viết:** đổi các câu "chứng minh …" thành **giả thuyết cần kiểm định**.

## 4. Lựa chọn do dự án tự đặt (bài báo không nêu), cần khai báo trong bài báo của bạn

| Lựa chọn | Giá trị v2 | Ở đâu |
| :--- | :--- | :--- |
| Dòng nguồn truy vấn có nằm trong index không | `false` | GĐ1, Gói 1.2.2 |
| Quy ước prompt encoder | Theo model card | GĐ1, Gói 1.3 |
| Không gian tính phân vị cổng | `query` (chọn trên selection) | GĐ3, Gói 3.1 |
| Diễn giải G0 fallback | Cổng nhị phân tại thống kê thứ tự 98% | GĐ3, Gói 3.1 |
| $\epsilon_{\text{plane}}$ | $10^{-6}$ rad | GĐ3, Gói 3.2 |
| Khởi tạo head song tuyến | $W = I$ | GĐ2, Gói 2.2 |
| Ánh xạ 4 khái niệm ArXiv sang danh mục | cs.SE / cs.AI / q-bio.NC / math.NT | GĐ1, Gói 1.2.3 |
| Định dạng document của TOFU | `"<Tên>: <answer>"` | GĐ1, Gói 1.2.1 |

## 5. Những điểm v1 đã đúng với bài báo (giữ nguyên)

* Kích thước $N$ (64 / 768 / 1536 / 2048).
* Siêu tham số ACR: $\tau = 0.1$, $m_r = 0.3$, $\lambda_{\text{align}} = 1$, $\lambda_{\text{ent}} = 0.02$; AdamW lr $10^{-3}$, batch 32, ReduceLROnPlateau(0.5, 1), chia 90/10.
* Công thức $D_{ii}$, $g$, cổng $z_0$ / $z_1$ (trung vị / phân vị 95), $\theta_{\text{req}} = 0.3\,s$, $k_q$, $\delta_q$.
* Vùng tin cậy $0.2$ rad / sàn $0.98$, ngân sách đa khái niệm.
* Cỡ unit: 100/300 truy vấn, index 100/300, 20 profile.
* Định nghĩa H5 / CN / TE / CER và 4.000 bootstrap.
* Phân lớp quyền truy cập.
* Loại IMDB.
