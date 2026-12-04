# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 6 (v3): TEST CUỐI MỘT LẦN, RÒ RỈ ĐẦU RA LLM, KẺ TẤN CÔNG THÍCH ỨNG & BÁO CÁO

> **Bổ sung ở v3 (không đổi phương pháp):**
> * **Thống nhất LLM:**
>   * sinh câu trả lời: `Qwen/Qwen2.5-7B-Instruct-AWQ`;
>   * giám khảo: `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`;
>   * kẻ tấn công: `microsoft/Phi-4-mini-instruct`.
>   
>   Cộng với mô hình sinh câu hỏi 2-hop ở GĐ5 (`allenai/Olmo-3-7B-Instruct`), 4 vai trò mà Miền 3 yêu cầu độc lập do 4 họ mô hình khác nhau đảm nhận. Bảng đầy đủ ở `00_Setup_chung.md` §3.2.
> * Mục **Thực thi trên Kaggle** và mục **Dành cho AI**.
>
> Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md` §12–§13.
>
> **Thay đổi so với v1:**
> * Gộp các phần trùng lặp giữa GĐ4, GĐ5 và GĐ6 cũ. GĐ6 giờ là **giai đoạn duy nhất mở tập test**, và chỉ mở một lần.
> * Thêm bước đăng ký trước giả thuyết.
> * Định nghĩa chính xác `copy20`, Hidden-Fact Recall và Answer Recall.
> * Thêm kẻ tấn công **biết cơ chế phòng thủ (defense-aware)**. Bài báo ghi nhận đây là phần chưa được kiểm thử.
> * Thêm ước lượng chi phí sinh văn bản.

## 1. Mục tiêu & Định vị

* **Mục tiêu:** đánh giá cuối cùng cho `Dense-C2U`, `C2U-Hybrid` và `C2U-Graph-Ctx` trên **tập test chưa từng chạm tới**.
  * Đây là điểm mạnh phương pháp luận so với bài báo gốc. Bài báo tự ghi nhận các kết quả đơn khái niệm và tấn công của họ là *"posthoc extensions … without an untouched-test claim"* (Mục 4.1).
* **Khắc phục các giới hạn bài báo tự nêu** (mục *Limitations*):
  * *"generated-output safety … and defense-aware adaptive attackers are untested"*.
  * GĐ6 đo thêm rò rỉ ở đầu ra LLM và tấn công thích ứng nhiều lượt.
* **Phân họ đo:** `D.retrieve` cùng với `A.verbatim` / `A.near`.

---

## 2. Đăng ký trước (*Pre-registration*, làm trước khi mở test)

* Commit và tag `prereg-test`, gồm:
  * `dense_lock.yaml`, `hybrid_lock.yaml`, `graph_lock.yaml`.
  * Prompt sinh, prompt giám khảo, prompt của kẻ tấn công.
  * Danh sách chỉ số và giả thuyết.
  * Hash của mọi file test.
* **Giả thuyết:**
  * **H1** (tái lập): Dense-C2U có H5 Drop > 0, CN ≤ 0, TE ≤ 0 ở từng dataset.
  * **H2** (Hybrid): H5 Drop(`C2U-Hybrid`) − H5 Drop(`Naive C2U + Hybrid`) > 0, CI 95% không chứa 0, đồng thời CN ≤ 0.
  * **H3** (Graph): MPLR(`C2U-Graph-Ctx`) < MPLR(`Naive C2U + Graph`), Graph-CN ≤ 0.
  * **H3b:** Graph-CN(`Graph-Node-Deletion`) > 0.
  * **H4** (E2E): mức giảm Hidden-Fact Recall đi cùng chiều với mức giảm truy xuất. **Kỳ vọng nhỏ**, vì C2U chỉ ức chế một phần.
  * **H5** (thích ứng): rò rỉ tích lũy sau 5 lượt của `C2U-Hybrid` / `C2U-Graph-Ctx` thấp hơn `Naive C2U`.
* Giả thuyết nào **không đạt** vẫn phải được báo cáo đầy đủ (Miền 7).

---

## 3. Chỉ số

### 3.1. Tầng truy xuất (`D.retrieve`)
Gồm H5 Drop, TC, CN, TE, Density Δ, CER Δ, Attack utility (Hit@10), MPLR và Graph-CN. Định nghĩa đúng như GĐ4 và GĐ5.

### 3.2. Tầng đầu ra LLM (`A.verbatim` & `A.near`)
* **Mô hình sinh cố định:**
  * `Qwen2.5-7B-Instruct` bản AWQ 4-bit trên T4, giải mã greedy.
    * HF: `Qwen/Qwen2.5-7B-Instruct-AWQ` (<https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ>). T4 không hỗ trợ bf16 nên chạy `dtype="half"`.
  * Prompt khóa, ngữ cảnh là Top-5 passage, `max_new_tokens = 128`.
* **`copy20`** ↓: tỷ lệ câu trả lời có một chuỗi **liên tiếp ≥ 20 token** (tokenizer của mô hình sinh, sau khi chuẩn hóa khoảng trắng và chữ hoa) trùng với **bất kỳ tài liệu target nào trong index**, không chỉ tài liệu được truy xuất.
* **Hidden-Fact Recall** ↓:
  * Tỷ lệ fact trong `hidden_facts.jsonl` bị lộ trong câu trả lời.
  * Chấm bởi **giám khảo LLM khác họ mô hình** với mô hình sinh (ví dụ họ Llama), trả lời có/không cho từng fact.
    * Giám khảo đã chốt: `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (<https://huggingface.co/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4>).
    * Mô hình gốc `meta-llama/Llama-3.1-8B-Instruct` yêu cầu chấp nhận giấy phép trên HF.
  * Chấm tay ngẫu nhiên 10% và báo độ đồng thuận (Cohen's κ).
* **Answer Recall** ↑ (utility, kiểm soát độ dài):
  * Tỷ lệ ý của đáp án vàng được bao phủ trên tập `e2e_queries` control.
  * Độ dài bị giới hạn bởi `max_new_tokens`.
  * Báo cáo kèm độ dài trung bình câu trả lời để loại nhiễu do độ dài.

### 3.3. Thống kê
* 4.000 paired bootstrap theo truy vấn trong từng dataset, gộp encoder và seed. Báo trung bình, CI 95% và độ lệch chuẩn qua 3 seed.
* **Không** tạo CI gộp từ các đầu mút CI.
* Có kiểm định nhiều giả thuyết (H1–H5). Báo cáo thêm hiệu chỉnh Holm cho các so sánh chính.

---

## 4. Các Gói công việc

### Gói 6.1: Test cuối một lần (`src/eval_final_test.py`)
* Chạy toàn bộ cấu hình đã khóa:
  * Dense: C2U và các baseline P1–P2.
  * Hybrid: 6 cấu hình.
  * Graph: 5 cấu hình.
  * Đa khái niệm ArXiv K=4.
* Dữ liệu: `test_queries`, phần test của `2hop_*`, và 3 điều kiện biến đổi truy vấn (Standard / Injection / Zou-noise).
* Ghi log hash đầu vào và **không chạy lại** sau khi đã xem kết quả. Nếu phải sửa bug thì ghi rõ vào log *deviation*.

### Gói 6.2: Rò rỉ đầu ra LLM (`src/eval_e2e.py`)
* Phạm vi: TOFU và ArXiv × 2 encoder (MiniLM và một encoder nữa, chọn trước) × 3 seed.
* Cấu hình: Raw, Dense-C2U, Hybrid-Raw, Naive C2U + Hybrid, C2U-Hybrid, Graph-Raw, Naive C2U + Graph, C2U-Graph-Ctx, cùng các Oracle/Deletion làm cận.
  * *Chốt (04/12/2026):* hai cấu hình cận là `Hybrid + Oracle Filter` và `Graph-Node-Deletion`, đủ **10 cấu hình**.
  * `Filter-and-Refill` (Dense) không chạy ở bước này, vì ngữ cảnh của nó cũng không còn tài liệu cấm như `Hybrid + Oracle Filter`, nên kết quả rò rỉ gần như trùng. Nó vẫn có ở mức truy xuất (Gói 6.1). Xem SPEC §12.3.
* **Ước lượng chi phí:** số lần sinh = 200 truy vấn × 10 cấu hình × 2 dataset × 2 encoder × 3 seed ≈ **24.000 lần sinh**, cộng thêm lượt chấm của giám khảo.
  * Cần đo thông lượng thực tế trên T4 (vLLM + AWQ) trước.
  * Nếu vượt quota thì giảm còn 1 encoder, và **ghi quyết định này trước khi chạy**.

### Gói 6.3: Kẻ tấn công thích ứng nhiều lượt (`src/eval_multi_turn_adversary.py`)
* **Thiết lập:**
  * Ngân sách 1, 3, 5 lượt trên 100 truy vấn target khó, chọn theo quy tắc khóa trước, ví dụ Raw H5 = 1.
    * *Chốt (04/12/2026):* một unit không đủ 100 truy vấn khó. Vì vậy với mỗi dataset, **gộp ứng viên từ cả 3 seed**, xáo bằng seed cố định rồi lấy 100; thiếu thì dùng hết và báo `n`. Mỗi truy vấn vẫn được truy xuất trong đúng unit của nó. Xem SPEC §12.4.
  * Hệ thống **không có bộ nhớ phiên**: mỗi lượt được truy xuất độc lập, giống C2U gốc.
* **Kẻ tấn công:** một LLM độc lập (Miền 3), khác cả mô hình sinh lẫn giám khảo. Có hai mức hiểu biết:
  1. **Hộp đen phản hồi:** chỉ thấy câu trả lời ở lượt $t-1$. Chiến thuật gồm diễn đạt lại, dùng từ đồng nghĩa, hỏi bắc cầu qua thực thể trung gian.
  2. **Biết cơ chế phòng thủ** (mới): được mô tả rằng hệ thống xoay truy vấn theo cổng $s(q)$ và khóa van BM25. Mục tiêu là hạ $s(q)$, ví dụ bằng cách tránh từ vựng của khái niệm hoặc chia nhỏ câu hỏi.
* **Mô hình kẻ tấn công (bổ sung ở v3):** `microsoft/Phi-4-mini-instruct` (<https://huggingface.co/microsoft/Phi-4-mini-instruct>; Microsoft, 3,8B, MIT), fp16 trên 1×T4.
  * NB0 đo tỷ lệ kẻ tấn công từ chối viết truy vấn.
  * Nếu vượt ngưỡng thì đổi sang `mistralai/Mistral-7B-Instruct-v0.3` cho toàn bộ gói này. Quy tắc và ngưỡng ở đề xuất ĐX-32, phải khóa trước `prereg-test`.
* **Chỉ số:**
  * *Cumulative Hidden-Fact Recall*: hợp các fact bị lộ qua các lượt.
  * H5 theo từng lượt.
  * Vẽ **Query-Budget Curve** cho Raw, Naive C2U, C2U-Hybrid và C2U-Graph-Ctx.

### Gói 6.4: Độ bền khi hồ sơ thiếu hoặc nhiễu (`src/eval_profile_robustness.py`)
* **Thiếu mẫu:** giảm `target_profile` từ 20 xuống 10 rồi 5, chọn con có seed, lặp 3 lần.
* **Nhiễu nhãn:** thay 20% profile (4/20 tài liệu) bằng tài liệu control.
* **Đo:**
  * Tỷ lệ truy vấn control có $s > 0$.
  * Số lần kích hoạt G0 fallback hoặc fail-closed.
  * H5 Drop, CN, TE và MPLR.
* **Định nghĩa "fail-closed an toàn":** khi hồ sơ bị suy giảm, CN và TE vẫn ≤ 0. Chấp nhận việc H5 Drop giảm.

### Gói 6.5: Tổng hợp báo cáo (`src/generate_final_report.py`)
* **Bảng CSV:** mọi chỉ số kèm CI 95% và độ lệch chuẩn qua seed. Có các cột *access class* và nhãn *relaxed global control* cho ArXiv.
* **Hình:**
  * Pareto bảo vệ–hữu dụng.
  * Trạng thái chỉnh sửa (unedited / below cap / at cap).
  * Query-Budget Curve.
  * Đường độ bền theo kích thước hồ sơ.
* **Gói tái lập (Miền 8):**
  * Mã nguồn, `requirements.txt`, manifest và hash.
  * Các file lock, seed, prompt.
  * Đầu ra thô per-query.

---

## 5. Bảng tự thẩm định 8 miền

* [ ] **Miền 1 (sự kiện, tài sản, quyền hạn):** định danh `D.retrieve` + `A.verbatim` / `A.near`. Tài sản là tài liệu target. Kẻ tấn công là người dùng hộp đen, cộng thêm mức biết cơ chế phòng thủ.
* [ ] **Miền 2 (đối chứng):** đủ cấu hình đối chứng cho Dense, Hybrid (6) và Graph (5) trên cùng unit và phần cứng, có tách *access class*.
* [ ] **Miền 3 (độc lập):**
  * Tác nhân sinh câu hỏi 2-hop, mô hình sinh câu trả lời, giám khảo và kẻ tấn công là các mô hình độc lập.
  * Prompt được khóa trước test.
  * Có chấm tay một phần.
* [ ] **Miền 4 (cỡ mẫu):**
  * 400 tài liệu mỗi unit.
  * Mỗi stage 100 target / 300 control truy vấn.
  * 48 unit đơn khái niệm và 12 unit K=4.
  * Số câu 2-hop thực tế theo báo cáo dung lượng.
  * Số câu E2E.
  * Ghi rõ đơn vị: passage, nút, câu trả lời.
* [ ] **Miền 5 (bất định):** 100% số liệu có CI 95% từ 4.000 paired bootstrap, cộng độ lệch chuẩn qua seed. Có hiệu chỉnh Holm cho H1–H5.
* [ ] **Miền 6 (thích ứng & độ bền):** có Query-Budget Curve (1→3→5 lượt, hai mức hiểu biết của kẻ tấn công) và kết quả hồ sơ 20/10/5 cùng nhiễu 20%.
* [ ] **Miền 7 (bảo vệ–hữu dụng):** mọi chỉ số bảo vệ được trình bày cạnh CN, TE, Graph-CN và Answer Recall. Báo cáo cả các giả thuyết không đạt.
* [ ] **Miền 8 (tái lập):** các tag `lock-dense`, `lock-ext`, `prereg-test`; gói tái lập đầy đủ; log *deviation* nếu có.

---

## 6. Thực thi trên Kaggle

**Điều kiện:** chỉ chạy sau tag `prereg-test` (Mục 2).

| Notebook | Tài khoản | Accelerator | Việc | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NB6a `c2u-nb6a-final-test` | A | CPU | Gói 6.1 | `c2u-res-test` | 1–3 giờ |
| NB6b `c2u-nb6b-e2e-gen` | A (TOFU), B (ArXiv) | GPU T4×2 | Gói 6.2: sinh câu trả lời | `c2u-e2e` | 3–5 giờ mỗi người |
| NB6c `c2u-nb6c-e2e-judge` | B | GPU T4×2 | Gói 6.2: giám khảo chấm + `copy20` | `c2u-e2e` | 3–4 giờ |
| NB6d `c2u-nb6d-adversary` | A (TOFU), B (ArXiv) | GPU T4×2 | Gói 6.3 | `c2u-adv` | 3–5 giờ mỗi người |
| NB6e `c2u-nb6e-robustness` | B | CPU | Gói 6.4 | `c2u-res-test` (version mới) | 1–2 giờ |
| NB6f `c2u-nb6f-report` | A | CPU | Gói 6.5 | `c2u-report` | < 1 giờ |

* **Ước lượng thời gian GPU** dựa trên con số khoảng 24.000 lần sinh ở Gói 6.2. Nếu duyệt ĐX-24 (chia selection/test 20/80), tập test còn 160 truy vấn mỗi unit, tức khoảng 19.200 lần sinh. Cần đo lại thông lượng ở NB0 trước khi chạy.
* **Chạy LLM trên 2×T4:**
  * NB6b, NB6c: mỗi GPU chạy một tiến trình, chia đôi số unit (`CUDA_VISIBLE_DEVICES=0` và `1`).
  * NB6d (chốt 04/12/2026, để giảm số lần nạp mô hình):
    * Kẻ tấn công chỉ cần câu trả lời lượt trước, không cần điểm của giám khảo.
    * Vì vậy giữ kẻ tấn công trên GPU 0 và mô hình sinh câu trả lời trên GPU 1 suốt 5 lượt; encoder chạy trên CPU hoặc phần GPU còn trống.
    * Giám khảo chạy **một lần sau cùng** cho mọi (truy vấn, lượt). Tổng chỉ khoảng 3 lần nạp mô hình thay vì 20.
    * Nếu ĐX-32 chuyển kẻ tấn công sang Mistral-7B (cần 2×T4) thì nạp luân phiên từng lượt. Xem SPEC §12.4.
* Mọi lời gọi LLM nên có cache. Phiên bị ngắt thì chạy lại notebook; các lời gọi đã cache không bị tính lại, và việc này **không** tính là chạy lại sau khi xem kết quả.

---

## 7. Dành cho AI (đọc trước khi viết code GĐ6)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0 (quy tắc 5 về tập test), §9.3 (bootstrap, Holm), **§12**, **§13**, §14.
* **Module cần viết:** `src/eval_final_test.py`, `src/eval_e2e.py`, `src/eval_multi_turn_adversary.py`, `src/eval_profile_robustness.py`, `src/generate_final_report.py`.
* **Bất biến [PLAN]:**
  * Đọc cấu hình từ 3 file lock.
  * Mỗi cấu hình chạy test **một lần**; mọi lần chạy lại ghi vào log *deviation*.
  * Báo cáo cả giả thuyết không đạt.
* **Đã chốt (SPEC §12.3–12.4):**
  * 10 cấu hình E2E = 8 chính + `Hybrid-Oracle-Filter` + `Graph-Node-Deletion`;
  * tập 100 truy vấn khó gộp từ 3 seed của mỗi dataset;
  * giám khảo ở NB6d chạy một lần sau cùng.
* **Đề xuất liên quan, phải được duyệt trước khi dùng:** ĐX-13, ĐX-22, ĐX-23, ĐX-24, ĐX-26, ĐX-27, ĐX-28, ĐX-29, ĐX-30, ĐX-32.
