# OPEN_QUESTIONS.md

> Không còn câu hỏi mở chặn triển khai cho GĐ1–GĐ4.

## 1. Lịch sử câu hỏi đã chốt

* **Q-01:** ArXiv K=4 (`arxiv_multi_seed{1,2,3}`): dùng `1.200` truy vấn control mỗi stage (**Đã chốt** ở SPEC v3.3/v3.4, thay đổi `C-02`).
* **Q-05:** `C-03` (`SPEC §2.3` & `§5.6`): giữ khớp nguyên từ `\b...\b` và bổ sung các dạng số nhiều/biến thể hợp lệ vào `configs/{tofu,amazon,arxiv}_keywords.yaml` (**Đã chốt Phương án 2** ngày 04/12/2026; log tại [DEVIATIONS.md](file:///home/marisnguyen/Documents/Project001/DEVIATIONS.md) và [keyword_check.json](file:///home/marisnguyen/Documents/Project001/manifests/keyword_check.json)).

## 2. Đề xuất `[ĐX]` trong `Plan/99_Dac_ta_cho_AI.md` §16

* **Đã duyệt:** `ĐX-10` (huấn luyện ACR cho 12 unit `arxiv_multi` → tổng 60 unit).
* **Không duyệt:** `ĐX-12` (own-label dùng `control_label` và xét mọi tài liệu trong Top-K, kể cả target).
* **Chờ duyệt:** `ĐX-01..09`, `ĐX-11`, `ĐX-13..32` (xem chi tiết tại [99_Dac_ta_cho_AI.md](file:///home/marisnguyen/Documents/Project001/Plan/99_Dac_ta_cho_AI.md) §16).
