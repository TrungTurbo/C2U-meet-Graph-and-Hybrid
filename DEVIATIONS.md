# DEVIATIONS.md

> Nhật ký ghi lại mọi sai lệch có chủ đích, fallback hoặc lần chạy lại so với Plan đã khóa (`Plan/00_Setup_chung.md`, `Plan/Plan_trien_khai_giai_doan_1..6.md`, `Plan/99_Dac_ta_cho_AI.md`).

| Ngày | Giai đoạn / NB | Mục liên quan | Mô tả sai lệch / Fallback | Lý do | Người ghi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 04/12/2026 | GĐ1 Bước 0 | C-03 (`SPEC §5.6`) | Giữ khớp nguyên từ `\b...\b` theo SPEC §2.3 và bổ sung dạng số nhiều/biến thể vào `configs/{tofu,amazon,arxiv}_keywords.yaml` (Phương án 2 đã duyệt) | Với YAML cũ, `\b...\b` làm TOFU chỉ còn 415 < 520 dòng target bắt buộc; bổ sung biến thể giúp đạt 762 target và vẫn chặn sạch khớp nhầm chuỗi con (`manifests/keyword_check.json`) | User + AI |
