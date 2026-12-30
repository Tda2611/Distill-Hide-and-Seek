# Yêu cầu cho Codex: viết báo cáo Hide&Seek với teacher–distillation

## 1. Việc cần làm

Viết báo cáo nghiên cứu bằng tiếng Việt về việc cải thiện chất lượng chọn đặc trưng của Hide&Seek khi các đặc trưng tương quan cao. Chỉ dùng số trong tài liệu này và trong các file kết quả được liên kết. Mọi đường dẫn tính từ thư mục chứa file này.

Cấu trúc đề xuất: (1) vấn đề, (2) phương pháp, (3) thiết lập thí nghiệm, (4) kết quả synthetic, (5) kết quả trên đặc trưng thực, (6) dữ liệu ngoài và nhãn thật, (7) hạn chế, (8) kết luận.

## 2. Phương pháp

Hide&Seek chọn đặc trưng theo từng mẫu bằng mạng selector và predictor.

1. Huấn luyện teacher trên dữ liệu train gốc.
2. Sinh thêm dữ liệu với tương quan được điều chỉnh.
3. Teacher gán nhãn mềm cho dữ liệu sinh thêm.
4. Huấn luyện Hide&Seek trên dữ liệu gốc cùng dữ liệu sinh thêm.

`fixed` là baseline, `distill` là phương pháp đề xuất, `indep` và `distill_oracle` là đối chứng chẩn đoán cần thông tin mà dữ liệu thực thường không có. Code: [corr_robust_pilot.py](../utils/corr_robust_pilot.py), [synthetic_distill_all.py](../utils/synthetic_distill_all.py), [real_x_pilot.py](../utils/real_x_pilot.py).

Chỉ số chính là feature F1 (%), so mask được chọn với đặc trưng đúng.

## 3. Synthetic, tương quan 0,9 (seed 100–109)

Feature F1 (%), fixed → distill (số seed có lợi trên 10).

| Cấu trúc tương quan | Syn4 | Syn5 | Syn6 | Nguồn |
|---|---|---|---|---|
| Đều | 68,8 → 72,7 (10) | 43,5 → 59,2 (10) | 28,8 → 64,0 (10) | [val_rho09](ket_qua_cho_codex/val_rho09/summary.txt) |
| Khối | 77,5 → 83,4 (8) | 77,0 → 78,9 (8) | 73,7 → 82,0 (10) | [cov_block](ket_qua_cho_codex/cov_block/summary.txt) |
| Toeplitz | 87,0 → 83,7 (2) | 74,2 → 74,3 (4) | 65,2 → 76,4 (9) | [cov_toeplitz](ket_qua_cho_codex/cov_toeplitz/summary.txt) |

Một đợt khác với Syn3 và Syn4 (tương quan đều): [syn_confirm_rho09](ket_qua_cho_codex/syn_confirm_rho09/summary.txt). Đợt thử 5 seed cho thấy Syn1 và Syn2 giảm nhẹ: [syn_retry_rho0.9](ket_qua_cho_codex/syn_retry_rho0.9/summary.txt).

## 4. Đặc trưng thực, nhãn tổng hợp (Syn5/Syn6, seed 0–9, λ = 0,3)

Nguồn: [summary](ket_qua_cho_codex/real_x_v2/summary.txt), [từng lượt chạy](ket_qua_cho_codex/real_x_v2/metrics.jsonl), [config](ket_qua_cho_codex/real_x_v2/config.json).

Nhóm tương quan cao mà fixed suy giảm mạnh so với đối chứng `indep`:

| Bộ | \|corr\| trung bình | Syn5: fixed → distill | Syn6: fixed → distill |
|---|---:|---|---|
| Superconduct | 0,88 | 19,4 → 32,9 (9/10) | 24,8 → 52,4 (10/10) |
| House Sales | 0,31 | 80,6 → 87,4 (10/10) | 75,9 → 85,3 (9/10) |
| Elevators | 0,28 | 82,3 → 84,6 (7/10) | 75,3 → 82,3 (8/10) |
| Ailerons | 0,42 | 74,7 → 74,5 (5/10) | 75,8 → 77,1 (6/10) |

Các ô còn lại (Higgs, House 16H, và nhóm tương quan thấp) hầu như không đổi hoặc giảm nhẹ; xem summary và đưa đầy đủ vào phụ lục.

Đối chứng λ = 0,1: [real_x_lam01](ket_qua_cho_codex/real_x_lam01/summary.txt). Trên Superconduct, fixed với λ = 0,1 đạt 56,7 (Syn5) và 61,1 (Syn6), cao hơn distill; trên House Sales chỉ đạt 72,0 và 71,3.

## 5. Dữ liệu ngoài và nhãn thật

| Bộ | Chỉ số (test) | fixed → distill | Nguồn |
|---|---|---|---|
| California (nhãn tổng hợp) | Feature F1 | 84,8 → 79,8; đối chứng same-corr 81,8 | [summary](ket_qua_cho_codex/california_distill_test_confirm/summary.json) |
| TCGA (nhãn thật) | Jaccard top-5 | 0,129 → 0,112 | [fixed](ket_qua_cho_codex/tcga_v2_test_fixed/summary.json), [distill](ket_qua_cho_codex/tcga_v2_test_distill/summary.json) |
| Credit Default (nhãn thật) | Jaccard top-5 | fixed 0,336; chưa có file distill | [fixed](ket_qua_cho_codex/credit_test_fixed/summary.json) |

TCGA dùng λ khác nhau (fixed 0,3, distill 0,6). Không đưa số distill của Credit vào báo cáo vì chưa tìm được file gốc.

## 6. Hình có sẵn

- [Mức hỏng theo tương quan](figures_report/fig1_gap_vs_correlation.png)
- [Sai số nhãn của teacher](figures_report/fig3_teacher_label_error.png)
- [Trần cải thiện và mức đạt được](figures_report/fig4_ceiling_vs_achieved.png)
- [F1 theo tương quan](figures_report/figA_f1_vs_rho.png)
- [Accuracy so với F1](figures_report/figE_acc_vs_f1.png)
- [Ảnh hưởng của λ](figures_report/figF_lambda.png)

Kiểm tra số trong hình khớp với bảng trước khi chèn.

### Hình chính (vẽ bằng [ve_bieu_do_bao_cao.py](ve_bieu_do_bao_cao.py), seed 100–109)

- [Chọn đặc trưng chuyển mạch](figures_report/bc_switch_accuracy.png). Chú thích: "Độ chính xác chọn đặc trưng X11 tại ρ = 0,9 (10 seed, mỗi chấm là một seed)."
- [F1 theo tương quan](figures_report/bc_f1_theo_tuong_quan.png). Chú thích: "F1 chọn đặc trưng tại ρ = 0; 0,5; 0,9, huấn luyện và đánh giá cùng ρ (trung bình ± độ lệch chuẩn, 10 seed)."

Nguồn của hai hình: các run `val_rho00`, `val_rho05`, `val_rho09` trong `hs_all_results.zip`.

## 7. Quy tắc viết

- Ghi rõ ở mọi bảng mục 4 rằng nhãn và đặc trưng đúng là tổng hợp. Không viết là "cải thiện trên dữ liệu thực" mà không kèm điều này.
- Kết luận đúng mức: distill là biện pháp có điều kiện, có lợi ở một số cấu hình tương quan cao; chưa phải phương pháp tổng quát.
- Nêu cả các ô không đổi hoặc giảm, gồm California và TCGA.
- Jaccard chỉ đo độ ổn định, không đo độ đúng.
- Không khẳng định ý nghĩa thống kê: các seed dùng chung dữ liệu nên không độc lập hoàn toàn.
- Nói rõ hạn chế λ ở mục 4.

Code và kết quả được liên kết nằm trong repo https://github.com/Tda2611/Hide-Seek, nhánh `bao-cao`.
