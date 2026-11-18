# Dàn ý thuyết trình: phần cải tiến Hide&Seek dưới tương quan cao (12 slide, ~15 phút)

Số liệu đã đối chiếu với `summary.txt` / `metrics.jsonl` trên máy ảo. Dữ liệu tổng hợp lấy **seed 100–109 (xác nhận)** làm số chính; seed 0–9 chỉ để khám phá, và luôn ghi rõ dùng bộ nào.
Sơ đồ bằng chứng: **fig5_evidence_map.png** (mỗi luận điểm, con số, thư mục nguồn). Dùng nó làm slide 1 (xem trước) hoặc slide 12 (tổng kết).

## Câu chuyện một dòng
Hide&Seek hỏng ở tương quan cao, ngay trong bài gốc → các sửa nhanh không chạm nguyên nhân → chẩn đoán: lỗi nằm ở tín hiệu huấn luyện → distill là bản triển khai được của giải pháp oracle → có lợi trong phạm vi hẹp, có điểm yếu rõ, và accuracy không phát hiện được lỗi.

## Trình tự slide

| # | Câu slide trả lời | Thông điệp | Bằng chứng (số) | Nguồn (results_raw/) | Hình |
|---|---|---|---|---|---|
| 1 | **Lỗ hổng bắt đầu ở đâu?** | Hide&Seek chọn sai feature khi huấn luyện ở ρ = 0,9, ngay trong bài gốc | F1 Syn5 / Syn6 = 43,5 / 28,8 (seed 100–109); bài gốc ghi 40,5 / 35,5; test ở ρ = 0 vẫn hỏng (37 / 22), nên không phải dịch chuyển phân phối | val_rho09, dst_main, wh_equi | fig5 cột 1 |
| 2 | Vì sao đáng quan tâm? | Trên dữ liệu thật, 4/11 bộ hỏng nặng và chất lượng dự đoán không báo | superconduct cao: F1 19,4 so với 96,2 nhưng AUC 0,813 so với 0,816; Spearman +0,79 giữa tương quan và mức hỏng | real_x_v2 | **fig1** |
| 3 | Sao không sửa nhanh bằng λ, ensemble, VIB, quantum? | 16 hướng đã thử, đều chỉnh regularizer hoặc kiến trúc, không chạm nguyên nhân | λ nhỏ: FDR cao; λ lớn: quá thưa; quantum +0,55 F1 (5/10 seed), không vượt đối chứng cổ điển | earlier_phase, bảng "đã loại" trong báo cáo | bảng |
| 4 | Nguyên nhân là gì? | Lỗi nằm ở tín hiệu huấn luyện, không phải mô hình thiếu khả năng | Giả thuyết "không phân biệt được" bị bác: oracle mixed F1 95,7 / 95,2 (đều), 96–98 (khối, Toeplitz), 10/10 seed; liều: 100% → 41 / 31, 80% → 68 / 73, 50% → 96 / 91 | corr_robust_…204538, abl_share*, cov_*_oracle | **fig2** |
| 5 | Vì sao chọn hướng distill? | Oracle không triển khai được (cần biết generator); distill thay generator bằng teacher | Teacher gán nhãn cho đầu vào giả ít tương quan; đối chứng cùng tương quan chỉ +1,6 / +4,1, nên lợi ích đến từ việc giảm tương quan | dst_control_same_corr | sơ đồ cách làm |
| 6 | Cải thiện được gì trên dữ liệu tổng hợp? | Rõ khi tương quan đều, nhỏ hoặc âm trên cấu trúc khác | Đều: +15,8 / +35,2 (10/10); khối +5,9 / +1,8 / +8,4; Toeplitz −3,3 / +0,1 / +11,1 | val_rho09, cov_block, cov_toeplitz | bảng |
| 7 | Trên dữ liệu thật thì sao? | Chắc chắn ở 2 trong 4 bộ hỏng nặng | house_sales +6,7 / +9,4; superconduct +13,5 / +27,6; elevators Syn6 +7,0; Ailerons ~0 | real_x_v2 | **fig4** |
| 8 | Vì sao giảm khi đổi dữ liệu? | Trần cải thiện co lại khi tương quan thấp, và nhãn teacher sai nhất đúng nơi lợi nhất | Đảo lớp 38% (superconduct cao, β = 0) so với 15% (Higgs thấp); sai số nhãn 0,271 so với 0,031 trên dòng thật | cpu_runs/diag_teacher.* | **fig3** |
| 9 | Accuracy có thấy cải thiện không? | Không: accuracy không phát hiện được collapse | Chênh dưới 1,2 điểm giữa fixed, distill, indep ở 22 ô; superconduct cao Syn5: mô hình chọn đúng (indep) có accuracy thấp hơn, 73,62 so với 73,88 | acc_equi, acc_block, acc_toep, acc_real_x | bảng |
| 10 | Điểm yếu là gì? (trả lời phản biện trước) | Distill hẹp hơn "giúp 3/4 bộ" | Gây hại có ý nghĩa ở 3 ô; trung bình −0,65 trên 12 ô khỏe; bỏ superconduct cao còn +0,8; λ = 0,1 thắng distill ở superconduct (56,7 / 61,1 so với 32,9 / 52,4) nhưng −22,0 trên 12 ô khỏe; seed chồng lấn dòng nên p-value lạc quan | real_x_v2, real_x_lam01, audit_real_x.py | bảng |
| 11 | Quy trình có đáng tin không? | Mọi thử nghiệm đặt tiêu chí trước và kiểm tra trên bộ giữ lại; kết quả âm được báo cáo | ep1000: bộ phát triển +8,0, bộ giữ lại −2,8 (3/18 ô); group masking: F1 feature âm 17/22 ô; whitening: wh_sel +1,0 / +0,1, wh_pred −6,5 / −1,2, wh_both −8,5 / −9,9 | real_x_ep1000, real_x_group, wh_equi | bảng |
| 12 | Kết luận | Chẩn đoán vững; distill là biện pháp có điều kiện; chưa phải phương pháp tổng quát | Trung bình distill +2,6 trên 22 ô, 71% từ superconduct cao; hướng tiếp theo: teacher có prior cấu trúc, dữ liệu thật có nhãn thật | tất cả | **fig5** |

## Sơ đồ bằng chứng cần tạo (chạy `make_evidence_figures.py`)

Tất cả vẽ từ số liệu thô, chú thích tiếng Việt, tên dữ liệu giữ tiếng Anh. Lệnh: `python make_evidence_figures.py --results <thư mục results_raw>`.

| Hình | Chứng minh điều gì | Slide | Dữ liệu cần |
|---|---|---|---|
| figA_f1_vs_rho | F1 theo ρ (kiểu hình bài gốc): distill giúp ở ρ = 0,9, ở ρ thấp chênh nhỏ | 6 | val_rho00/05/09 (đã có) |
| figB_switch_box | Box plot switch accuracy (kiểu hình bài gốc): fixed thất thường, distill ổn định | 4, 5 | dst_main, corr_robust_…204538 (đã có) |
| figC_curves | Đường cong huấn luyện: fixed bị ép chọn quá ít khi λ tăng | 4 | **cần chạy thêm** curve_equi trên máy ảo |
| figD_forest | ΔF1 từng ô kèm khoảng tin cậy: lợi ở đâu, hại ở đâu | 7, 10 | real_x_v2 (đã có) |
| figE_acc_vs_f1 | Accuracy không phát hiện lỗi chọn feature | 9 | **cần tải** acc_real_x |
| figF_lambda | Giảm λ không thay được distill | 10 | **cần tải** real_x_lam01, real_x_lam003 |

Cùng fig1 đến fig5 (vẽ bằng `make_figures.py`, `make_evidence_map.py`) tạo thành bộ hình đầy đủ.

## Cách nói ba chỗ khó
- **"Lỗ hổng" (slide 1):** nói rõ lỗ hổng là *của bài gốc ở ρ = 0,9*, không phải của dữ liệu hay cài đặt riêng.
- **"Vì sao hướng này" (slide 5):** lý do chọn không phải "thử cái mới", mà là oracle đã chứng minh tín hiệu huấn luyện là nguyên nhân; distill là cách thay oracle bằng thứ triển khai được.
- **"Cải thiện gì" (slide 6–9):** luôn kèm phạm vi ("tương quan đều và cao") và nói thẳng accuracy không đổi.

## Câu hỏi dễ bị hỏi và câu trả lời có số
- *Có phải distill chỉ làm mô hình chọn nhiều hơn?* Một phần: trên dữ liệu thật, mức tăng tỉ lệ chọn tương quan +0,65 với mức tăng F1 (+0,98 theo seed ở superconduct Syn5), switch accuracy vẫn ~0,2. Giảm λ xuống 0,1 cho kết quả tốt hơn distill ở superconduct, nhưng làm 12 ô khỏe tệ đi 22 điểm; ở house_sales λ = 0,1 còn kém fixed (72,0 / 71,3 so với 80,6 / 75,9) trong khi distill lên 87,4 / 85,3. Trên 8 ô hỏng nặng trung bình +5,0 (λ = 0,1) so với +8,5 (distill).
- *Accuracy thì sao?* Gần như không đổi: dưới 1,2 điểm ở 22 ô (trung bình 76,3 / 76,1 / 76,6 cho fixed / distill / indep) và ≤ 0,25 điểm ở dữ liệu tổng hợp, trong khi F1 chọn feature chênh tới 77 điểm. Accuracy không phát hiện được collapse.
- *Sao không có phương pháp tổng quát?* Đã thử 16 hướng, không hướng nào qua kiểm tra giữ lại; nút thắt là nhãn teacher ngoài miền dữ liệu (oracle label đạt 94–99).
- *Distill có đáng dùng không?* Có điều kiện: tương quan cao và đều; trung bình +0,8 nếu bỏ superconduct cao.
- *Nhãn thật?* Chưa; nhãn là Syn trên đặc trưng thật, chưa đo được F1 trên bài toán thật. Chưa thử các benchmark gốc (California, Credit Default, TCGA, MNIST) vì distill cần đặc trưng liên tục.
- *Seed có độc lập không?* Không hoàn toàn: mỗi seed lấy 12.000 trên 14–22 nghìn dòng, nên độ lệch chuẩn và p-value lạc quan.

## Lưu ý trung thực cho slide
- Hình 2: điểm 25% là hỗn hợp {0; 0,3; 0,6; 0,9}, khác các điểm còn lại.
- Số seed 0–9 và 100–109 khác nhau (fixed Syn6: 30,7 và 28,8); luôn ghi rõ dùng bộ nào.
- Chưa kiểm chứng trực tiếp: giải thích về Ailerons cao, lý do bộ lọc theo bất đồng thất bại, lý do whitening không giúp.
