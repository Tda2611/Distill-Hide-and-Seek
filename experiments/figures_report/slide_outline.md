# Dàn ý thuyết trình (10 slide, ~12 phút)

Số liệu đã đối chiếu với summary.txt trên máy ảo (real_x_v2, real_x_group, real_x_ep1000, wh_equi).
Protocol chính cho dữ liệu tổng hợp: **seed 100–109 (xác nhận)**; seed 0–9 chỉ để khám phá.

| # | Slide | Thông điệp (1 câu) | Số / hình |
|---|---|---|---|
| 1 | Vấn đề | Hide&Seek huấn luyện ở tương quan cao ρ = 0,9 chọn sai feature, dù test ở ρ = 0 | Syn5 / Syn6 F1 = 41 / 31 (seed 0–9; seed 100–109: 43,5 / 28,8), seed tệ nhất 10–20 |
| 2 | Chẩn đoán: lỗi nằm ở tín hiệu huấn luyện | Cho selector thấy dữ liệu ít tương quan với nhãn đúng thì F1 lên 93–99 trên cả 3 cấu trúc | oracle mixed: đều 95,7 / 95,2; khối 97,7 / 96,1 / 96,4; Toeplitz 98,3 / 97,1 / 96,4, 10/10 seed |
| 3 | Đáp ứng theo liều | Tác dụng tăng dần theo tỉ lệ dữ liệu ít tương quan | **fig2**: 100% → 41/31; 80% → 68/73; 50% → 96/91 |
| 4 | Biện pháp triển khai được: distill | Teacher gán nhãn cho đầu vào giả ít tương quan | Tương quan đều (seed 100–109): +15,8 / +35,2 (10/10); đối chứng cùng tương quan chỉ +1,6 / +4,1 |
| 5 | Phụ thuộc cấu trúc | Chỉ rõ trên tương quan đều; khối và Toeplitz nhỏ hoặc âm | khối +5,9 / +1,8 / +8,4; Toeplitz −3,3 / +0,1 / +11,1 |
| 6 | Trên đặc trưng thật | 4/11 bộ hỏng nặng, 5 vừa, 2 không; mức hỏng tăng theo tương quan | **fig1**: Spearman +0,79; superconduct cao 19 / 25 so với 96 |
| 7 | Distill trên dữ liệu thật | Chắc chắn ở 2/4 bộ hỏng nặng (house_sales, superconduct); gây hại nhỏ nhưng có ý nghĩa ở 3 ô; trung bình −0,65 ở 12 ô fixed đã tốt | **fig4**: superconduct +13,5 / +27,6; house_sales +6,7 / +9,4; elevators +2,3 / +7,0; Ailerons ~0; bộ thấp −0,2 đến −2,8 |
| 8 | Vì sao giảm khi đổi dữ liệu | Trần co lại khi tương quan thấp; nhãn teacher sai nhất đúng nơi lợi nhất | **fig3**: đảo lớp 38% (superconduct cao, β = 0) so với 15% (Higgs thấp) |
| 9 | Các hướng đã loại (điểm mạnh về phương pháp) | Mọi thử nghiệm đều đặt tiêu chí trước, kiểm tra trên bộ giữ lại | ep1000: dev +8,0 nhưng giữ lại −2,8 (3/18 ô); group masking: F1 feature âm 17/22 ô; whitening: wh_sel +1,0 / +0,1, wh_pred −6,5 / −1,2, wh_both −8,5 / −9,9 |
| 10 | Kết luận và hạn chế | Chẩn đoán vững; distill là biện pháp một phần; nhãn trên dữ liệu thật là nhãn giả | Trung bình distill +2,6 trên 22 ô, 71% từ superconduct cao; bỏ ô đó còn +0,8; hỏng mà AUC không đổi (0,813 so với 0,816) |

## Câu hỏi dễ bị hỏi và câu trả lời có số
- *Sao không có phương pháp tổng quát?* Đã thử 16 hướng, không hướng nào qua kiểm tra giữ lại; nút thắt là nhãn teacher ngoài miền dữ liệu (oracle label đạt 94–99).
- *Có phải distill chỉ làm mô hình chọn nhiều hơn?* Một phần: trên dữ liệu thật, mức tăng tỉ lệ chọn tương quan +0,65 với mức tăng F1 (và +0,98 theo seed ở superconduct Syn5), switch accuracy vẫn ~0,2. Đối chứng fixed với λ nhỏ hơn đang chạy; nếu nó bằng distill thì distill không cần cho dữ liệu thật.
- *Distill có đáng dùng không?* Có điều kiện: tương quan cao và đều; trung bình +0,8 nếu bỏ superconduct cao.
- *Nhãn thật?* Chưa; nhãn là Syn trên đặc trưng thật, chưa đo được F1 trên bài toán thật.
- *Seed có độc lập không?* Không hoàn toàn: mỗi seed lấy 12.000 trên 14–22 nghìn dòng, nên độ lệch chuẩn thấp hơn thực tế.

## Lưu ý trung thực cho slide
- Hình 2: điểm 25% là hỗn hợp {0; 0,3; 0,6; 0,9}, khác các điểm còn lại.
- Số seed 0–9 và 100–109 khác nhau (fixed Syn6: 30,7 và 28,8); luôn ghi rõ dùng bộ nào.
- Chưa kiểm chứng trực tiếp: giải thích về Ailerons cao, lý do bộ lọc theo bất đồng thất bại, lý do whitening không giúp.
