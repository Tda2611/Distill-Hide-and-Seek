# Bối cảnh nghiên cứu: Hide&Seek với teacher–distillation

Tài liệu bàn giao cho Claude, tổng hợp từ mã và báo cáo trong repo cùng bảng kết quả người thực hiện cung cấp trong cuộc trò chuyện. Cần đối chiếu file kết quả gốc trước khi sử dụng các số liệu như kết luận cuối cùng.

## 1. Mục tiêu và vấn đề

Hide&Seek là phương pháp chọn đặc trưng theo từng mẫu bằng mạng selector và predictor. Nhóm nghiên cứu quan sát thấy chất lượng khôi phục đặc trưng quan trọng có thể suy giảm mạnh khi dữ liệu huấn luyện có tương quan cao, dù chất lượng dự đoán vẫn khá tốt. Mục tiêu của hướng hiện tại là cải thiện **chất lượng lựa chọn đặc trưng**, không nhất thiết tăng accuracy.

Chỉ số cần phân biệt:

- **Feature F1, TPR, FDR:** so sánh mask với đặc trưng ground truth; chỉ tính trực tiếp khi benchmark có ground truth.
- **Accuracy, AUC, PR-AUC, cross-entropy:** chất lượng dự đoán nhãn, không tự chứng minh mask đúng.
- **Jaccard top-5:** mức giống nhau giữa tập 5 đặc trưng được chọn qua các lượt huấn luyện. Đây là độ ổn định, không phải độ đúng hay bằng chứng nhân quả.

## 2. Hướng cải tiến: teacher–distillation

1. Huấn luyện một **teacher** trên dữ liệu train ban đầu và nhãn có sẵn.
2. Sinh dữ liệu bổ sung với cấu trúc tương quan được điều chỉnh, thường giảm tương quan so với tập gốc.
3. Cho teacher dự đoán xác suất/nhãn mềm trên dữ liệu bổ sung.
4. Dùng dữ liệu gốc và dữ liệu bổ sung có nhãn mềm để huấn luyện Hide&Seek, sau đó đánh giá trên dữ liệu giữ lại theo protocol của từng thí nghiệm.

Teacher dùng để tạo tín hiệu huấn luyện bổ sung. Không mặc định mô tả teacher như một tầng nối tiếp bắt buộc trước Hide&Seek khi suy luận.

Động cơ là thí nghiệm **oracle mixed**: trong synthetic, khi có bộ sinh và công thức nhãn thật, có thể tạo dữ liệu ít tương quan với nhãn đúng để kiểm tra tiềm năng. Oracle là đối chứng chẩn đoán, không phải cách triển khai thông thường trên dữ liệu thực. Distill thay nhãn oracle bằng dự đoán teacher; vì vậy dữ liệu giả ngoài phân phối có thể khiến teacher gán nhãn sai.

Các biến thể và dữ liệu so sánh cần xem cấu hình gốc: `fixed` là Hide&Seek theo protocol baseline; `distill` dùng teacher; `same-corr` là đối chứng sinh bổ sung với cấu trúc tương quan tương ứng. Không suy ra mọi khác biệt chỉ đến từ mức tương quan nếu các yếu tố khác chưa được kiểm soát.

## 3. Kết quả nhóm đã ghi nhận trên synthetic

Theo `experiments/figures_report/slide_outline.md`, với cấu hình synthetic tương quan đều cao và nhóm seed xác nhận 100–109, distill tăng feature F1 so với fixed khoảng **15,8 và 35,2 điểm phần trăm** tại hai ô Syn5/Syn6 được báo cáo, với 10/10 seed có lợi. Các cấu trúc tương quan khối và Toeplitz cho mức thay đổi khác nhau, có ô âm. Cần truy nguyên `metrics.jsonl`, config, cách tính trung bình và nhãn dataset trước khi trích dẫn chính thức.

Trên các thí nghiệm dùng **đặc trưng thực với nhãn synthetic**, tài liệu cũ ghi nhận một số ô cải thiện nhưng lợi ích tập trung vào một số dataset/cấu hình; cũng có ô xấu đi. Không gọi đây là xác nhận feature recovery trên nhãn thực.

Đây là các kết quả có điều kiện theo dataset, mức tương quan, seed, λ, kích thước mask và cách chọn dữ liệu. Không khẳng định distill cải thiện mọi loại dữ liệu hoặc chứng minh nguyên nhân duy nhất của failure mode.

## 4. Ba bộ dữ liệu bên ngoài: kết quả cần phân biệt

Bảng dưới đây ghi theo slide người dùng cung cấp; các con số là mô tả thực nghiệm, chưa khẳng định ý nghĩa thống kê.

| Dataset và bài toán | Chỉ số / tập đánh giá | Fixed | Distill | Diễn giải |
|---|---|---:|---:|---|
| California bán tổng hợp | Feature F1 trên test | 84,78% | 79,82% | Distill thấp hơn khoảng 4,96 điểm phần trăm theo số đã làm tròn. |
| TCGA, nhãn thật | Jaccard top-5 trên test | 0,129 | 0,112 | Chưa thấy cải thiện ổn định top-5 trong thiết lập này. |
| Credit Default, nhãn thật | Jaccard top-5 trên validation | 0,337 | 0,329 | Slide ghi nhận giảm nhẹ; cần xác minh nguồn run và protocol distill. |
| Credit Default, nhãn thật | PR-AUC trên validation | khoảng 0,537 | khoảng 0,530 | Slide ghi nhận giảm nhẹ; cần xác minh nguồn run. |

### California

Đặc trưng lấy từ California, nhưng nhãn và ground-truth mask được tạo theo quy tắc: đây là **benchmark bán tổng hợp**, không phải đo dự đoán giá nhà thật. `experiments/tao_bao_cao_cai_tien_day_du.py` ghi test 10 seed 100–109 trên cùng một lần chia, λ = 0,06: F1 fixed/distill/same-corr lần lượt 84,78/79,82/81,85; FDR 23,94/32,15/28,89; số feature trung bình 4,19/4,60/4,44. Bảng là kết quả do tài liệu nội bộ tổng hợp; nguồn được chỉ tới `experiments/california_test_confirm_results.tar.gz`.

`experiments/ke_hoach_california_distill.md` nói California mới là kế hoạch và chưa có kết quả; nhận định đó đã cũ hơn hoặc khác thời điểm so với báo cáo tổng hợp có kết quả. Cần đối chiếu archive gốc để xác định phiên bản code và protocol, đặc biệt tiền xử lý và phân chia.

### TCGA

Theo `experiments/bao_cao_nhan_that_bootstrap.md`, thí nghiệm `tcga_v2` dùng 20 bootstrap test, fixed λ = 0,3 và distill λ = 0,6; λ được lựa chọn để số gene gần nhau, đồng thời xem xét prediction. Số gene trung bình 42,59 so với 41,54; Jaccard theo ngưỡng 0,385 so với 0,398; Jaccard top-5 0,129 so với 0,112; macro-F1 dự đoán xấp xỉ 0,720 so với 0,702. Vì λ khác nhau, bootstrap dùng chung tập đánh giá, và test có thể chồng bệnh nhân với lần thăm dò đã xem, không khẳng định ý nghĩa thống kê hoặc khả năng tổng quát chỉ từ các số này.

### Credit Default — điểm mâu thuẫn cần xác minh

Slide người dùng cung cấp ghi **có** distill và các số 0,329 / 0,530. Tuy nhiên `experiments/bao_cao_nhan_that_bootstrap.md` và script tạo báo cáo cũ lại nói **chưa có đối chứng distill Credit**; code `utils/credit_distill_bootstrap.py` hiện diện và tự mô tả là pilot dùng marginal resampling. Các tài liệu có thể thuộc các thời điểm hoặc protocol khác nhau. Cần kiểm tra file kết quả gốc, config, seed, tập validation/test và cách sinh dữ liệu trước khi ghép hoặc đưa ra kết luận chắc chắn. Đặc trưng Credit gồm cả biến phân loại/thứ bậc nên không thể mặc định dùng Gaussian liên tục như biến liên tục.

Đính chính phát biểu trước trong hội thoại: chưa thể khẳng định cả ba bộ đã được xác nhận kém distill theo cùng một protocol; đặc biệt Credit cần truy nguồn đối chứng.

## 5. Hạn chế và câu hỏi nghiên cứu

- Có thể xảy ra **nhãn teacher sai trên mẫu giả ngoài miền dữ liệu**; cần kiểm tra theo khoảng cách tới tập train và cấu trúc tương quan, không xem giả thuyết này là kết luận nhân quả đã chứng minh.
- Accuracy gần như không đổi không đồng nghĩa feature selection tốt; báo đồng thời F1, FDR, TPR, sparsity và metric dự đoán.
- So sánh ở mật độ mask khác nhau hoặc λ khác nhau cần được chú thích; dùng thêm đường cong F1/FDR theo ngân sách chọn khi phù hợp.
- Các lượt bootstrap/seed dùng chung tập dữ liệu không mặc nhiên độc lập. Một lần chia test không thay thế nhiều lần chia độc lập; tránh khẳng định ý nghĩa thống kê nếu chưa có kiểm định phù hợp.
- Với nhãn thật TCGA/Credit, Jaccard cao không chứng minh feature là đúng hay nhân quả.
- Các kết quả đã xem nhiều lần cần đánh dấu exploratory; chọn siêu tham số trên validation và đánh giá độc lập nếu tiếp tục nghiên cứu.

## 6. File trong dự án và nơi có dữ liệu

- `utils/corr_robust_pilot.py`, `utils/synthetic_distill_all.py`: các protocol synthetic, teacher và oracle.
- `utils/california_distill.py`, `utils/credit_distill_bootstrap.py`, `utils/bootstrap_real_labels.py`: các script liên quan California và nhãn thực; xác nhận phiên bản code từng run trước khi tái lập.
- `experiments/tao_bao_cao_cai_tien_day_du.py`: nguồn tổng hợp báo cáo với các số California/TCGA.
- `experiments/bao_cao_nhan_that_bootstrap.md`: chi tiết bootstrap Credit/TCGA và giới hạn.
- `experiments/figures_report/slide_outline.md`: kết quả cũ, dàn ý và nguồn thí nghiệm; một số nhận định về việc chưa thử dữ liệu ngoài có thể đã lỗi thời.
- `experiments/california_test_confirm_results.tar.gz`, `experiments/hs_real_labels_bootstrap_results.zip`, `experiments/hs_improvement_FULL.zip` và các archive kết quả khác hiện có trên máy local theo lần kiểm tra gần nhất, **chưa được đẩy lên GitHub**. Tìm `config.json`, `metrics.jsonl`, `summary.json` và log tương ứng để kiểm chứng. Kết quả VM khác có thể chưa được sao chép về local.
- Repo công khai: https://github.com/Tda2611/Hide-Seek, commit code/báo cáo tại thời điểm đẩy là `40d5646`. Không mặc định snapshot code khớp tuyệt đối với mọi lượt chạy cũ.

## 7. Yêu cầu gợi ý cho Claude

Hãy đọc mã và file kết quả gốc khả dụng trước khi đề xuất hướng cải tiến teacher–distillation. Trước tiên xác minh mâu thuẫn Credit, cách sinh mẫu và sự tách biệt train/validation/test. Phân biệt các kết quả đã xác nhận với giả thuyết. Nếu đề xuất thí nghiệm mới, nêu rõ baseline và control, metric chính, phạm vi dữ liệu, seed/split độc lập, cách chọn hyperparameter không dùng test, tiêu chí thành công và chi phí. Ưu tiên một thay đổi có cơ sở, đo được; không giả định tăng prediction accuracy đồng nghĩa feature selection tốt hơn.
