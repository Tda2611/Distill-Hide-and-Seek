# Kế hoạch thí nghiệm California: distill và chọn λ

## Câu hỏi và dữ liệu

Benchmark trong `tests_california/tools_housing.py` sử dụng đặc trưng California thật và nhãn xác suất sinh theo vị trí; đây là bài toán bán tổng hợp, không phải dự đoán giá nhà thật. Ground truth feature được tạo theo từng vùng. Dùng `df.csv`, cùng tiền xử lý, tạo nhãn, cột đầu vào và chia train/validation/test như pipeline gốc. Trong giao thức gốc các ngưỡng lọc được tính trước chia: cần báo rõ và có thêm biến thể khớp ngưỡng trên train khi nghiên cứu khả năng tổng quát.

## Phương pháp

1. Fixed: Hide&Seek với nhãn mềm đúng của benchmark trên train.
2. Distill: teacher huấn luyện trên cùng train và nhãn mềm; thêm điểm Gaussian đã chuẩn hóa với hiệp phương sai co theo β = 0, 0,33, 0,66 và nhãn mềm teacher. Giữ cùng kiến trúc, tối ưu, scheduler, số epoch và phép thay thế biên. Cần phân biệt dữ liệu giả có thể phi thực tế, nhất là tọa độ địa lý.
3. Đối chứng thêm dữ liệu giả cùng tương quan (β = 1) để khảo sát vai trò giảm tương quan; có thể bổ sung oracle label nếu xác định được công thức nhãn trên điểm giả một cách hợp lệ. Oracle chỉ là chẩn đoán.

Nhãn benchmark là xác suất hai lớp, không lấy argmax làm nhãn cứng. Tính feature F1/TPR/FDR với ground truth; đồng thời báo log-loss so với nhãn mềm, độ thưa và số đặc trưng chọn, theo từng seed và vùng. Kiểm tra cùng seed/dữ liệu giữa phương pháp, và báo các trường hợp âm.

## Chọn λ không cần ground truth

Chia tách tập phát triển và tập test. Với lưới λ cố định trước, chọn theo loss dự đoán trên validation có ràng buộc ngân sách feature định trước; chỉ dùng mask và nhãn validation, không dùng ground truth feature. Quy định trước ngân sách, cách xử lý không có cấu hình thỏa mãn, và cách xử lý sai số gần bằng nhau. Đánh giá feature F1 trên test sau khi chọn. So sánh với λ cố định, distill và λ oracle chọn theo F1 validation; oracle chỉ là đối chứng không triển khai được. Dùng nhiều lần chia tách biệt và báo kết quả cặp theo seed, hạn chế điều chỉnh sau khi xem test.

## Trạng thái

Mới là kế hoạch, chưa có pipeline chạy distill trên California và chưa có kết quả. Script hiện có `utils/bootstrap_real_labels.py` dùng nhãn lớp cứng và không phù hợp trực tiếp với benchmark này. Tránh dùng kết quả Credit/TCGA hoặc dữ liệu test California để chọn siêu tham số của thí nghiệm xác nhận.
