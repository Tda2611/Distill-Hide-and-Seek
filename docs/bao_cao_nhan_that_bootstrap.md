# Đánh giá Hide&Seek trên dữ liệu có nhãn thật

## Mục tiêu và thiết kế

Đánh giá chất lượng dự đoán và độ ổn định của tập đặc trưng được chọn trên Credit Default và TCGA BRCA với nhãn gốc. Với mỗi mô hình huấn luyện lại, mặt nạ được đánh giá trên cùng tập giữ lại. Độ ổn định được đo bằng Jaccard trung bình giữa các cặp tập đặc trưng cho cùng mẫu, theo ngưỡng mặt nạ 0,5 và theo top-5. Báo cáo đồng thời số đặc trưng được chọn để tránh diễn giải Jaccard cao chỉ do mặt nạ dày.

Credit chia theo dòng; TCGA chia theo mã bệnh nhân, do một bệnh nhân có thể có nhiều dòng. Tập test được giữ khỏi huấn luyện trong mỗi lần chia. Các đặc trưng tín dụng gồm biến phân loại và thứ bậc; thí nghiệm Credit hiện chỉ đánh giá fixed, chưa áp dụng distill Gaussian.

## Credit Default

Fixed, λ = 0,1, 20 lần bootstrap, 500 epoch. Các chỉ số sau là trung bình trên các mô hình và cùng tập đánh giá. Nguồn: `credit_val_fixed` và `credit_test_fixed` trong `results_raw/`.

| Chỉ số | Validation | Test |
|---|---:|---:|
| Accuracy | ≈ 0,819 | ≈ 0,821 |
| AUC | ≈ 0,767 | ≈ 0,765 |
| PR-AUC | ≈ 0,537 | ≈ 0,543 |
| Jaccard theo ngưỡng | 0,373 | 0,373 |
| Jaccard top-5 | 0,337 | 0,336 |
| Số feature chọn / 23 | 7,69 | 7,69 |

Trên test, số feature chọn trung bình theo từng mô hình dao động từ 4,45 đến 11,23, trong khi accuracy thay đổi ít. `PAY_0` được chọn trong 96,8% và `LIMIT_BAL` trong 84,1% các cặp mẫu–mô hình. Tần suất là trung bình qua mẫu và mô hình, không phải độ đúng hay quan hệ nhân quả.

Đối chứng nguồn biến động (nguồn: `credit_test_bootstrap_only`, `credit_test_seed_only`, `credit_test_fixed`):

| Thiết lập | Jaccard ngưỡng | Jaccard top-5 | Số feature chọn |
|---|---:|---:|---:|
| Đổi mẫu bootstrap, giữ seed | 0,618 | 0,473 | 9,21 |
| Giữ toàn bộ train, đổi seed | 0,439 | 0,436 | 4,85 |
| Đổi cả hai | 0,373 | 0,336 | 7,69 |

Hai đối chứng cho thấy cả thay đổi mẫu lẫn ngẫu nhiên huấn luyện đều có thể đi cùng sự thay đổi mặt nạ. Chúng không phải phép phân rã phương sai: tập huấn luyện khác nhau, số feature chọn khác nhau và các cặp mô hình không độc lập. Seed cũng chi phối lấy mẫu thay thế, không chỉ khởi tạo.

## TCGA BRCA

Thí nghiệm `tcga_v2` chọn λ trên validation, sau đó đánh giá 20 bootstrap trên test: fixed λ = 0,3 và distill λ = 0,6. Mức λ được chọn để có số gene gần nhau, đồng thời xem xét chất lượng dự đoán; bước chọn dùng 5 bootstrap validation. Nguồn: `tcga_v2_val_lam03`, `tcga_v2_val_lam06`, `tcga_v2_test_fixed`, `tcga_v2_test_distill`.

| Chỉ số test | Fixed | Distill |
|---|---:|---:|
| Số gene chọn / 100 | 42,59 | 41,54 |
| Jaccard theo ngưỡng | 0,385 | 0,398 |
| Jaccard top-5 | 0,129 | 0,112 |
| Macro-F1 dự đoán | ≈ 0,720 | ≈ 0,702 |

Trong thiết lập này, distill chưa cho thấy cải thiện rõ về độ ổn định ở mức sparsity gần nhau, và macro-F1 dự đoán trung bình thấp hơn fixed. Không suy rộng kết luận này sang mọi mức λ hoặc bộ dữ liệu.

Để thấy ảnh hưởng của kích thước mặt nạ, lần thăm dò trước với cùng λ = 0,1 (`bootstrap_tcga`) cho thấy fixed và distill chọn trung bình 76,3 và 97,3 gene, với Jaccard ngưỡng 0,661 và 0,951. Việc distill chọn gần toàn bộ gene góp phần làm giao hai tập lớn; so sánh này dùng lần chia khác với thí nghiệm v2.

## Giới hạn

- Các kết quả chính dựa trên một lần chia dữ liệu cho từng giao thức; bootstrap không thay thế đánh giá qua nhiều lần chia độc lập.
- Test TCGA v2 có thể chồng bệnh nhân với test đã xem của lần chia thăm dò trước; không coi là tập hoàn toàn chưa từng xem.
- Trên nhãn thật không có ground truth feature. Độ ổn định, tần suất chọn và chất lượng dự đoán không chứng minh đặc trưng được chọn đúng hoặc có quan hệ nhân quả.
- TCGA so sánh hai λ khác nhau nhằm chọn số gene gần nhau; chưa chứng minh khác biệt có ý nghĩa thống kê. Các mô hình bootstrap và các cặp Jaccard cùng dùng một tập đánh giá nên không độc lập.
- Credit chưa có distill phù hợp dữ liệu hỗn hợp. Mã dùng các giá trị mã hóa số của biến phân loại và thứ bậc; cách biểu diễn có thể ảnh hưởng mô hình.
- Bản kết quả TCGA và Credit được tổng hợp từ thông tin người chạy cung cấp; cần đối chiếu file nguồn trong ZIP sau khi tải xong. Bản code đóng gói là snapshot hiện tại, không chứng minh phiên bản chính xác của mọi run cũ.

## Kết luận có thể dùng trong báo cáo

Trên hai bài toán với nhãn thật, chất lượng dự đoán cần được xem cùng độ ổn định và số lượng đặc trưng được chọn. Trên Credit Default, dự đoán tương đối ổn định trong khi mặt nạ thay đổi giữa các lần huấn luyện. Trên TCGA, với số gene chọn gần tương đương, distill chưa cho thấy cải thiện rõ về ổn định và macro-F1 dự đoán trung bình thấp hơn fixed trong lần chia khảo sát. Các kết quả này là bằng chứng thực nghiệm có điều kiện, chưa chứng minh tính đúng đắn của lời giải thích hay hiệu quả tổng quát của distill.
