# Prompt sửa báo cáo (bản Overleaf)

Bạn sửa báo cáo LaTeX tiếng Việt của nhóm trên Overleaf theo đúng các mục dưới đây.

## Quy tắc

- Chỉ sửa những chỗ được nêu. Không đổi số liệu, công thức, lệnh `\label`, `\ref`, `\cite`.
- Tìm đoạn cần sửa theo nội dung, không theo số trang. Không thấy, hoặc đã sửa rồi, thì bỏ qua và báo lại.
- Trong tệp `.tex`, viết `\%`, `$\lambda$`, `$\ell_1$` đúng cú pháp LaTeX.
- Nếu bạn không sửa trực tiếp được Overleaf, hãy đưa mã LaTeX cho từng chỗ và nói rõ tệp nào, thay đoạn nào.

## 1. Hình IV.2

Ảnh mới: `results/report_fix/hinh_iv2.pdf` trong repo này. Tải vào thư mục `anh/` của dự án, đổi tên tệp trong `\includegraphics` của Hình IV.2. Giữ chú thích và `\label`.

## 2. Chú thích thiếu mức phạt

Thêm `, $\lambda = 0{,}3$` vào sau chỗ ghi ρ trong chú thích của Hình IV.6, Bảng IV.5 và Bảng IV.6 (cả mục tương ứng trong danh sách hình, bảng nếu chú thích ngắn được khai riêng).

## 3. Thuật toán 3

Thêm `\medskip` ngay trước tiêu đề "Thuật toán 3. Huấn luyện Distill Hide&Seek" để không dính đoạn trên.

## 4. Mục 3.5.4, đoạn về nhãn CDY

Thay câu "thấp hơn 0,00453 so với 0,770" bằng "thấp hơn khoảng 0,005 so với mức 0,770". Thay dòng `[CẦN BỔ SUNG: Tỷ lệ lớp đa số ...]` bằng:

> Trên cùng tập đánh giá, nếu dự đoán mọi khách hàng đều không vỡ nợ thì độ chính xác đã đạt khoảng 77,9%, nên mô hình chỉ cao hơn mốc này khoảng 5 điểm phần trăm.

## 5. Mục 4.4.6, câu về Credit Default

Câu hiện tại lặp chữ "bản gốc". Thay hai câu về Credit Default (đến "0,336 với bản gốc") bằng:

> Trên Credit Default, nhóm chỉ đánh giá bản gốc trên nhãn thật, với λ = 0,1 và 20 lần lấy mẫu lại. Jaccard của năm biến đứng đầu là 0,336.

Câu "Nhóm chưa có kết quả chưng cất để đối chiếu" bỏ đi nếu nó chỉ lặp ý trên.

## 6. Mục 5.4, rút gọn để bỏ trang gần trống

Thay bốn đoạn sau.

**5.4.1, "Lý do quan tâm":**

> Trên Syn5, mô hình nhận ra biến chuyển mạch ở gần 97% số mẫu nhưng F1 chỉ đạt 71,5%. Khi mô hình được cập nhật liên tục, một dự đoán vẫn đúng có còn dựa vào những đặc trưng đã chọn trước đó không? Thư muốn đo sự thay đổi này trên từng mẫu vì độ chính xác trung bình có thể che khuất nó.

**5.4.1, đoạn bắt đầu bằng "Nogueira và cộng sự":**

> Nogueira và cộng sự [trích dẫn đang có] lưu ý mức trùng nhau giữa hai tập biến có thể phát sinh do ngẫu nhiên. Jaccard không hiệu chỉnh phần này, vì vậy Thư giữ cố định số biến k và đối chiếu với nhánh tiếp tục học nhiệm vụ cũ.

**5.4.2, "Lý do quan tâm":**

> Khi nhiều đặc trưng mang thông tin gần giống nhau, mô hình có thể chuyển từ biến này sang biến khác sau mỗi lần cập nhật, khiến việc đối chiếu lời giải thích trở nên khó khăn. Thủy muốn hạn chế những thay đổi không cần thiết mà vẫn cho phép mô hình sửa lựa chọn sai và học quy luật mới.

**5.4.2, đoạn bắt đầu bằng "RRR và L_stab":**

> Khác với RRR dùng chuẩn ℓ1 trên bản đồ độ nổi bật của ảnh, Thủy phạt sai lệch bình phương giữa các mặt nạ liên tục trên dữ liệu bảng, nên sai lệch lớn bị phạt nặng hơn.

## Kiểm tra sau khi sửa

Biên dịch lại, không có lỗi hay `??`. Kiểm tra trang gần trống ở cuối Chương V đã hết chưa; nếu còn sót vài dòng thì báo số dòng. Lập bảng: mục, tệp đã sửa, kết quả.
