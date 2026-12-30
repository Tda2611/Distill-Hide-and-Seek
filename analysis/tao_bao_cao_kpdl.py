from docx import Document
from docx.shared import Pt, Cm
from pathlib import Path

doc = Document()
sec = doc.sections[0]
sec.top_margin = sec.bottom_margin = Cm(2.2)
sec.left_margin = sec.right_margin = Cm(2.4)
normal = doc.styles['Normal']; normal.font.name = 'Times New Roman'; normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(6)
doc.add_heading('TỔNG HỢP KẾT QUẢ TÁI LẬP VÀ CẢI TIẾN HIDE&SEEK', 0)
doc.add_paragraph('Báo cáo môn Khai phá dữ liệu — kết quả thực nghiệm đến ngày 20/11/2026')

def h(t): doc.add_heading(t, level=1)
def sub(t): doc.add_heading(t, level=2)
def p(t): doc.add_paragraph(t)
def table(headers, rows):
    t=doc.add_table(rows=1, cols=len(headers)); t.style='Table Grid'
    for c,v in zip(t.rows[0].cells,headers): c.text=str(v)
    for row in rows:
        cells=t.add_row().cells
        for c,v in zip(cells,row): c.text=str(v)

h('1. Tái lập nghiên cứu gốc')
p('Nghiên cứu dựa trên Hide&Seek, phương pháp lựa chọn đặc trưng theo từng mẫu bằng mạng học sâu. Mạng Hide tạo mặt nạ liên tục cho từng đầu vào; các đặc trưng được che được thay thế bằng giá trị lấy mẫu, sau đó mạng Seek dự đoán. Hàm mất mát kết hợp chất lượng dự đoán và một thành phần phạt khuyến khích chọn ít đặc trưng. Mục tiêu là tìm tập đặc trưng hữu ích cho từng mẫu, không chỉ đạt dự đoán chính xác.')
p('Nhóm tập trung tái lập hiện tượng suy giảm dưới tương quan đặc trưng cao trên Syn1–Syn6. Với Syn5 và Syn6, bài báo gốc được tài liệu dự án trích dẫn có F1 chọn đặc trưng lần lượt 40,5 và 35,5 tại hệ số tương quan đều ρ = 0,9; lần chạy xác nhận của nhóm với seed 100–109 cho fixed lần lượt 43,48 và 28,82. Các chỉ số này là F1 chọn đặc trưng, khác với F1 phân loại. Chênh lệch được báo cáo là đối chiếu kết quả, không khẳng định tái lập chính xác từng điều kiện của bài báo.')
p('Trên Syn1–Syn6, nhóm chạy 5 seed thăm dò 0–4 cho từng mức ρ = 0; 0,5; 0,9, với dữ liệu huấn luyện và đánh giá cùng mức tương quan, và so sánh fixed với distill. Mỗi cấu hình dùng 10.000 mẫu train, 10.000 mẫu đánh giá, 500 epoch và λ = 0,3. Seed 100–109 được sử dụng trong các lượt xác nhận riêng ở ρ = 0,9; các lần chạy này không phải thí nghiệm so sánh INVASE hay các baseline khác.')

h('2. Những hạn chế phát hiện trong quá trình tái lập')
p('Suy giảm khi tương quan cao. Ở tương quan đều ρ = 0,9, fixed chỉ đạt F1 43,48 trên Syn5 và 28,82 trên Syn6 ở bộ seed xác nhận, thấp hơn rất nhiều so với các trường hợp tương quan thấp. Pilot mới cũng cho thấy mức độ suy giảm khác nhau giữa Syn1–Syn6, vì vậy cần xét riêng từng bài toán và cấu trúc tương quan.')
p('Dự đoán không phản ánh đầy đủ chất lượng lựa chọn. Trên đặc trưng superconduct tương quan cao với nhãn Syn5 tổng hợp, fixed đạt F1 chọn đặc trưng 19,37; đối chứng indep đạt 96,15, nhưng AUC tương ứng gần nhau, 0,813 và 0,816. Đây là dữ liệu có đặc trưng thật nhưng nhãn và ground truth do cơ chế Syn tạo ra, không phải kết quả trên nhãn superconduct gốc.')
p('Chẩn đoán bằng oracle. Khi bổ sung dữ liệu được sinh ở nhiều mức tương quan với nhãn đúng từ bộ sinh, mixed đạt F1 khoảng 95,7 và 95,2 trên Syn5 và Syn6 tương quan đều trong thí nghiệm chẩn đoán. Kết quả ủng hộ vai trò của phân bố và tín hiệu huấn luyện, đồng thời cho thấy kiến trúc có thể học lời giải tốt trong điều kiện đó. Tuy nhiên, oracle cần biết cơ chế sinh nhãn, không thể xem là một phương pháp triển khai trực tiếp trên dữ liệu thật, và thí nghiệm không chứng minh duy nhất nguyên nhân của mọi trường hợp suy giảm.')

h('3. Các thí nghiệm cải tiến và kết quả')
sub('3.1. Distillation với dữ liệu giảm tương quan')
p('Nhóm huấn luyện một teacher MLP trên dữ liệu huấn luyện gốc. Sau đó sinh thêm dữ liệu Gaussian với hiệp phương sai co về ma trận đơn vị theo các mức β = 0; 0,33; 0,66 và dùng teacher gán nhãn mềm. Hide&Seek được huấn luyện trên dữ liệu gốc cùng dữ liệu giả. Fixed và distill giữ cùng kiến trúc Hide–Seek, trong khi distill có thêm teacher và dữ liệu huấn luyện. Trên tổng hợp, các lượt xác nhận dùng 10.000 mẫu thật và 10.000 mẫu giả, teacher 300 epoch, Hide–Seek 500 epoch.')
p('Trên dữ liệu giả ít tương quan, teacher có thể phải ngoại suy khỏi miền dữ liệu quan sát. Vì vậy lợi ích của việc thay đổi tín hiệu huấn luyện có thể bị hạn chế bởi sai lệch nhãn teacher; thí nghiệm oracle gán nhãn đúng chỉ dùng để phân tích giới hạn tiềm năng.')
sub('3.2. Kết quả trên dữ liệu tổng hợp')
table(['Bộ, ρ = 0,9','Fixed','Distill','Δ F1','Số seed thắng'],[['Syn3','73,45','87,74','+14,29','9/10'],['Syn4','69,93','72,69','+2,75','8/10'],['Syn5','43,48','59,23','+15,75','10/10'],['Syn6','28,82','64,01','+35,19','10/10']])
p('Bảng 1. F1 chọn đặc trưng (%), tương quan đều; seed 100–109. Syn3/Syn4 lấy từ syn_confirm_rho09, Syn5/Syn6 từ val_rho09. Mỗi nhóm được chạy riêng: không xem kết quả này là một lần chạy duy nhất hoặc là so sánh với các baseline ngoài fixed. Số liệu Syn4 có thể lệch 0,01 do làm tròn.')
p('Trên Syn3, TPR tăng từ 59,9 lên 80,0 và FDR trung bình vẫn xấp xỉ 0. Trên Syn5/Syn6, mức tăng F1 lớn hơn, trong khi accuracy dự đoán thay đổi ít. Syn4 tăng nhỏ hơn và FDR tăng từ 0,4 lên 0,8. Kết quả cho thấy lợi ích về chọn đặc trưng trong các điều kiện khảo sát, không phải bằng chứng rằng accuracy luôn tăng.')
p('Pilot 5 seed 0–4 ở ρ = 0,9 cho thấy Syn1 giảm 3,63 điểm và Syn2 giảm 1,76 điểm; Syn3–Syn6 tăng lần lượt 18,84; 4,71; 16,03 và 31,26 điểm. Ở ρ = 0 và 0,5 phần lớn chênh lệch nhỏ, riêng Syn5 tại ρ = 0,5 tăng 4,14 điểm. Pilot chỉ có 5 seed và không thay thế kết quả xác nhận. Trên cấu trúc khối và Toeplitz, hiệu quả thay đổi theo bộ, có trường hợp nhỏ hoặc âm.')
sub('3.3. California bán tổng hợp')
p('Benchmark sử dụng đặc trưng California thật nhưng nhãn xác suất và ground truth đặc trưng được tạo theo quy tắc. Nhóm so sánh fixed, distill và same-corr — đối chứng thêm dữ liệu teacher với tương quan không giảm — dùng cùng một lần chia dữ liệu, λ = 0,06, 500 epoch. Pilot validation dùng 5 seed; test dùng seed 100–109. Mức λ và phương pháp đã được xác định trước lần chạy test, nhưng thí nghiệm vẫn chỉ có một lần chia và chưa được xác nhận trên dữ liệu độc lập.')
table(['Test California','Fixed','Distill','Same-corr'],[['F1 chọn feature (%)','84,78','79,82','81,85'],['TPR (%)','99,39','99,68','99,71'],['FDR (%)','23,94','32,15','28,89'],['Số feature chọn','4,19','4,60','4,44'],['Soft log-loss','0,3956','0,3985','0,3986']])
p('Bảng 2. Trung bình 10 seed trên test. Distill giảm 4,97 điểm F1 và tăng 8,21 điểm FDR so với fixed. Validation pilot cũng cho kết quả âm: 87,41 so với 82,74. Teacher augmentation ở cấu hình này chưa cải thiện benchmark California; không suy rộng kết luận tới mọi cấu hình hoặc bài toán giá nhà thật.')
sub('3.4. Đánh giá độ ổn định trên nhãn thật')
p('Credit Default. Với nhãn vỡ nợ gốc, fixed λ = 0,1 được huấn luyện lại qua 20 bootstrap; mặt nạ được đo trên cùng tập test. Accuracy trung bình khoảng 82,1%, AUC khoảng 0,765, PR-AUC khoảng 0,543; trung bình chọn 7,69/23 feature. Jaccard theo ngưỡng 0,5 là 0,373 và Jaccard top-5 là 0,336. PAY_0 và LIMIT_BAL có tần suất chọn trung bình trên các mẫu và mô hình là 96,8% và 84,1%. Accuracy khá ổn định không đồng nghĩa mặt nạ giống nhau giữa các lần huấn luyện.')
p('Đối chứng chỉ thay bootstrap và giữ seed cho Jaccard top-5 0,473; chỉ thay seed trên toàn bộ train cho 0,436. Hai chế độ dùng dữ liệu train và số feature chọn khác nhau, nên không phải phép phân rã chính xác ảnh hưởng của từng nguồn. Credit chưa chạy distill: dữ liệu có biến phân loại, thứ bậc, và phương pháp sinh Gaussian liên tục chưa được thiết kế thích hợp.')
p('TCGA BRCA. Dữ liệu gồm 572 dòng từ 510 mã bệnh nhân; việc chia và bootstrap theo bệnh nhân tránh đưa cùng bệnh nhân vào cả train và test. Cấu hình được chọn trên validation để số gene chọn gần nhau: fixed λ = 0,3 và distill λ = 0,6. Trên test, 20 lần huấn luyện cho số gene chọn trung bình 42,59 và 41,54; Jaccard theo ngưỡng lần lượt 0,385 và 0,398, Jaccard top-5 là 0,129 và 0,112; macro-F1 dự đoán khoảng 0,720 và 0,702. Distill chưa cho thấy lợi thế rõ về độ ổn định trong thiết lập này.')
p('Tập test TCGA chia lại có thể chứa bệnh nhân đã xuất hiện trong một tập test thăm dò đã xem trước đó, nên kết quả mang tính thăm dò. Trên cả Credit và TCGA không có ground truth chọn feature: Jaccard và tần suất chọn không chứng minh tính đúng đắn hay quan hệ nhân quả của lời giải thích.')
sub('3.5. Các hướng đã thử và giới hạn')
p('Các đối chứng trước đó gồm điều chỉnh λ, whitening, group masking và một số biến thể kiến trúc. Giảm λ có thể hữu ích ở một số bộ suy giảm nhưng cũng làm các trường hợp khác tệ đi; whitening và group masking chưa đạt cải thiện nhất quán trong các thí nghiệm đã lưu. Trên đặc trưng thật gắn nhãn Syn, lợi ích distill tập trung ở một số bộ và có trường hợp âm. Sai số teacher trên các tổ hợp đặc trưng ít gặp là một giới hạn cần tiếp tục kiểm tra.')
p('Chọn λ theo chất lượng dự đoán, độ thưa và độ ổn định trên validation mà không dùng ground truth là câu hỏi nghiên cứu tiếp theo. Hiện chưa có kết quả xác nhận cho quy tắc chọn λ như vậy; không được trình bày như một cải tiến đã chứng minh.')

h('4. Kết luận')
p('Nhóm đã tái lập sự suy giảm chất lượng chọn đặc trưng của Hide&Seek khi tương quan cao, khảo sát vai trò của dữ liệu huấn luyện bằng oracle, và đề xuất biến thể distill dùng teacher cùng dữ liệu giả giảm tương quan. Ở tương quan đều ρ = 0,9, kết quả seed xác nhận cho thấy F1 chọn feature tăng +14,29 trên Syn3, +2,75 trên Syn4, +15,75 trên Syn5 và +35,19 trên Syn6.')
p('Tuy nhiên, cải thiện có điều kiện: Syn1/Syn2 giảm trong pilot, California test giảm 4,97 điểm F1, và TCGA chưa có lợi ích ổn định rõ khi số gene chọn gần nhau. Kết quả từ một lần chia dữ liệu và các lần bootstrap có cùng tập đánh giá chưa đủ để khẳng định hiệu quả tổng quát. Hướng tiếp theo là đánh giá qua nhiều lần chia, chọn λ không cần ground truth, cải thiện độ tin cậy teacher và xây dựng cách sinh phù hợp dữ liệu hỗn hợp.')

h('5. Nguồn số liệu và khả năng đối chiếu')
p('Kết quả thí nghiệm cũ: experiments/hs_improvement_FULL.zip, thư mục results_raw/val_rho09, cov_block, cov_toeplitz, real_x_v2 và các đối chứng. Kết quả synthetic và nhãn thật mới: experiments/report_new_metrics_v2.tar.gz; Syn3/Syn4 xác nhận ở experiments/syn_confirm_rho09; pilot Syn1–Syn6 ở syn_retry_rho*. California test: experiments/california_test_confirm_results.tar.gz, thư mục california_distill_test_confirm. Kết quả mặt nạ Credit/TCGA: experiments/hs_real_labels_bootstrap_results.zip. Các đường dẫn là nguồn dữ liệu nội bộ dự án; giữ config.json và metrics để kiểm tra lại từng bảng.')
p('Lưu ý: dàn ý thuyết trình cũ có các phát biểu “chưa có nhãn thật” và “chưa thử California”, hiện không còn đúng. Kết quả mới cần được bổ sung khi dựng slide. Các tập seed trong các thí nghiệm là các lần chạy huấn luyện, không bảo đảm tính độc lập giữa mọi phép so sánh thống kê.')
out=Path(__file__).resolve().parents[1]/'docs'/'Bao_cao_KPDL_Hide_and_Seek.docx'
doc.save(out)
print(out)
