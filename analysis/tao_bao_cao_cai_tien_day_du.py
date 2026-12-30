from pathlib import Path
from docx import Document
from docx.shared import Pt

root = Path(__file__).resolve().parents[1] / 'docs'
doc = Document(root / 'Bao_cao_KPDL_Hide_and_Seek.docx')
doc.add_page_break()
doc.add_heading('PHẦN BỔ SUNG: PHÂN TÍCH ĐẦY ĐỦ CÁC HƯỚNG CẢI TIẾN', 0)
doc.add_paragraph('Tổng hợp ba tài liệu cải tiến và các lần chạy mới; cập nhật ngày 21/11/2026. Nội dung sau bổ sung chi tiết cho báo cáo ở các trang trước, không thay thế số liệu thô.')
def h(s): doc.add_heading(s, level=1)
def sub(s): doc.add_heading(s, level=2)
def p(s): doc.add_paragraph(s)
def table(head, rows):
    t=doc.add_table(rows=1, cols=len(head)); t.style='Table Grid'
    for c,x in zip(t.rows[0].cells,head): c.text=str(x)
    for row in rows:
        for c,x in zip(t.add_row().cells,row): c.text=str(x)

h('1. Bài toán cải tiến và phạm vi bằng chứng')
p('Hide&Seek cần lựa chọn đặc trưng theo từng mẫu, trong khi các đặc trưng tương quan có thể mang thông tin thay thế cho nhau. Nhóm khảo sát liệu mặt nạ của mô hình vẫn khôi phục được các đặc trưng thuộc cơ chế sinh nhãn khi tương quan tăng hay không; chỉ số dự đoán tốt tự nó không xác nhận lời giải thích đúng.')
p('Ba nguồn sử dụng gồm: Cải tiến Hide&Seek dưới tương quan đặc trưng cao (2).pdf (16 trang, slide tổng hợp); Phụ lục số liệu chi tiết.pdf (6 trang, bảng và giao thức); Giai đoạn trước số liệu đầy đủ.pdf (13 trang, các nhánh thăm dò). Tài liệu là nguồn nội dung nghiên cứu; số liệu mới được đối chiếu với các gói kết quả của dự án. Các kết luận được trình bày theo từng thiết lập, không giả định mọi lượt chạy dùng chung cấu hình.')
p('Các bộ seed 0–9 hoặc 0–4 thường dùng thăm dò; 100–109 dùng xác nhận ở một số thí nghiệm tổng hợp. Số liệu Syn6 ρ = 0,9 từng xuất hiện ở nhiều mức khác nhau; chúng thuộc những lần chạy khác nhau, có thể khác seed, số seed, λ hoặc quy trình. Không gộp những con số này thành một phép so sánh ghép cặp khi không có cấu hình tương ứng.')

h('2. Các hướng đã khảo sát trước khi chọn distill')
table(['Hướng','Bằng chứng và kết luận trong phạm vi đã thử'],[
('Điều chỉnh λ / warm-up / λ thích ứng','λ nhỏ có thể tăng chọn dư; λ lớn có thể bỏ sót. Warm-up và điều chỉnh theo cross-entropy không cải thiện nhất quán; chưa loại trừ tồn tại quy tắc chọn λ tốt hơn.'),
('Ensemble mask','Giúp một số chỉ số switch nhưng không cải thiện nhất quán F1 theo từng mẫu; các mask trung bình có thể làm mờ sự khác biệt giữa các nhánh.'),
('Conditional RF / perturbation','Đã thử thay thế có điều kiện nhưng không giải quyết chung bài toán khôi phục feature thuộc cơ chế sinh nhãn; mục tiêu đóng góp duy nhất có thể khác mục tiêu ground truth.'),
('VIBMask và interaction-aware','F1 VIBMask khoảng 93,00 / 83,40 / 85,55 trên Syn4/5/6 so với Hide&Seek khoảng 97,19 / 97,00 / 94,02 trong bảng giai đoạn trước; biến thể nhận biết tương tác cải thiện nhỏ ở một số cấu hình nhưng chưa vượt đối chứng.'),
('Quantum / quantum-inspired','Feature map, residual gate, re-upload và RZZ được so với đối chứng cổ điển tương ứng; chưa có lợi ích nhất quán. Đây là mô phỏng statevector, không phải thí nghiệm trên phần cứng lượng tử.'),
('Contextual Hide&Seek','Biến context được khai báo trước và luôn cung cấp cho predictor. Sau khớp ngân sách, Content-F1 cải thiện nhỏ trên Syn4/5 nhưng Syn6 gần như không tăng và FDR tăng; không phải phương pháp tự phát hiện switch.'),
('Credit categorical / MNIST mask','Các phép thay thế liên tục trên biến categorical có thể tạo giá trị ngoài support; categorical STE cải thiện tính hợp lệ nhưng chưa cải thiện metric dự đoán. Trên MNIST, soft/hard mask có chất lượng gần nhau trong các lượt được kiểm tra.')])
p('Các kết quả này là kết quả âm hoặc có điều kiện, không chứng minh các họ phương pháp tương ứng không thể hoạt động trong mọi cấu hình. Nguồn: Giai đoạn trước số liệu đầy đủ, các mục P2–P7 và các kết quả earlier_phase trong hs_improvement_FULL.zip.')

h('3. Chẩn đoán bằng oracle và tỷ lệ dữ liệu ít tương quan')
p('Fixed huấn luyện với ρ = 0,9; mixed oracle huấn luyện với nhiều miền tương quan và nhãn được tạo trực tiếp từ cơ chế sinh nhãn. Cả hai dùng tổng 10.000 mẫu train, 500 epoch và λ = 0,3; đánh giá trên dữ liệu ρ = 0,9. Oracle là đối chứng cơ chế, không phải phương pháp thực tế khi bộ sinh nhãn chưa biết.')
table(['Dữ liệu / cấu trúc','Fixed F1','Mixed oracle F1','Seed'],[
('Syn5 / đều','41,1','95,7','0–9'),('Syn6 / đều','30,7','95,2','0–9'),('Syn4 / khối','77,5','97,7','100–109'),('Syn5 / khối','77,0','96,1','100–109'),('Syn6 / khối','73,7','96,4','100–109'),('Syn4 / Toeplitz','87,0','98,3','100–109'),('Syn5 / Toeplitz','74,2','97,1','100–109'),('Syn6 / Toeplitz','65,2','96,4','100–109')])
p('Ở tương quan đều, thay 20% mẫu huấn luyện tương quan cao bằng mẫu độc lập giúp F1 đạt 68,2 / 73,2 trên Syn5/Syn6; tỷ lệ 50% cho 96,3 / 91,3. Khi chỉ thay 10%, Syn5 đạt 40,8 và Syn6 đạt 50,5: lợi ích không tăng đều với mọi bộ. Điểm 25% ρ = 0,9 dùng hỗn hợp bốn mức {0; 0,3; 0,6; 0,9}, khác các điểm hỗn hợp hai mức. Các đối chứng cho thấy phân phối và nhãn huấn luyện quan trọng trong các thiết lập này, chưa tách hoàn toàn mọi yếu tố nhân quả.')

h('4. Thiết kế distill và các đối chứng')
p('Teacher MLP có hai lớp ẩn 64 đơn vị, mặc định 300 epoch; Hide và Seek có hai lớp ẩn 32 đơn vị, Adam learning rate 10⁻³, huấn luyện full-batch 500 epoch, λ theo lịch (epoch/E)², ngưỡng mặt nạ 0,5. Teacher được huấn luyện trên train; đầu vào Gaussian sinh thêm có hiệp phương sai (1−β)I + βS, với S ước lượng từ train và β thuộc {0; 0,33; 0,66}. Teacher gán nhãn mềm; selector/predictor học trên dữ liệu gốc cùng dữ liệu giả. Các chi tiết riêng của từng lần chạy được ghi trong config.json.')
p('Đối chứng same-correlation dùng β = 1; trên synthetic cũ, mức cải thiện so với fixed khoảng +1,6 / +4,1 trên Syn5/Syn6, nhỏ hơn distill giảm tương quan trong thí nghiệm tương ứng. Điều này ủng hộ vai trò của mức tương quan trong thiết lập đó, chưa chứng minh đây là nguyên nhân duy nhất. Đối chứng nhãn oracle và huấn luyện mixed không được trình bày như các phương án có thể dùng trực tiếp khi không biết ground truth.')
p('Teacher có thể gán nhãn sai ngoài miền. Chẩn đoán trên 3 seed, trung bình hai cơ chế Syn, ghi nhận tỷ lệ đảo lớp ở β = 0 khoảng 38% cho superconduct tương quan cao và 15% cho Higgs tương quan thấp. Các tỷ lệ này là chẩn đoán của thiết lập bán tổng hợp có thể tính nhãn chuẩn, không phải tỷ lệ sai trên nhãn thật.')

h('5. Kết quả Syn1–Syn6 và độ ổn định')
table(['Bộ','ΔF1 ρ=0','ΔF1 ρ=0,5','ΔF1 ρ=0,9','Thắng ở ρ=0,9'],[
('Syn1','+0,03','−0,87','−3,63','2/5'),('Syn2','+0,02','+0,03','−1,76','2/5'),('Syn3','−0,12','+0,04','+18,84','5/5'),('Syn4','+0,10','−0,92','+4,71','5/5'),('Syn5','−0,78','+4,14','+16,03','5/5'),('Syn6','+1,94','−0,97','+31,26','5/5')])
p('ΔF1 = distill trừ fixed, điểm phần trăm, trung bình 5 seed thăm dò 0–4. Mỗi giá trị huấn luyện và đánh giá tại cùng ρ tương ứng, tương quan đều; λ = 0,3. Một số chênh lệch tính từ số chưa làm tròn nên có thể khác hiệu của các số hiển thị. Đây không phải kết quả xác nhận cho Syn1/Syn2.')
p('Lượt xác nhận 100–109 cho Syn3/Syn4 và lượt xác nhận riêng cho Syn5/Syn6 cho thấy ΔF1 lần lượt +14,29; +2,75; +15,75; +35,19. Syn3 thắng 9/10, Syn4 8/10, Syn5/Syn6 10/10. Các lượt chạy là các cấu hình nguồn riêng; không đồng nhất chúng với khảo sát 21 seed dùng λ khác. Độ lệch chuẩn giữa các seed vẫn đáng kể, nhất là fixed tại tương quan cao, do vậy cần báo cả seed tệ nhất và số seed thắng bên cạnh trung bình.')

h('6. Kiểm tra trên đặc trưng thật với nhãn tổng hợp')
p('Thí nghiệm real_x_v2 dùng 11 bộ cột đặc trưng thật, nhãn Syn5/Syn6 được sinh lại và 10 seed, nên F1 là khả năng khôi phục ground truth tổng hợp trên cấu trúc đặc trưng thật. Các bộ dữ liệu không phải 11 tập độc lập và nhiều seed sử dụng các dòng chồng lấn; khoảng tin cậy hoặc p-value giả định độc lập hoàn toàn có thể quá lạc quan.')
table(['Bộ cột','Fixed Syn5/6','Distill Syn5/6','ΔF1 Syn5/6'],[
('house_sales cao','80,6 / 75,9','87,4 / 85,3','+6,7 / +9,4'),('superconduct cao','19,4 / 24,8','32,9 / 52,4','+13,5 / +27,6'),('elevators cao','82,3 / 75,3','84,6 / 82,3','+2,3 / +7,0'),('Ailerons cao','74,7 / 75,8','74,5 / 77,1','−0,2 / +1,3')])
p('Trung bình distill tăng khoảng 2,6 điểm trên 22 tổ hợp; nếu bỏ hai tổ hợp superconduct cao còn khoảng +0,8. Không nên suy ra mọi tập có tương quan cao đều hưởng lợi. Chẩn đoán phụ lục báo độ biến thiên tăng ở Ailerons cao và một số trường hợp khác; mức độ cải thiện trung bình không đồng nghĩa từng seed đều tốt hơn.')
sub('Đối chứng λ, teacher và group masking')
p('Fixed với λ = 0,1 đạt 56,7 / 61,1 trên superconduct cao Syn5/Syn6 so với distill 32,9 / 52,4; nhưng làm trung bình 12 tổ hợp được xem là khỏe giảm khoảng 22 điểm so với fixed gốc. Đối chứng này quan trọng để không quy mọi lợi ích cho distill. Một quy tắc chọn λ bằng validation không dùng ground truth feature vẫn là câu hỏi mở; không xem λ chọn sau khi nhìn F1 test là phương pháp triển khai được.')
p('Teacher 1.000 epoch cải thiện trung bình khoảng +8,0 trên 4 ô phát triển nhưng giảm −2,8 so với distill gốc trên 18 ô giữ lại, tốt hơn ở 3/18 ô. Group masking không đạt mục tiêu mức nhóm đã nêu; F1 feature giảm ở 17/22 ô. Nhóm ít và lớn có thể làm F1 mức nhóm gần phương án chọn hết, nên cần so sánh baseline đơn giản. Whitening đầu vào selector, predictor, hoặc cả hai cũng không cải thiện nhất quán; số Syn5/Syn6 trong thí nghiệm tương quan đều lần lượt khoảng +1,0/+0,1; −6,5/−1,2; −8,5/−9,9.')

h('7. Kết quả mới: California, Credit Default và TCGA')
p('California là bán tổng hợp: đặc trưng California thật, nhãn xác suất và mặt nạ chuẩn được tạo theo quy tắc. Validation pilot với 5 seed cho F1 fixed 87,41, distill 82,74, same-corr 83,44. Test 10 seed 100–109 trên cùng lần chia, λ = 0,06, cho fixed 84,78, distill 79,82, same-corr 81,85. FDR tương ứng 23,94; 32,15; 28,89, và số feature trung bình 4,19; 4,60; 4,44. Distill giảm 4,97 điểm F1 so với fixed. Đây là một lần chia; nhãn giá nhà thật không được dùng trong benchmark này. Thí nghiệm California là pilot độc lập với các tập train và code synthetic trước đó.')
p('Credit nhãn thật: fixed, 20 bootstrap, λ = 0,1, test AUC khoảng 0,765, PR-AUC 0,543 và accuracy 0,821; chọn trung bình 7,69/23 feature. Jaccard giữa các mặt nạ của cùng mẫu theo ngưỡng 0,5 khoảng 0,373; top-5 khoảng 0,336. PAY_0 và LIMIT_BAL được chọn trung bình 96,8% và 84,1% trên các cặp mẫu–mô hình. Lưu ý đây là tần suất, không phải sự đúng đắn của giải thích. Chưa có so sánh distill trên Credit.')
p('Đối chứng Credit: bootstrap-only Jaccard ngưỡng 0,618, top-5 0,473, chọn 9,21; seed-only tương ứng 0,439, 0,436, chọn 4,85; kết hợp 0,373, 0,336, chọn 7,69. Seed-only dùng train đầy đủ còn bootstrap-only dùng mẫu lặp, seed cũng chi phối các phép ngẫu nhiên khác. Vì vậy không xem các số là phép phân rã nguyên nhân hay ý nghĩa thống kê chính xác.')
p('TCGA nhãn thật: 572 dòng với 510 mã bệnh nhân; chia theo bệnh nhân. Fixed λ = 0,3 và distill λ = 0,6 được chọn trên validation nhằm có độ thưa gần nhau; test lần lượt chọn 42,59 và 41,54 gene, Jaccard ngưỡng 0,385 và 0,398, top-5 0,129 và 0,112, macro-F1 dự đoán khoảng 0,720 và 0,702. Hai λ khác nhau; tập test mới có thể chồng lấn bệnh nhân từng xuất hiện trong test cũ đã xem. Không xem đây là đánh giá độc lập hoàn toàn hoặc chứng minh lời giải thích gene đúng.')

h('8. Giới hạn, kết luận và đề xuất cho slide')
p('Các số trên dữ liệu tổng hợp đo F1 chọn đặc trưng theo ground truth do bộ sinh xác định; số F1 dự đoán trên nhãn thật là chỉ số khác. Các seed thường chia sẻ tập nguồn hoặc cùng tập test. Không sử dụng số cặp Jaccard như số quan sát độc lập; không coi mức chênh trung bình là ý nghĩa thống kê. Cấu trúc đều, khối, Toeplitz và bộ dữ liệu thật khác nhau không thể gộp thành một quy luật đơn điệu theo ρ.')
p('Kết luận có thể trình bày: distill là một biến thể huấn luyện có điều kiện, cải thiện rõ feature recovery trên một số benchmark tổng hợp tương quan cao, đặc biệt Syn3, Syn5, Syn6 trong các lượt xác nhận; Syn4 tăng nhỏ hơn. Pilot Syn1/Syn2 không cải thiện, California test suy giảm và TCGA chưa thấy lợi ích rõ. Trên Credit chưa có đối chứng distill. Accuracy có thể gần như không đổi ngay cả khi F1 feature khác biệt lớn; vì vậy báo đồng thời F1, TPR/FDR, số feature và chỉ số dự đoán.')
p('Đề xuất mạch trình bày: (1) vấn đề tương quan cao; (2) oracle và điều kiện không triển khai được; (3) teacher và đầu vào giả; (4) kết quả Syn xác nhận và các cấu trúc; (5) đặc trưng thật với nhãn Syn; (6) California và nhãn thật; (7) kết luận có điều kiện và hướng tiếp theo. Các hình cần ghi seed, mức ρ, λ, loại nhãn và tách rõ validation/test.')

h('9. Danh mục dữ liệu và tài liệu đối chiếu')
p('Nguồn ba PDF: Cải tiến Hide&Seek dưới tương quan đặc trưng cao (2).pdf; Phụ lục số liệu chi tiết.pdf; Giai đoạn trước số liệu đầy đủ.pdf. Nguồn kết quả gốc: experiments/hs_improvement_FULL.zip (results_raw, code, cpu_runs, logs, figures); các kết quả mới: experiments/report_new_metrics_v2.tar.gz, experiments/syn_all_pilot_results.tar.gz, experiments/syn_confirm_results.tar.gz, experiments/california_test_confirm_results.tar.gz và experiments/hs_real_labels_bootstrap_results.zip. Gói nhãn thật lưu mặt nạ từng mẫu nhưng snapshot code đóng gói không đảm bảo là đúng phiên bản của mọi run trước.')
p('Bảng và figure đã có mã hoặc nguồn: experiments/figures_report; số liệu mỗi lượt xem metrics.jsonl/metrics.csv, cấu hình xem config.json. Kết quả California test được lấy từ summary.json và metrics.jsonl trong california_test_confirm_results.tar.gz. Kết quả trên nhãn thật và California bổ sung các nội dung từng được liệt kê là chưa thực hiện trong tài liệu cũ.')

out=root/'Bao_cao_cai_tien_Hide_and_Seek_day_du.docx'
doc.save(out)
print(out)
