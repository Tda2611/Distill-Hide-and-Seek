import json
import statistics
import tarfile
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt

ROOT=Path(__file__).resolve().parents[1]
archive=ROOT/'results'/'archives'/'lambda_full_results.tar.gz'
with tarfile.open(archive) as t:
    def read_run(lam):
        base=f'experiments/lambda_full_20261121_183023_lam{lam}/'
        return json.load(t.extractfile(base+'config.json')), [json.loads(line) for line in t.extractfile(base+'metrics.jsonl') if line.strip()]
    cfg01, rows01=read_run('0.1'); cfg03, rows03=read_run('0.3')

doc=Document(); normal=doc.styles['Normal']; normal.font.name='Times New Roman'; normal.font.size=Pt(11)
normal.paragraph_format.space_after=Pt(6)
for section in doc.sections:
    section.top_margin=section.bottom_margin=Cm(2.2); section.left_margin=section.right_margin=Cm(2.3)
doc.add_heading('BÁO CÁO KHẢO SÁT λ CỦA HIDE&SEEK VÀ DISTILL',0)
doc.add_paragraph('Syn1–Syn6 · tương quan đều ρ = 0,9 · seed 200–209 · 21/11/2026')
def h(x): doc.add_heading(x,1)
def p(x): doc.add_paragraph(x)
def table(head,rows):
    t=doc.add_table(rows=1,cols=len(head)); t.style='Table Grid'
    for cell,value in zip(t.rows[0].cells,head): cell.text=str(value)
    for row in rows:
        for cell,value in zip(t.add_row().cells,row): cell.text=str(value)
def get(rows,ds,method): return sorted([r for r in rows if r['dataset']==ds and r['method']==method],key=lambda r:r['seed'])
def mean(rs,key): return statistics.mean(r[key] for r in rs)
def fs(v): return f'{v:.2f}'.replace('.',',')
h('1. Mục tiêu và câu hỏi nghiên cứu')
p('Lượt chạy này kiểm tra liệu lợi ích của biến thể distill so với Hide&Seek fixed còn xuất hiện khi thay mức phạt độ thưa λmax. Đồng thời, nhóm kiểm tra những bộ mà distill không cải thiện và xem mức chọn feature, TPR, FDR cùng chất lượng dự đoán thay đổi như thế nào. Đây là thí nghiệm synthetic, không phải đánh giá trên nhãn thật hay so sánh với toàn bộ phương pháp trong bài báo.')
h('2. Thiết kế thí nghiệm')
p('Đánh giá Syn1–Syn6 với 11 feature Gaussian tương quan đều: các phần tử ngoài đường chéo của ma trận tương quan bằng ρ = 0,9. Mô hình được huấn luyện và đánh giá tại cùng ρ. Hai mức λmax là 0,1 và 0,3; ở mỗi mức chạy fixed và distill cho 10 seed 200–209. Tổng số lượt là 6 × 2 × 2 × 10 = 240, mỗi mức λ gồm 120 lượt.')
p('Theo cấu hình lưu trong gói kết quả, mỗi lượt có 10.000 mẫu train, 10.000 mẫu validation, 500 epoch; distill thêm 10.000 mẫu giả và teacher 300 epoch. Mask được ngưỡng hóa tại 0,5. Trọng số phạt tăng theo lịch (epoch/E)² × λmax; λmax được giữ cố định trong từng lượt, không phải λ ở mỗi epoch cố định. Cả hai phương pháp và hai λ dùng cùng danh sách bộ và cùng data_seed_base; theo script, dữ liệu được sinh từ cùng dataset index và seed, nên so sánh được ghép theo dataset và seed trong thí nghiệm này.')
p('Fixed là vòng huấn luyện Hide&Seek được viết trong synthetic_distill_all.py; distill bổ sung dữ liệu Gaussian và nhãn mềm từ teacher. Không coi fixed là toàn bộ pipeline gốc chạy lại bit-for-bit. Kết quả được ghi là validation, không phải tập test xác nhận độc lập. F1 là F1 khôi phục feature ground truth theo từng mẫu; ACC là accuracy dự đoán. TPR và FDR đo tỷ lệ phát hiện đúng và tỷ lệ chọn sai. Selected là phần trăm feature được chọn trung bình trên 11 feature.')
h('3. Kết quả F1 chọn đặc trưng')
body=[]
for ds in [f'Syn{i}' for i in range(1,7)]:
    aa=get(rows01,ds,'fixed'); ab=get(rows01,ds,'distill'); ba=get(rows03,ds,'fixed'); bb=get(rows03,ds,'distill')
    body.append([ds,fs(mean(aa,'f1')),fs(mean(ab,'f1')),fs(mean(ab,'f1')-mean(aa,'f1')),fs(mean(ba,'f1')),fs(mean(bb,'f1')),fs(mean(bb,'f1')-mean(ba,'f1'))])
table(['Bộ','Fixed 0,1','Distill 0,1','Δ 0,1','Fixed 0,3','Distill 0,3','Δ 0,3'],body)
p('Bảng 1. F1 chọn đặc trưng trung bình (%), Δ = distill − fixed, tính theo từng cấu hình trên cùng 10 seed. Tại λmax = 0,1, distill tăng 10,23 điểm ở Syn5 và 23,35 điểm ở Syn6; nhưng giảm 17,03 ở Syn1, 19,98 ở Syn2 và 5,85 ở Syn4. Trên Syn3 mức tăng 0,86 nhưng chỉ thắng 4/10 seed, nên không đủ để nói có lợi ích ổn định.')
p('Tại λmax = 0,3, distill tăng 16,94 điểm ở Syn3, 20,57 ở Syn5 và 33,18 ở Syn6; Syn1 và Syn2 giảm. Syn4 tăng 0,53 và thắng 5/10 seed, không cho thấy cải thiện ổn định. Khi thay λ từ 0,3 sang 0,1, fixed tăng mạnh trên cả sáu bộ. Mỗi phép so sánh cần giữ rõ λ; không dùng kết quả fixed λ = 0,3 làm đại diện duy nhất cho baseline.')
h('4. Chênh lệch ghép cặp và số seed thắng')
body=[]
for lam,rows in [('0,1',rows01),('0,3',rows03)]:
    for ds in [f'Syn{i}' for i in range(1,7)]:
        a={r['seed']:r for r in get(rows,ds,'fixed')}; b={r['seed']:r for r in get(rows,ds,'distill')}; dif=[b[s]['f1']-a[s]['f1'] for s in sorted(a)]
        body.append([lam,ds,fs(statistics.mean(dif)),fs(statistics.stdev(dif)),f'{sum(x>0 for x in dif)}/10',fs(min(dif)),fs(max(dif))])
table(['λmax','Bộ','Δ TB','SD Δ','Thắng','Δ nhỏ nhất','Δ lớn nhất'],body)
p('Bảng 2. SD mẫu (ddof = 1) của chênh lệch ghép cặp; không phải SD của từng phương pháp trong summary.txt. Mười seed không chứng minh độc lập thống kê hoàn toàn, và các phép so sánh cùng dùng một thiết kế benchmark; bảng không kèm tuyên bố ý nghĩa thống kê.')
h('5. TPR, FDR, tỷ lệ chọn và chất lượng dự đoán')
body=[]
for lam,rows in [('0,1',rows01),('0,3',rows03)]:
    for ds in [f'Syn{i}' for i in range(1,7)]:
        a=get(rows,ds,'fixed'); b=get(rows,ds,'distill')
        body.append([lam,ds,fs(mean(a,'tpr'))+' / '+fs(mean(b,'tpr')),fs(mean(a,'fdr'))+' / '+fs(mean(b,'fdr')),fs(100*mean(a,'selected'))+' / '+fs(100*mean(b,'selected')),fs(mean(a,'acc'))+' / '+fs(mean(b,'acc'))])
table(['λmax','Bộ','TPR fixed / distill','FDR fixed / distill','Chọn % fixed / distill','ACC % fixed / distill'],body)
p('Bảng 3. Tỷ lệ chọn là mean mask nhị phân theo số feature, nhân 100; không phải FDR. Ở λ = 0,1, Syn5 TPR tăng từ 70,7% lên 95,4%, đồng thời FDR tăng từ 20,0% lên 25,0%; Syn6 TPR tăng từ 55,7% lên 88,8% và FDR giảm nhẹ từ 20,2% xuống 19,0%. Ngược lại, Syn1 FDR tăng từ gần 0 lên 26,4%. Số liệu cho thấy F1 tăng có thể đi kèm đánh đổi về feature dư hoặc số lượng feature được chọn.')
p('Accuracy thay đổi rất ít trong các cấu hình trong bảng dù F1 feature chênh đáng kể. Ví dụ Syn6 λ = 0,3, fixed và distill lần lượt khoảng 84,98% và 84,92% accuracy, trong khi F1 feature chênh 33,18 điểm. Do đó không dùng accuracy một mình để kết luận độ đúng của lời giải thích.')
h('6. So sánh λ và baseline mạnh')
p('Ở λ = 0,1, trung bình F1 của fixed trên sáu bộ và 10 seed là 85,26%, còn distill 83,86%: trung bình distill thấp hơn 1,40 điểm. Ở λ = 0,3, fixed đạt 59,89% và distill 69,04%: distill cao hơn 9,15 điểm. Các trung bình này trọng số ngang nhau cho sáu benchmark; có thể che khuất khác biệt lớn giữa từng bộ và không đại diện dữ liệu ngoài benchmark.')
p('So sánh trung bình khác λ: fixed λ = 0,1 cao hơn distill λ = 0,3 trên Syn1–Syn5; Syn6 fixed 60,56 so với distill 63,09. Cùng seed và quy tắc sinh dữ liệu giúp đối chiếu, nhưng đây là so sánh cấu hình, không chứng minh cách chọn λ trên dữ liệu mới. Chọn λ sau khi xem ground truth feature của tập validation/test sẽ làm đánh giá lạc quan; cần thiết kế quy tắc chọn λ trên validation không dùng ground truth nếu muốn triển khai thực tế.')
h('7. Liên hệ với bài báo và các lần chạy trước')
p('Bài báo ghi λmax = 0,3 cho synthetic độc lập ở Mục 4.1; phần mô tả Figure 4 về tương quan không ghi rõ giá trị λ theo từng ρ. Notebook correlated.ipynb trong dự án có cấu hình được chọn λ = 0,1 ở ρ = 0,9, nhưng chưa xác minh artifact này chính là cấu hình tạo Figure 4. Figure 4 trình bày F1 trung bình qua Syn1–Syn6; giá trị khoảng 88–89% chỉ là đọc xấp xỉ từ hình, không phải F1 từng bộ.')
p('Gói goc/hide_seek_results_for_chat.tar.gz ghi ρ = 0,9, λ = 0,1, 21 seed và trung bình 85,23%; Syn5/Syn6 lần lượt 71,48/62,62. Đây là một lượt tái lập khác, không ghép cặp trực tiếp với seed 200–209 và pipeline pilot mới. Các giá trị 40,5/35,5 trong tài liệu giai đoạn trước không được tự gán là kết quả tác giả bài báo. Cần đối chiếu pipeline cùng dữ liệu/seed mới đánh giá được mức tương đương triển khai.')
h('8. Giới hạn và kết luận')
p('Kết quả chỉ bao phủ tương quan đều ρ = 0,9, hai mức λ và 10 seed trên dữ liệu synthetic; không xác nhận kết quả trên California, Credit, TCGA hay cấu trúc khối/Toeplitz. Các seed có thể tạo cả dữ liệu và khởi tạo khác nhau; không tách riêng bất định do dữ liệu và do tối ưu. Các lượt đánh giá trên validation nên chưa thay thế kiểm tra độc lập sau khi lựa chọn cấu hình. Chưa có khoảng tin cậy hoặc kiểm định phù hợp cho nhiều phép so sánh; số seed thắng mang tính mô tả.')
p('Trong điều kiện khảo sát, distill có lợi rõ trên Syn5/Syn6 với cả hai λ nhưng làm giảm F1 trên Syn1/Syn2; ở λ = 0,1 tổng trung bình sáu bộ thấp hơn fixed. Đây là biến thể có điều kiện, không phải cải tiến tổng quát. Hướng tiếp theo là chọn λ và lựa chọn có dùng distill trên validation mà không dùng ground truth feature, rồi đánh giá trên nhiều lần chia và benchmark giữ lại.')
h('9. Nguồn và tái lập')
p('Nguồn chính: experiments/lambda_full_results.tar.gz; thư mục lambda_full_20261121_183023_lam0.1 và lam0.3, gồm config.json, metrics.jsonl, summary.json, summary.txt, log và snapshot synthetic_distill_all.py, Data_Generation.py. Bài báo: https://arxiv.org/html/2608.16689; đối chứng cũ: goc/hide_seek_results_for_chat.tar.gz. Số trên bảng được tính trực tiếp từ metrics.jsonl; các mô tả pipeline dựa trên snapshot mã trong archive.')
out=ROOT/'docs'/'Bao_cao_khao_sat_lambda_20261121.docx'; doc.save(out); print(out)
