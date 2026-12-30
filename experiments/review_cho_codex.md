# Danh sách sửa báo cáo Hide&Seek (Nhóm 12), gửi Codex kiểm tra

Bản được xem: `Hide_Seek (4).pdf` (30/12/2026). Số trang là số in ở chân trang.

## Nhờ Codex

1. Đối chiếu từng mục dưới đây với PDF/.tex mới nhất và file kết quả.
2. Ghi vào dòng **Codex:** của mỗi mục: `Đúng`, `Sai` (kèm lý do) hoặc `Đã sửa`.
3. Lỗi mới phát hiện thì thêm vào mục D.
4. Không thay số liệu nếu chưa mở được file nguồn.

5. Với mục A7: chạy `python -X utf8 experiments/kiem_dinh_t.py` rồi đối chiếu với phụ lục P1; kiểm tra công thức t hiệu chỉnh Nadeau–Bengio và nội dung trích Demšar (2006) theo bài gốc.
6. Mọi nội dung đưa vào báo cáo phải theo mục A6.

B1 được thay bằng cách sửa Hình 5 trong A6.

Quy ước: từ nay mọi yêu cầu sửa báo cáo đều ghi vào file này.

---

## A. Phải sửa

### A1. Mục 4.4.3 thiếu kết quả âm trên Syn1–Syn6 (trang 45)

Bản hiện tại chỉ nhắc một đợt 5 lần chạy cho Syn1, Syn2. Cần đưa lại bảng sau. Số trong ngoặc là số lần chưng cất cao hơn bản gốc.

F1 (%), tương quan đều ρ = 0,9, seed (giá trị khởi tạo) 200–209:

| Bộ | λ = 0,1: gốc → chưng cất | λ = 0,3: gốc → chưng cất |
|---|---|---|
| Syn1 | 99,6 → 82,5 (1/10) | 76,7 → 72,0 (5/10) |
| Syn2 | 92,4 → 72,4 (0/10) | 73,9 → 62,3 (0/10) |
| Syn3 | 97,6 → 98,4 (4/10) | 66,7 → 83,6 (10/10) |
| Syn4 | 89,4 → 83,5 (1/10) | 69,1 → 69,7 (5/10) |
| Syn5 | 72,1 → 82,3 (9/10) | 43,0 → 63,6 (10/10) |
| Syn6 | 60,6 → 83,9 (10/10) | 29,9 → 63,1 (9/10) |

Nguồn: `experiments/lambda_full_results.tar.gz`, hai tệp `summary.txt` trong `lambda_full_20261121_183023_lam0.1` và `..._lam0.3`. Tệp này đã có trên nhánh `bao-cao`.

Codex:

### A2. Kết quả chính dùng λ = 0,3, mức bản gốc yếu (mục 4.4)

Bảng IV.1 dùng λmax = 0,1 tại ρ = 0,9. Ở λ = 0,1, bản gốc đạt 72,1 trên Syn5, cao hơn chưng cất ở λ = 0,3 (63,6). Ở cùng λ = 0,1, chưng cất vẫn cao hơn trên Syn5 và Syn6, giảm trên Syn1, Syn2, Syn4. Cần nêu rõ cả hai mức (dùng bảng A1).

Codex:

### A3. Câu hỏi nghiên cứu: thiếu RQ1, RQ2–RQ4 chưa viết đủ câu hỏi trước chương VI

Đặt theo chương III, bốn câu trùng tiêu đề chương VI.

**Mục 3.1.1**, thêm cuối đoạn đầu:

> Đây là câu hỏi nghiên cứu thứ nhất, **RQ1: Nhóm tái lập được những kết quả nào?**

**Mục 3.7**, thay câu cuối ("Trong Chương IV, nhóm trở lại dữ liệu tổng hợp…"):

> Từ đó, nhóm đặt ba câu hỏi nghiên cứu cho Chương IV. **RQ2: Tương quan ảnh hưởng đến bộ chọn ra sao?** **RQ3: Thay đổi dữ liệu huấn luyện có giúp chọn đúng biến hơn không?** **RQ4: Khi nào soft label (nhãn mềm) giúp chọn đúng biến hơn?** Để trả lời, nhóm trở lại dữ liệu tổng hợp, giữ nguyên quy luật sinh nhãn và thay đổi mức tương quan cũng như dữ liệu huấn luyện.

**Mục 4.1**, thay đoạn "Ba câu hỏi nghiên cứu định hướng… hay không.":

> Để trả lời RQ2, nhóm đo chất lượng lựa chọn khi tăng tương quan. Với RQ3, nhóm giữ phân phối đánh giá cố định và thay đổi thành phần dữ liệu huấn luyện. Với RQ4, nhóm dùng xác suất do teacher (mô hình giáo viên) dự đoán làm nhãn mềm và xác định khi nào cách này giúp Hide&Seek chọn đúng biến hơn.

Codex:

### A4. Hình 10 sai luồng (trang 43)

`x_syn` chỉ đi vào giáo viên, không đi vào bước trộn. `x_real` đi vào giáo viên mà không ghi là để huấn luyện. Ký hiệu trong hình (Σ_syn, y_soft) khác trong bài (Σ_β, q(x̃)). Chữ quá nhỏ.

Thay bằng `experiments/figures_report/ch4_kien_truc_distill.pdf`.

Codex:

### A5. Tài liệu [1] thiếu đường dẫn (trang 57)

Thêm `https://github.com/Tda2611/Hide-Seek`.

Codex:

### A6. Yêu cầu của thầy về ngôn ngữ (toàn báo cáo)

**Toàn bộ báo cáo phải là tiếng Việt**, gồm văn bản, bảng, chú thích và chữ trong hình. Ngoại lệ: thuật ngữ (theo quy tắc dưới), tên riêng, tên phương pháp, tên bộ dữ liệu, tên tệp mã và tài liệu tham khảo.

Chỗ cần sửa đã thấy:

- **Hình 5** (trang 35): ba đoạn chụp nguyên văn tiếng Anh. Bỏ ảnh chụp, chỉ giữ phần tiếng Việt và ghi "theo [2], trang …". Sửa này thay cho B1.
- **Tên phương án** `fixed`, `distill` (trang 45), `indep`, `distill_oracle`: viết là bản gốc, bản chưng cất, đối chứng biến độc lập, đối chứng xác suất đúng. Chỉ giữ tên tiếng Anh ở mục 6.4 khi chỉ tham số trong mã (kể cả `mixed`).
- **Chữ trong mọi hình**: rà nhãn trục, chú giải và tiêu đề còn tiếng Anh.

Báo cáo viết bằng tiếng Việt. Thuật ngữ viết bằng tiếng Anh, mở ngoặc ghi tiếng Việt, ví dụ `selector (bộ lựa chọn)`. Áp dụng ở lần xuất hiện đầu tiên và trong bảng thuật ngữ; các lần sau dùng thống nhất một cách gọi. Báo cáo hiện phần lớn chỉ ghi tiếng Việt.

| Cách viết ở lần đầu |
|---|
| Selector (bộ lựa chọn) |
| Predictor (bộ dự đoán) |
| Mask (mặt nạ) |
| Instance-wise feature selection (lựa chọn đặc trưng theo từng mẫu) |
| Switch feature (biến chuyển mạch) |
| Information leakage (rò rỉ thông tin) |
| Marginal distribution (phân phối biên) |
| KL divergence (độ phân kỳ KL) |
| Cross-entropy (entropy chéo) |
| Parsimony (tính gọn) |
| Annealing schedule (lịch tăng mức phạt) |
| Ground truth (tập đặc trưng đúng) |
| Seed (giá trị khởi tạo) |
| Epoch (vòng huấn luyện) |
| Baseline (đối chứng) |
| Ensemble (kết hợp nhiều mô hình) |
| Knowledge distillation (chưng cất tri thức) |
| Teacher (mô hình giáo viên) |
| Soft label (nhãn mềm) |
| Explainable AI (XAI) (trí tuệ nhân tạo giải thích được) |
| MLP (mạng nơ-ron truyền thẳng nhiều lớp) |
| TPR (tỷ lệ phát hiện đúng) |
| FDR (tỷ lệ phát hiện sai) |

Bảng thuật ngữ (trang 5–6): cột đầu ghi tiếng Anh kèm tiếng Việt trong ngoặc. Đoạn văn đề xuất ở các mục khác cũng theo quy tắc này.

Codex:

### A7. Thêm kiểm định thống kê (thầy yêu cầu), đặt sau Bảng IV.4

Cách chọn phép kiểm định theo tài liệu:

| Tình huống | Phép kiểm định | Nguồn |
|---|---|---|
| Dữ liệu tổng hợp, mỗi giá trị khởi tạo sinh dữ liệu mới | t bắt cặp; đối chiếu bằng Wilcoxon | Shapiro–Wilk trên chênh lệch đều p > 0,05 |
| Dữ liệu thực, chia train/test lặp lại từ một tập | t hiệu chỉnh: phương sai nhân (1/n + n_test/n_train) | Nadeau và Bengio (2003) |
| So sánh qua nhiều bộ dữ liệu | Wilcoxon, mỗi bộ một giá trị | Demšar (2006) |
| Nhiều cấu hình cùng lúc | Hiệu chỉnh Holm | Holm (1979) |

File `Kiem-dinh-t-test.docx` của thầy dùng t một mẫu trên chênh lệch qua nhiều bộ dữ liệu, lại tính sai độ lệch chuẩn và kết luận ngược. Mã tính: `experiments/kiem_dinh_t.py`.

Tài liệu cần thêm vào chương VII nếu dùng:

- C. Nadeau, Y. Bengio. Inference for the generalization error. *Machine Learning*, 52:239–281, 2003.
- J. Demšar. Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7:1–30, 2006.
- S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6:65–70, 1979.

Đoạn đề xuất:

> **Kiểm định thống kê.** Với mỗi cấu hình, nhóm lấy chênh lệch F1 giữa bản chưng cất và bản gốc ở cùng giá trị khởi tạo (n = 10), rồi dùng paired t-test (kiểm định t bắt cặp) với H₀: μ = 0 và Hₐ: μ ≠ 0. Ở mức ý nghĩa α = 0,05 và bậc tự do 9, giá trị tới hạn là 2,262. Vì kiểm định nhiều cấu hình cùng lúc, p-value (giá trị p) được hiệu chỉnh theo phương pháp Holm trong từng bảng.
>
> | Cấu trúc | Bộ | Chênh lệch trung bình | s | t | p hiệu chỉnh | Kết luận |
> |---|---|---|---|---|---|---|
> | Đều | Syn4 | +3,93 | 2,23 | 5,57 | 0,002 | Tăng |
> | Đều | Syn5 | +15,75 | 7,79 | 6,39 | 0,001 | Tăng |
> | Đều | Syn6 | +35,19 | 24,07 | 4,62 | 0,008 | Tăng |
> | Khối | Syn4 | +5,89 | 9,16 | 2,03 | 0,22 | Chưa có ý nghĩa |
> | Khối | Syn5 | +1,84 | 2,91 | 2,00 | 0,22 | Chưa có ý nghĩa |
> | Khối | Syn6 | +8,35 | 4,18 | 6,31 | 0,001 | Tăng |
> | Toeplitz | Syn4 | −3,31 | 3,40 | −3,08 | 0,053 | Chưa có ý nghĩa |
> | Toeplitz | Syn5 | +0,09 | 7,89 | 0,04 | 0,97 | Chưa có ý nghĩa |
> | Toeplitz | Syn6 | +11,14 | 9,53 | 3,70 | 0,025 | Tăng |
>
> Chưng cất làm F1 tăng có ý nghĩa thống kê ở 5/9 cấu hình, chưa thấy khác biệt có ý nghĩa ở 4 cấu hình. Trong đó, Syn4 với cấu trúc Toeplitz có F1 giảm 3,31 điểm, sát ngưỡng (p hiệu chỉnh 0,053). Ở đợt chạy Syn1–Syn6 (bảng A1) với λ = 0,1, F1 tăng có ý nghĩa trên Syn5, Syn6, giảm trên Syn1, Syn2, Syn4; với λ = 0,3, tăng trên Syn3, Syn5, Syn6, giảm trên Syn2.
>
> Trên đặc trưng thực (Phụ lục A, 22 cấu hình), các lần chạy chia lại cùng một tập dữ liệu nên nhóm dùng kiểm định t hiệu chỉnh của Nadeau và Bengio với n_test/n_train = 0,5. Sau hiệu chỉnh Holm, chỉ có Superconduct nhóm tương quan thấp với Syn5 khác biệt có ý nghĩa (giảm 2,65 điểm). Superconduct nhóm tương quan cao với Syn6 tăng 27,64 điểm ở cả 10 lần chạy nhưng p hiệu chỉnh là 0,067. So sánh qua sáu bộ dữ liệu bằng Wilcoxon cho p = 0,44, chưa thấy chưng cất tốt hơn một cách nhất quán.

Lưu ý khi viết:

- "Chưa có ý nghĩa" không có nghĩa là hai phương pháp bằng nhau.
- Kiểm định hiệu chỉnh khá thận trọng với bộ lớn như Higgs, vì các lần chia ít trùng nhau.
- Đối chiếu Wilcoxon trên Bảng IV.4 khớp 7/9 ô. Hai ô sát ngưỡng đổi kết luận: Toeplitz Syn4 (giảm, p = 0,049) và Toeplitz Syn6 (p = 0,078).
- **Sửa câu ở mục 4.4.2** "Các lần chạy dùng chung dữ liệu…": trong `utils/synthetic_distill_all.py` (dòng 158), mỗi giá trị khởi tạo sinh dữ liệu tổng hợp mới. Câu này chỉ đúng một phần cho đặc trưng thực.
- Bảng IV.2 và IV.3 (đợt dữ liệu hỗn hợp) chưa kiểm định vì file kết quả theo từng lần chạy chỉ có trên máy của nhóm.

Codex:

## B. Nên sửa

### B1. Hình 5 còn chữ ẩn của trang bài báo (trang 35)

Hình cắt từ PDF vẫn giữ chữ ngoài vùng nhìn thấy: trích văn bản không cắt khung được hơn 10.000 ký tự, so với khoảng 2.700 ký tự hiển thị. Phần mềm kiểm tra trùng lặp có thể tính vào. Chèn lại bằng ảnh PNG đã cắt.

Codex:

### B2. Mục 4.1.3 (trang 37)

Đối chứng cổ điển chỉ đạt F1 12,74%, thấp bất thường so với các phép thử khác. Ghi rõ cấu hình hoặc bỏ phép thử.

Codex:

### B3. Mục 4.1 (trang 36–37)

Nói đã khảo sát trì hoãn tăng phạt và thay đổi mức phạt theo sai số dự đoán nhưng không có kết quả. Thêm kết quả hoặc bỏ câu.

Codex:

### B4. Thiếu cấu hình

- Hình 6(a, b): thiếu ρ và số lần chạy.
- Mục 4.3.3: thiếu λ.
- Bảng IV.6: California (λ = 0,06, seed 100–109), TCGA và Credit thiếu λ hoặc số lần chạy.

Codex:

### B5. Mục 6.4 (trang 54–55)

Hình 11 dùng `val_rho00`, `val_rho05`, nằm trong `experiments/hs_all_results.zip`, không nằm trong `experiments/ket_qua_cho_codex` như mục 6.4 gợi ý. Nếu làm A1, ghi thêm nguồn kết quả `lambda_full`.

Codex:

### B6. Mục 6.1 (trang 53)

RQ1 nên nêu F1 trên tín dụng nhãn mô phỏng (lệch dưới 0,8 điểm) và ghi 0,765 là với nhãn CDY. RQ4 nên nhắc Syn1, Syn2 giảm.

Codex:

### B7. Hình 4 (trang 33)

Ảnh rất giống hàng Hide&Seek trong Hình 5 của bài báo. Xác nhận đây là ảnh từ lượt chạy của nhóm.

Codex:

## C. Lỗi nhỏ

| # | Chỗ | Hiện tại | Sửa thành |
|---|---|---|---|
| C1 | Bảng thuật ngữ | Độ bất định chéo | Cross-entropy (entropy chéo) |
| C2 | Mục 3.6.1 | Bản lưu Kaggle có ít hơn tám ảnh sai | Bản lưu Kaggle sai ít hơn A100 tám ảnh |
| C3 | Mục 6.1, RQ2 | trên 96,95% số mẫu | ở 96,95% số mẫu |
| C4 | Mục 2.6 | ba vấn đề | Bài báo nêu bốn đóng góp |
| C5 | Mục 5.2 | chín công trình | tám công trình và Hide&Seek |
| C6 | Chương V | REAL-X | REAL-x |
| C7 | Hình 12 | Không thấy hộp Syn4 | Ghi chú: Syn4 gần 100% nên hộp chỉ còn một vạch |
| C8 | Lời nói đầu | Chỉ nhắc tái lập | Thêm phần cải tiến |

Codex:

## D. Chưa ai kiểm tra, nhờ Codex

- Cột "Nhóm" của các bảng chương III so với log chạy.
- Tài liệu [10]–[17]: có thật không, đúng tác giả, hội nghị, trang và đường dẫn không.
- Bảng IV.2 và Hình 9 so với file kết quả (chỉ lưu trên máy của nhóm).

Lỗi mới:

---

## E. File kiểm định của thầy (`C:\UET\CSHTT\Kiem-dinh-t-test.docx`)

File này thuộc một nghiên cứu khác (CD-AMC, LDA, AMC), dùng làm mẫu phương pháp. Không sửa vào báo cáo Hide&Seek; nhờ Codex kiểm tra lại để nhóm báo thầy.

Trung bình chênh lệch (1,3875 và 0,419) đúng với Bảng 2.6. Các lỗi:

| # | Lỗi | Trong file | Đúng |
|---|---|---|---|
| E1 | Độ lệch chuẩn chia n thay vì n−1 | 1,0417 và 0,3696 | 1,0688 và 0,3792 |
| E2 | Giá trị t so với μ₀ = 0,976 và 0,268 | 1,7303 và 1,7930 | 1,7219 và 1,7808 |
| E3 | Kết luận ngược | t lớn hơn tới hạn nên "không thể bác bỏ" | t lớn hơn tới hạn thì bác bỏ H₀; với LDA, 1,7219 < 1,7291 |
| E4 | Giả thuyết hai phía nhưng dùng giá trị tới hạn một phía; gọi 1,7291 là α | μ ≠ μ₀ với 1,7291 | Hai phía: 2,093; α = 0,05 |
| E5 | μ₀ sát ngưỡng, giống chọn sau khi xem kết quả | 0,976 và 0,268 | Kiểm định H₀: μ = 0, Hₐ: μ > 0: t = 5,81 và 4,94 |
| E6 | Tên phương pháp không thống nhất | DC-AMC (Bảng 2.7) | CD-AMC |

20 quan sát gồm 5 tập dữ liệu × 4 số chủ đề nên không hoàn toàn độc lập.

Câu báo thầy đề xuất:

> Thầy ơi, em tính lại thì độ lệch chuẩn trong Bảng 2.7 đang chia cho n; chia n−1 thì t của cột LDA là 1,72, thầy xem giúp em ạ.

Codex:

## F. Tóm tắt kết quả kiểm định Hide&Seek

| Phần | Kết quả |
|---|---|
| Bảng IV.4, λ = 0,3 | Tăng có ý nghĩa 5/9: đều Syn4, Syn5, Syn6; khối Syn6; Toeplitz Syn6 |
| Syn1–Syn6, λ = 0,1 | Tăng: Syn5, Syn6. Giảm: Syn1, Syn2, Syn4 |
| Syn1–Syn6, λ = 0,3 | Tăng: Syn3, Syn5, Syn6. Giảm: Syn2 |
| Đặc trưng thực, 22 cấu hình | Tăng: 0. Giảm: 1. Chưa thấy khác biệt: 21 |

Câu đề xuất cho báo cáo (mục 4.4.6 và 6.1):

> Chưng cất cải thiện F1 có ý nghĩa thống kê trên Syn6 ở cả ba cấu trúc tương quan và trên Syn4, Syn5 với tương quan đều. Lợi ích này không xuất hiện ở mọi bộ dữ liệu và chưa được xác nhận trên dữ liệu thực.

Câu này nói về λ = 0,3; khi dùng cần giữ phần λ = 0,1 ở mục A7.

Codex:

## G. Nguồn đã tra về phương pháp kiểm định

- [Demšar 2006, JMLR](https://jmlr.org/papers/v7/demsar06a.html): mới xác nhận qua tóm tắt.
- [Gói R correctR](https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html): công thức Nadeau–Bengio, chưa đọc bài gốc.
- [Colas và cộng sự, How Many Random Seeds?](https://arxiv.org/abs/1806.08295v2)
- [Bouthillier và cộng sự, Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098)
- Holm (1979): chưa tra, cần kiểm tra thông tin trích dẫn.

## Phụ lục P1. Đầu ra đầy đủ của `experiments/kiem_dinh_t.py`

`d` là chênh lệch F1 trung bình (chưng cất − bản gốc), `holm` là p đã hiệu chỉnh.

```
## Bảng IV.4, lambda = 0,3
Toeplitz Syn4                    n=10 d=  -3.31 s=  3.40 t= -3.08 p=0.013 holm=0.053  không có ý nghĩa
Toeplitz Syn5                    n=10 d=   0.09 s=  7.89 t=  0.04 p=0.97 holm=0.97  không có ý nghĩa
Toeplitz Syn6                    n=10 d=  11.14 s=  9.53 t=  3.70 p=0.005 holm=0.025  tăng
khối Syn4                        n=10 d=   5.89 s=  9.16 t=  2.03 p=0.073 holm=0.22  không có ý nghĩa
khối Syn5                        n=10 d=   1.84 s=  2.91 t=  2.00 p=0.076 holm=0.22  không có ý nghĩa
khối Syn6                        n=10 d=   8.35 s=  4.18 t=  6.31 p=0.00014 holm=0.0011  tăng
đều Syn4                         n=10 d=   3.93 s=  2.23 t=  5.57 p=0.00035 holm=0.0024  tăng
đều Syn5                         n=10 d=  15.75 s=  7.79 t=  6.39 p=0.00013 holm=0.0011  tăng
đều Syn6                         n=10 d=  35.19 s= 24.07 t=  4.62 p=0.0012 holm=0.0075  tăng

## Syn1-Syn6, tương quan đều, lambda = 0.1
Syn1                             n=10 d= -17.03 s= 10.92 t= -4.93 p=0.00081 holm=0.0034  giảm
Syn2                             n=10 d= -19.98 s= 12.48 t= -5.06 p=0.00068 holm=0.0034  giảm
Syn3                             n=10 d=   0.86 s=  4.45 t=  0.61 p=0.56 holm=0.56  không có ý nghĩa
Syn4                             n=10 d=  -5.85 s=  4.36 t= -4.25 p=0.0022 holm=0.0065  giảm
Syn5                             n=10 d=  10.23 s=  8.53 t=  3.79 p=0.0043 holm=0.0085  tăng
Syn6                             n=10 d=  23.35 s=  6.75 t= 10.94 p=1.7e-06 holm=1e-05  tăng

## Syn1-Syn6, tương quan đều, lambda = 0.3
Syn1                             n=10 d=  -4.68 s= 13.86 t= -1.07 p=0.31 holm=0.63  không có ý nghĩa
Syn2                             n=10 d= -11.65 s= 10.28 t= -3.59 p=0.0059 holm=0.018  giảm
Syn3                             n=10 d=  16.94 s=  6.58 t=  8.15 p=1.9e-05 holm=0.00011  tăng
Syn4                             n=10 d=   0.53 s=  3.59 t=  0.47 p=0.65 holm=0.65  không có ý nghĩa
Syn5                             n=10 d=  20.57 s=  8.21 t=  7.92 p=2.4e-05 holm=0.00012  tăng
Syn6                             n=10 d=  33.18 s= 19.62 t=  5.35 p=0.00046 holm=0.0019  tăng

## Đặc trưng thực, t hiệu chỉnh (n_test/n_train = 0.5)
Ailerons__high Syn5              n=10 d=  -0.16 s=  6.45 t= -0.03 p=0.98 holm=1  không có ý nghĩa
Ailerons__high Syn6              n=10 d=   1.26 s=  9.40 t=  0.17 p=0.87 holm=1  không có ý nghĩa
Ailerons__low Syn5               n=10 d=  -1.16 s=  2.24 t= -0.67 p=0.52 holm=1  không có ý nghĩa
Ailerons__low Syn6               n=10 d=  -0.58 s=  3.64 t= -0.20 p=0.84 holm=1  không có ý nghĩa
Higgs__high Syn5                 n=10 d=  -0.58 s=  2.32 t= -0.32 p=0.76 holm=1  không có ý nghĩa
Higgs__high Syn6                 n=10 d=   0.22 s=  4.31 t=  0.07 p=0.95 holm=1  không có ý nghĩa
Higgs__low Syn5                  n=10 d=  -0.59 s=  0.33 t= -2.30 p=0.047 holm=0.85  không có ý nghĩa
Higgs__low Syn6                  n=10 d=   0.43 s=  3.77 t=  0.15 p=0.89 holm=1  không có ý nghĩa
elevators__high Syn5             n=10 d=   2.27 s=  4.62 t=  0.64 p=0.54 holm=1  không có ý nghĩa
elevators__high Syn6             n=10 d=   6.97 s=  7.96 t=  1.13 p=0.29 holm=1  không có ý nghĩa
elevators__low Syn5              n=10 d=  -1.83 s=  3.89 t= -0.61 p=0.56 holm=1  không có ý nghĩa
elevators__low Syn6              n=10 d=  -0.86 s=  4.10 t= -0.27 p=0.79 holm=1  không có ý nghĩa
house_16H__high Syn5             n=10 d=  -2.83 s=  1.94 t= -1.88 p=0.092 holm=1  không có ý nghĩa
house_16H__high Syn6             n=10 d=   0.01 s=  4.58 t=  0.00 p=1 holm=1  không có ý nghĩa
house_16H__low Syn5              n=10 d=   1.98 s=  7.35 t=  0.35 p=0.74 holm=1  không có ý nghĩa
house_16H__low Syn6              n=10 d=  -0.18 s=  2.55 t= -0.09 p=0.93 holm=1  không có ý nghĩa
house_sales__high Syn5           n=10 d=   6.73 s=  3.25 t=  2.67 p=0.026 holm=0.51  không có ý nghĩa
house_sales__high Syn6           n=10 d=   9.41 s=  5.02 t=  2.42 p=0.038 holm=0.73  không có ý nghĩa
superconduct__high Syn5          n=10 d=  13.48 s= 18.69 t=  0.93 p=0.38 holm=1  không có ý nghĩa
superconduct__high Syn6          n=10 d=  27.64 s=  8.95 t=  3.99 p=0.0032 holm=0.067  không có ý nghĩa
superconduct__low Syn5           n=10 d=  -2.65 s=  0.77 t= -4.43 p=0.0016 holm=0.036  giảm
superconduct__low Syn6           n=10 d=  -1.45 s=  3.77 t= -0.50 p=0.63 holm=1  không có ý nghĩa

## Trung bình theo bộ dữ liệu {'Ailerons': -0.16, 'Higgs': -0.13, 'elevators': 1.64, 'house_16H': -0.26, 'house_sales': 8.07, 'superconduct': 9.26}
Wilcoxon, 6 bộ: p = 0.438

## Bảng IV.4: khoảng tin cậy 95%, Shapiro-Wilk, Wilcoxon
Toeplitz Syn4    [ -5.75;  -0.88] shapiro=0.856 wilcoxon_holm=0.049
Toeplitz Syn5    [ -5.55;   5.74] shapiro=0.321 wilcoxon_holm=0.695
Toeplitz Syn6    [  4.32;  17.96] shapiro=0.490 wilcoxon_holm=0.078
khối Syn4        [ -0.67;  12.44] shapiro=0.448 wilcoxon_holm=0.193
khối Syn5        [ -0.24;   3.92] shapiro=0.396 wilcoxon_holm=0.193
khối Syn6        [  5.36;  11.34] shapiro=0.115 wilcoxon_holm=0.018
đều Syn4         [  2.33;   5.52] shapiro=0.576 wilcoxon_holm=0.018
đều Syn5         [ 10.18;  21.33] shapiro=0.123 wilcoxon_holm=0.018
đều Syn6         [ 17.98;  52.41] shapiro=0.083 wilcoxon_holm=0.018
```
