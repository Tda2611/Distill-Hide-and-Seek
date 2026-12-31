# Prompt dịch bài báo (dán nguyên phần dưới cho Claude, kèm tệp PDF gốc)

---

Hãy dịch **toàn bộ** bài báo đính kèm sang tiếng Việt và tạo một dự án LaTeX hoàn chỉnh để tôi tải lên Overleaf.

**Bài báo:** Ellinson, Afshar, Cripps, *Hide&Seek: Learning to Explain in an End-to-End Differentiable Network*, ICML 2026, arXiv:2608.16689v1 (27 trang). Nếu tôi chưa đính kèm PDF, tải tại https://arxiv.org/pdf/2608.16689v1. Nếu không đọc được toàn văn, hãy nói ngay và dừng, **không dịch theo trí nhớ**.

**Hình đã chuẩn bị sẵn:** thư mục `docs/dich_bai_bao/hinh/` của https://github.com/Tda2611/Distill-Hide-and-Seek (tệp PDF vector, nhãn đã là tiếng Việt). Tôi sẽ tự tải thư mục này lên Overleaf; trong mã LaTeX gọi `translation/hinh/<tên tệp>` (đường dẫn tính từ gốc dự án).

## 1. Trung thành tuyệt đối

- Dịch đủ mọi câu: tiêu đề, tóm tắt, thân bài, chú thích cuối trang, chú thích hình và bảng, tiêu đề cột, lời cảm ơn, đóng góp tác giả, tuyên bố tác động, toàn bộ Phụ lục A–F.
- Không tóm tắt, không lược, không gộp câu làm mất ý, không thêm giải thích của người dịch.
- Giữ nguyên mọi con số, công thức, ký hiệu, chỉ số trên và dưới, phần in đậm và in nghiêng, dấu ✓ và ×.
- Nếu bản gốc có chỗ nghi là sai, vẫn giữ đúng như bản gốc. Liệt kê chỗ đó trong câu trả lời, không sửa trong bản dịch.
- Số thập phân giữ dấu chấm như bản gốc để khớp với hình.
- Danh mục tài liệu tham khảo giữ nguyên tiếng Anh, đúng thứ tự; chỉ đổi tiêu đề thành "Tài liệu tham khảo".
- Giữ nguyên tên tác giả, tên đơn vị, tên mô hình và thư viện (Hide&Seek, INVASE, REAL-x, L2X, LIME, SHAP), tên biến, tên gen, đường dẫn.

## 2. Thuật ngữ (dùng nhất quán; lần đầu ghi tiếng Anh trong ngoặc)

| Tiếng Anh | Tiếng Việt |
|---|---|
| instance-wise feature selection (IWFS) | lựa chọn đặc trưng theo từng mẫu |
| selector / predictor | bộ chọn / bộ dự đoán |
| information leakage | rò rỉ thông tin |
| switch feature | đặc trưng chuyển mạch |
| ablation | loại bỏ đặc trưng (ablation) |
| mask | mặt nạ |
| end-to-end differentiable | khả vi đầu-cuối |
| parsimony | tính tiết giảm |
| parsimony-weight annealing | tăng dần trọng số tiết giảm (annealing) |
| replacement value | giá trị thay thế |
| marginal / conditional distribution | phân phối biên / phân phối có điều kiện |
| ill-posed proxy | hàm thay thế đặt không chỉnh |
| knockoff | giữ nguyên "knockoff" |

## 3. Bố cục

- Khổ US Letter. Thân bài hai cột, lề trái khoảng 55 pt, mỗi cột 234 pt, khoảng cách cột 18 pt, chữ Times 10 pt, chú thích 9 pt. **Phụ lục một cột**, như bản gốc.
- Ưu tiên lớp và kiểu của ICML 2026 (`icml2026.sty`, lấy từ trang icml.cc). Nếu không có thì tự dựng bằng `article` cho giống.
- Đầu mỗi trang (từ trang 2) là tên bài đã dịch, số trang ở giữa chân trang, trang 1 có khối đơn vị và thông tin hội nghị ở chân cột trái.
- Dưới thông tin hội nghị ở trang 1, thêm một dòng nhỏ: "Bản dịch tiếng Việt phục vụ học phần; bản gốc: arXiv:2608.16689v1." Đây là nội dung duy nhất được thêm.
- Giữ đúng số mục, số công thức (1)–(33), Bảng 1–16, Hình 1–12, Định lý A.1, Hệ quả A.2.
- Biên dịch được bằng pdfLaTeX (`\usepackage[T5]{fontenc}`, `\usepackage[vietnamese]{babel}`) hoặc XeLaTeX; ghi rõ trong README nên chọn trình nào.

**Vị trí theo trang gốc** (cố giữ mỗi phần tử ở đúng trang, đúng cột):

| Trang | Nội dung |
|---|---|
| 1 | Tiêu đề, tác giả, Tóm tắt, mục 1 |
| 2 | Bảng 1, công trình liên quan, rò rỉ thông tin, đóng góp (1) |
| 3 | Hình 1, đóng góp (2)–(4), mục 2, CT (1)–(3) |
| 4 | CT (4)–(9), mục 2.1, mục 3 |
| 5 | Hình 2, CT (10)–(12), mục 3.1, 4, 4.1 |
| 6 | Bảng 2, mục 4.2, Bảng 3 |
| 7 | Hình 3 (cột trái), Hình 4 (cột phải), mục 4.3, 4.4 |
| 8 | Bảng 4, Bảng 5, Hình 5 (cột phải), mục 4.5, 4.6 |
| 9 | Bảng 6, mục 5, lời cảm ơn, đóng góp tác giả, tuyên bố tác động |
| 10–11 | Phần cuối tuyên bố tác động, tài liệu tham khảo |
| 12–14 | Phụ lục A, Định lý A.1, chứng minh, Hệ quả A.2, A.1 |
| 15–16 | A.2, Hình 6, A.3, A.4, Bảng 7 |
| 17 | Phụ lục B |
| 18 | Phụ lục C, Hình 7 |
| 19 | Phụ lục D, Hình 8 |
| 20–21 | Hình 9, D.3, Hình 10 |
| 22 | Bảng 8, 9, 10 |
| 23–24 | D.7, Bảng 11, Hình 11 |
| 25 | Phụ lục E, Bảng 12, 13 |
| 26 | E.3, Bảng 14, phụ lục F |
| 27 | Hình 12, Bảng 15, 16 |

Tiếng Việt dài hơn tiếng Anh. Khi tràn trang, được giảm giãn dòng nhẹ hoặc chữ xuống 9,5 pt; **không được cắt nội dung**. Trang nào không giữ được thì ghi vào báo cáo.

## 4. Hình và bảng

- Bảng gõ lại bằng LaTeX, không chụp ảnh.
- Hình 1: `translation/hinh/hinh01.png` (ảnh kiến trúc của tôi, nhãn "Mạng tạo mặt nạ", "Mạng dự đoán"), rộng hết trang. Không vẽ lại. (`hinh01_goc_tham_khao.pdf` là bản gốc để tham khảo.) Trong chú thích, gọi Hide là mạng tạo mặt nạ và Seek là mạng dự đoán cho khớp hình.
- Hình 2–5, 8, 9, 11, 12: `hinh02.pdf` … `hinh12.pdf` tương ứng.
- Hình 6: (a) là bảng gõ bằng LaTeX, (b) là `hinh06b.pdf`.
- Hình 7: `hinh07a.pdf`, `hinh07b.pdf`, `hinh07c.pdf`, hai hình trên, một hình dưới.
- Hình 10: `hinh10a.pdf`, `hinh10b.pdf`, `hinh10c.pdf`, hai hình trên, một hình dưới.
- Nhãn (a), (b), (c) dưới các hình con và toàn bộ chú thích hình do bạn dịch.

## 5. Cách làm và sản phẩm

**Bản dịch là một phần của báo cáo đã có trên Overleaf, không phải dự án mới.** Cấu trúc hiện tại:

```
anh/  chapters/chapter01 … chapter05/  config/  frontmatter/  translation/
hs-phuluc.tex  logo_uet.pdf  main.tex  thamkhao.bib  (và hai ảnh .png)
```

- Mọi tệp của bản dịch nằm trong `translation/`. Không sửa `chapters/`, `config/`, `frontmatter/`, `thamkhao.bib`.
- Trước khi viết, hãy yêu cầu tôi dán `main.tex` và các tệp đang có trong `translation/` và `config/`. Nếu `translation/` đã có nội dung, nói rõ tệp nào sẽ bị thay.
- Bố cục hai cột của bài gốc khác báo cáo, nên bản dịch là **tài liệu biên dịch riêng**: `translation/ban_dich_main.tex`, gọi `translation/sections/…`, `translation/appendix/…`, `translation/tables/…`, `translation/references.tex`. Đường dẫn trong `\input` và `\includegraphics` tính từ gốc dự án.
- Trên Overleaf tôi sẽ đặt tệp đó làm Main document, tải PDF về, đưa lên thành `translation/ban_dich.pdf`, rồi đổi Main document lại `main.tex`.
- Đưa cho tôi đoạn mã ngắn để chèn bản dịch vào `main.tex` của báo cáo (một PDF duy nhất): dùng `pdfpages`, `\includepdf[pages=-, addtotoc={…}, pagecommand={\thispagestyle{plain}}]{translation/ban_dich.pdf}`, có mục trong mục lục. Số trang khi chèn là số của báo cáo, nên bản dịch không được in số trang chồng lên; chỉ rõ công tắc tắt số trang trong `ban_dich_main.tex`.
- Bài dài: làm lần lượt theo trang 1–9, 10–16, 17–27. Xuất **đầy đủ** nội dung tệp, không viết "tương tự", "phần còn lại giữ nguyên" hay dấu ba chấm thay cho văn bản.
- Nếu tạo được tệp, đóng gói thành zip.
- Cuối cùng, đối chiếu từng trang với bản gốc và báo cáo: số công thức, bảng, hình đã đủ chưa; trang nào lệch vị trí; chỗ nghi sai trong bản gốc; đã biên dịch thử được chưa (nếu chưa thì nói rõ).
