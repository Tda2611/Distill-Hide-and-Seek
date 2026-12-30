# Distill Hide&Seek

**Cải tiến Hide&Seek bằng chưng cất tri thức khi các đặc trưng tương quan cao.**

Tái lập và cải tiến **Hide&Seek**, phương pháp instance-wise feature selection (lựa chọn đặc trưng theo từng mẫu).
Đồ án môn Khai phá dữ liệu, VNU-UET, Nhóm 12.

> Kho mã này phát triển từ [mã nguồn của các tác giả](https://github.com/talellinson/hide-and-seek-icml2026).
> Mô hình Hide&Seek và các thí nghiệm gốc thuộc về Ellinson, Afshar và Cripps.
> Bài báo: [Hide&Seek: Learning to Explain in an End-to-End Differentiable Network](https://arxiv.org/abs/2608.16689) (ICML 2026).

## Nội dung

Khi các đặc trưng tương quan mạnh, selector (bộ lựa chọn) khó phân biệt biến nào thật sự sinh ra nhãn.
Nhóm thử knowledge distillation (chưng cất tri thức): sinh thêm mẫu ít tương quan hơn, cho teacher (mô hình giáo viên)
gán soft label (nhãn mềm), rồi huấn luyện Hide&Seek trên cả mẫu gốc và mẫu bổ sung. Kiến trúc Hide&Seek giữ nguyên.

![Kiến trúc Distill Hide&Seek](figures/kien_truc_distill_hide_seek.png)

## Kết quả

F1 chọn đặc trưng (%) tại ρ = 0,9, λ = 0,3, trung bình 10 lần chạy. Mỗi ô là `bản gốc → chưng cất`.
Chữ đậm là chênh lệch có ý nghĩa thống kê (paired t-test, tức kiểm định t bắt cặp, hiệu chỉnh Holm, α = 0,05).

| Tương quan | Syn4 | Syn5 | Syn6 |
|---|---|---|---|
| Đều | **68,8 → 72,7** | **43,5 → 59,2** | **28,8 → 64,0** |
| Khối | 77,5 → 83,4 | 77,0 → 78,9 | **73,7 → 82,0** |
| Toeplitz | 87,0 → 83,7 | 74,2 → 74,3 | **65,2 → 76,4** |

**Giới hạn cần biết:**

- Lợi ích phụ thuộc λ. Trong đợt chạy Syn1–Syn6 (tương quan đều) với λ = 0,1, chưng cất tăng trên Syn5, Syn6 nhưng **giảm** trên Syn1, Syn2, Syn4.
- Trên 22 cấu hình dùng đặc trưng thực với nhãn tổng hợp, chưa cấu hình nào tăng có ý nghĩa và 1 cấu hình giảm (kiểm định t hiệu chỉnh Nadeau–Bengio).
- λ chưa được chọn riêng cho từng phương pháp trên tập xác thực.

Tính lại toàn bộ kiểm định từ kết quả đã lưu:

```bash
python analysis/kiem_dinh_t.py
```

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `hide_and_seek/` | Mô hình Hide&Seek (của tác giả) |
| `utils/` | Script huấn luyện: thí nghiệm của tác giả và phần mở rộng của nhóm |
| `experiments/` | Notebook và hình của tác giả |
| `analysis/` | Script kiểm định, vẽ hình và tạo báo cáo |
| `results/runs/` | Cấu hình và kết quả từng lần chạy (`config.json`, `metrics.jsonl`, `summary.txt`) |
| `results/archives/` | Kết quả đóng gói của các đợt chạy |
| `figures/` | Hình dùng trong báo cáo và slide |
| `docs/` | Báo cáo |
| `packages/` | Mã bên thứ ba cho các phương pháp đối chứng |
| `environments/` | Môi trường conda của tác giả |

## Cài đặt

```bash
git clone https://github.com/Tda2611/Hide-Seek.git Distill-Hide-and-Seek
cd Distill-Hide-and-Seek
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Huấn luyện cần GPU để chạy trong thời gian hợp lý.

## Chạy thí nghiệm

Tái lập trên dữ liệu tổng hợp (mã của tác giả):

```bash
python utils/run_synthetic_tests.py --syn-idx 6
```

Bản gốc và bản chưng cất trên tương quan đều (`--cov-structure block` hoặc `toeplitz` cho hai cấu trúc còn lại):

```bash
python utils/synthetic_distill_all.py \
  --datasets Syn4 Syn5 Syn6 --methods fixed distill \
  --seeds 100 101 102 103 104 105 106 107 108 109 \
  --lmbda 0.3 --output results/runs/my_run
```

Đặc trưng thực với nhãn tổng hợp (tạo dữ liệu trước):

```bash
python utils/prepare_real_x.py --out utils/real_x_data.npz
python utils/real_x_pilot.py --data utils/real_x_data.npz --lmbda 0.3
```

## Trích dẫn

```bibtex
@inproceedings{ellinson2026hideandseek,
  title     = {Hide\&Seek: Learning to Explain in an End-to-End Differentiable Network},
  author    = {Ellinson, Tal and Mohasel Afshar, Hadi and Cripps, Sally},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  year      = {2026}
}
```

## Mã bên thứ ba

`packages/` chứa bản đã chỉnh sửa của INVASE, REAL-x, L2X, LIME và knockoffs; bản quyền và giấy phép thuộc dự án gốc của từng gói.
SHAP, XGBoost và scikit-learn được cài từ PyPI.
