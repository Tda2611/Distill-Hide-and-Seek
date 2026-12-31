# Dữ liệu trực quan hóa cách chọn đặc trưng

## Lượt chạy bổ sung (31/12/2026)

`results/runs/viz_one_seed/`: Syn6, ρ = 0,9, λmax = 0,3, seed 100, 500 vòng, giáo viên 300 vòng, **chạy trên CPU của máy cá nhân**. Lượt này có mặt nạ theo mẫu của cả hai phương pháp. Nó thay cho các nhận định "không có" và "chưa chạy" ở những mục bên dưới.

F1 (%) khác lượt chính `val_rho09`, vì dữ liệu ρ = 0,9 và số ngẫu nhiên thay thế khác giữa các máy:

| | `viz_one_seed` | `val_rho09`, seed 100 |
|---|---|---|
| Hide&Seek | 53,26 | 44,35 |
| Distill Hide&Seek | 63,19 | 57,18 |

Chỉ dùng lượt này để minh họa cách chọn đặc trưng, không thay số trong bảng kết quả.

`make_cases_from_run.py` sinh `run_cases.json`, `run_sample_masks.csv` (100 mẫu đầu, mỗi phương pháp), `teacher_soft_labels.csv` (20 mẫu mỗi β) và `hinh_mat_na_theo_mau.png`. Quy tắc: mỗi trường hợp lấy mẫu có `sample_id` nhỏ nhất thỏa tiêu chí. Mặt nạ thuộc lượt rút thay thế cuối (trong 3 lượt).

Trên 10.000 mẫu:

| Trường hợp | Số mẫu thỏa |
|---|---|
| A. Distill khôi phục biến bị sót và F1 cao hơn | 3372 |
| B. Cả hai đúng hoàn toàn | 0 (Hide&Seek đúng hoàn toàn 0 mẫu, Distill 2375 mẫu) |
| C. Distill có F1 thấp hơn | 779 |
| D. Đúng một phương pháp chọn X11 | 172 (chỉ Distill: 123; chỉ Hide&Seek: 49) |

F1 của Distill cao hơn ở 3388 mẫu, bằng ở 5833 mẫu, thấp hơn ở 779 mẫu.

## Kết luận kiểm kê (trước lượt chạy bổ sung)

| Cần có | Tình trạng |
|---|---|
| Checkpoint (.pt, .pth, .ckpt) | Không có, ở cả thư mục và các tệp nén |
| Mặt nạ theo mẫu của Distill, dữ liệu tổng hợp | **Không có** |
| Mặt nạ theo mẫu của bản gốc, Syn6, ρ = 0,9, λmax = 0,3 | Có: mềm và nhị phân (seed 0, 1, 2); chỉ nhị phân (10 seed mô hình) |
| Đầu vào X của các mẫu đó | Không khôi phục được trên máy này (xem Giới hạn) |
| x_hat, z | Không lưu |
| Nhãn mềm của giáo viên, trọng số giáo viên | Không lưu |
| Chỉ số tổng hợp của thí nghiệm chính (`val_rho09`) | Có, gồm sai số giáo viên theo β |
| Đường cong huấn luyện của cả hai bản | Có: entropy chéo, mặt nạ trung bình, tỷ lệ mặt nạ > 0,5 mỗi 10 vòng. Không có F1 theo vòng |

Vì vậy **không có trường hợp A (Distill khôi phục được biến bị sót) và C (Distill kém hơn)**.
Muốn có, phải chạy `run_one_seed_with_masks.py`.

## Tệp

| Tệp | Nội dung | Loại dữ liệu |
|---|---|---|
| `sample_cases.json` | Các mẫu minh họa, chỉ của bản gốc; trường Distill để `null` | đã lưu |
| `sample_masks.csv` | 100 mẫu đầu của mỗi seed 0, 1, 2 (300 dòng); cột X để trống | đã lưu |
| `saved_mask_runs_summary.csv` | F1, tỷ lệ chọn X11 của ba lượt trên | tính từ dữ liệu đã lưu |
| `val_rho09_run_metrics.csv` | Chỉ số từng seed của fixed và distill tại ρ = 0,9 | đã lưu |
| `training_curves.csv` | Đường cong của `curve_equi` | đã lưu |
| `correlation_matrices.csv` | Tương quan dữ liệu gốc, hiệp phương sai đích và tương quan mẫu bổ sung theo β (Syn6, seed 100) | tái tạo từ cấu hình |
| `synthetic_samples.csv` | 20 mẫu bổ sung mỗi β và xác suất theo quy luật | tái tạo, chỉ để minh họa |
| `experiment_config.json` | Cấu hình, phiên bản mã | |
| `extract_visualization.py` | Sinh lại các tệp trên, không huấn luyện | |
| `run_one_seed_with_masks.py` | Chạy bổ sung tối thiểu (chưa chạy) | |

## Nguồn

- `results/archives/hs_reproduction_pkl.zip`, thư mục `improvement/v0/marginal`: mặt nạ mềm, mặt nạ nhị phân, tập đúng, nhãn, xác suất. Sinh bởi `utils/run_synthetic_tests.py`, 10.000 mẫu huấn luyện, 10.000 mẫu kiểm tra, 500 vòng; dữ liệu huấn luyện dùng `seed`, kiểm tra dùng `seed + 1`.
- `results/archives/hs_earlier_phase.zip`, `results_uncertainty_rho09_01/Syn6_masks.npz`: 10 seed mô hình, cùng dữ liệu (data_seed 96000).
- `results/runs/val_rho09/`: thí nghiệm chính (seed 100–109, `utils/synthetic_distill_all.py`).
- `results/archives/runs_for_figs.tar.gz`, `curve_equi/`: đường cong, seed 100–104, Syn5 và Syn6.

Ba nguồn đầu là **ba đợt chạy khác nhau**. Không so mặt nạ ở đây với F1 của `val_rho09` như thể cùng một mô hình.

## Cách tính

Ngưỡng 0,5. Trên từng mẫu: TPR = TP/(TP+FN), FDR = FP/(TP+FP) (bằng 0 nếu không chọn gì), F1 = 2TP/(2TP+FP+FN). Trong CSV và JSON, ba chỉ số này nằm trong khoảng 0–1.

## Quy tắc chọn mẫu

Cố định, không nhìn kết quả của Distill: xét seed theo thứ tự 0, 1, 2 và lấy mẫu có `sample_id` nhỏ nhất thỏa tiêu chí (ghi trong `selection_rule`). Số mẫu thỏa ở từng seed được ghi kèm để thấy mẫu đó phổ biến đến đâu. Không lượt lưu mặt nạ mềm nào có mẫu đúng hoàn toàn, nên trường hợp B lấy từ bộ 10 seed, chỉ có mặt nạ nhị phân.

## Giới hạn

1. Với ρ > 0, `numpy.random.multivariate_normal` có thể cho đầu vào khác nhau giữa các máy dù cùng seed. Đã kiểm: ρ = 0 tái tạo trùng 100%; ρ = 0,9 (seed 0) chỉ trùng khoảng 85–88% nhãn. Chạy `extract_visualization.py` trên đúng máy đã huấn luyện có thể điền được cột X: script chỉ điền khi nhãn và tập đúng trùng hoàn toàn.
2. Ba lượt có mặt nạ mềm dao động rất mạnh (F1 trung bình 12,9% đến 57,4%). Một mẫu đơn lẻ không đại diện cho phương pháp.
3. Đường cong `curve_equi` dùng dữ liệu khác `val_rho09` (chỉ số bộ dữ liệu khác nhau nên seed dữ liệu khác).

## Chạy bổ sung tối thiểu

Cần 1 cấu hình (Syn6, ρ = 0,9, λmax = 0,3, seed 100) với 2 mô hình (fixed, distill) và 1 giáo viên. Thời gian huấn luyện đã ghi ở `val_rho09` khoảng 0,7 giây mỗi mô hình; cả lượt gồm sinh dữ liệu và nạp thư viện ước chừng dưới 1–2 phút trên một GPU tương đương. Dung lượng đầu ra vài MB.

```bash
python results/report_visualization/run_one_seed_with_masks.py
```

Script gọi nguyên hàm `train_one` và `evaluate` của mã gốc, chỉ giữ thêm mạng giáo viên để lưu. Kết quả ghi vào `results/runs/viz_one_seed/` (không ghi đè). Sau khi chạy, đối chiếu `f1` với `f1_recorded_val_rho09` trong `report.json`. Đã chạy thử với 0 vòng huấn luyện để kiểm tra phần xuất tệp; **chưa chạy thật**.

Seed 100 được chọn vì là seed đầu tiên của thí nghiệm chính, không phải vì kết quả đẹp. Muốn có đủ cả bốn trường hợp A–D thì chọn mẫu theo quy tắc cố định sau khi chạy.
