# Việc cần sửa trong báo cáo Hide&Seek (bản `Hide_Seek (6).pdf`)

Cách làm:
1. Làm mục K và J; mục I là chi tiết của J1, J2; mục L là nội dung soạn sẵn để chèn.
2. Không tự điền số liệu. Chỗ ghi "kiểm lại" thì mở nguồn trước.
3. Giữ nguyên Hình 1, 5, 10.
4. Toàn bộ báo cáo bằng tiếng Việt; thuật ngữ viết tiếng Anh kèm tiếng Việt trong ngoặc.
5. Xong mục nào ghi vào dòng **Codex:** của mục đó.

---

## L. Nội dung soạn sẵn cho phần còn lại của K và J (chèn vào báo cáo)

Đánh số bảng, hình, thuật toán theo LaTeX. Đoạn nào ghi "kiểm lại" thì mở nguồn trước khi chèn.

### L1. Thuật toán (cho K3, đặt sau mục 2.7.4)

**Thuật toán 1. Huấn luyện Hide&Seek** (theo `hide_and_seek/model.py`, hàm `train_nn`)

Đầu vào: tập huấn luyện {(x_i, y_i)}, i = 1..n; số vòng T; mức phạt tối đa λmax; số mũ q = 2; tốc độ học 0,001.
Đầu ra: tham số α (bộ chọn), β (bộ dự đoán).

1. Khởi tạo α, β theo giá trị khởi tạo cho trước.
2. Với t = 0, 1, ..., T − 1:
3. &nbsp;&nbsp;Tạo x̂: với từng đặc trưng j, lấy mẫu độc lập (có hoàn lại) từ các giá trị của đặc trưng j trên tập huấn luyện.
4. &nbsp;&nbsp;m = f_α(x); z = m ⊙ x + (1 − m) ⊙ x̂; ŷ = g_β(z).
5. &nbsp;&nbsp;λ_t = λmax (t/T)^q.
6. &nbsp;&nbsp;L = entropi chéo(ŷ, y) + λ_t · trung bình(m).
7. &nbsp;&nbsp;Cập nhật α, β bằng Adam trên toàn bộ tập huấn luyện (không chia lô).
8. Trả về α, β.

**Thuật toán 2. Suy luận cho một mẫu** (hàm `pred_nn`)

Đầu vào: mẫu x; tập huấn luyện; ngưỡng τ = 0,5. Đầu ra: tập biến giải thích S, lớp dự đoán.

1. m = f_α(x).
2. S = {j : m_j > τ}.
3. Lấy x̂ từ phân phối biên của tập huấn luyện.
4. ŷ = g_β(m ⊙ x + (1 − m) ⊙ x̂); lớp dự đoán = chỉ số có xác suất lớn nhất.

### L2. Dữ liệu của bài báo (cho K3, mục mới trong Chương II)

Đã đọc trong bản PMLR, Mục 4 và các Phụ lục.

Dữ liệu tổng hợp: X1..X11 độc lập, Xj ~ N(0, 1); P(Y = 1 | U) = 1 / (1 + e^U); 10.000 mẫu huấn luyện, 10.000 mẫu kiểm tra.

| Bộ | U | Biến đúng |
|---|---|---|
| Syn1 | X1·X2 | X1, X2 |
| Syn2 | X3² + X4² + X5² + X6² − 4 | X3–X6 |
| Syn3 | −10 sin(0,2·X7) + \|X8\| + X9 + e^(−X10) − 2,4 | X7–X10 |
| Syn4 | X11 < 0: theo Syn1, ngược lại Syn2 | biến của nhánh và X11 |
| Syn5 | X11 < 0: theo Syn1, ngược lại Syn3 | biến của nhánh và X11 |
| Syn6 | X11 < 0: theo Syn2, ngược lại Syn3 | biến của nhánh và X11 |

Dữ liệu thực: Credit Default (30.000 bản ghi, 23 đặc trưng); MNIST chữ số 3 và 8 (11.172 huấn luyện, 1.397 kiểm tra, 784 điểm ảnh); ung thư vú TCGA (572 mẫu, 100 gen chọn từ 17.814, bốn phân nhóm, 100 mẫu kiểm tra); California Housing (phụ lục bài báo: nhãn tổng hợp, chuyển mạch theo kinh độ; 12.828 / 1.604 / 1.604).

### L3. Bảng dữ liệu và địa chỉ (cho K4, Chương III)

| Dữ liệu | Địa chỉ công bố | Số bản ghi | Số đặc trưng | Dùng ở |
|---|---|---|---|---|
| Credit Default | https://archive.ics.uci.edu/dataset/350 (DOI 10.24432/C55S3H) | 30.000 | 23 | 3.5 |
| MNIST | https://www.openml.org/d/554 | 70.000 (chữ số 3, 8: 13.966) | 784 | 3.6 |
| TCGA BRCA | tệp `experiments/tests_tcga/brca_small.csv` trong mã tác giả | 572 | 100 | 4.4.5 |
| California Housing | https://scikit-learn.org/stable/datasets/real_world.html ; tệp `experiments/tests_california/df.csv` | 20.640 | 8 | 4.4.5 |
| superconduct | https://www.openml.org/d/43174 | 21.263 | 81 | 4.4.4 |
| house_16H | https://www.openml.org/d/574 | 22.784 | 16 | 4.4.4 |
| house_sales | https://www.openml.org/d/42079 | 21.613 | 19 (kiểm lại) | 4.4.4 |
| Ailerons | https://www.openml.org/d/296 | 13.750 | 40 | 4.4.4 |
| elevators | https://www.openml.org/d/216 | 16.599 | 18 | 4.4.4 |
| Higgs | https://www.openml.org/d/4532 | 98.050 | 28 | 4.4.4 |

Sáu bộ OpenML: số cột trên OpenML trừ cột mục tiêu; mỗi bộ chỉ dùng hai nhóm 11 cột (`utils/prepare_real_x.py`), mỗi lần chạy 8.000 mẫu huấn luyện và 4.000 mẫu xác thực.

Câu đặt đầu Chương III: "Mã nguồn viết bằng Python, dùng thư viện PyTorch, công bố tại https://github.com/Tda2611/Distill-Hide-and-Seek."

### L4. Bảng kịch bản (cho K4)

| Kịch bản | So với tác giả | Mục |
|---|---|---|
| Lựa chọn đặc trưng trên Syn1–Syn6, so với phương pháp đối chứng | Giống; nhóm thêm xét độ biến thiên giữa các seed | 3.3 |
| Tỷ lệ chọn biến chuyển mạch X11 | Giống; nhóm lặp 21 seed khi đối chiếu Bảng 7 | 3.4 |
| Credit Default, nhãn mô phỏng và nhãn thật | Giống | 3.5 |
| MNIST chữ số 3 và 8 | Giống | 3.6 |
| Tương quan đều ρ từ 0 đến 0,9 | Giống thiết lập; nhóm báo cáo riêng từng bộ | 4.2 |
| Dữ liệu hỗn hợp, cấu trúc khối và Toeplitz | Khác (nhóm đề xuất) | 4.3 |
| Chưng cất tri thức, kiểm định thống kê | Khác (nhóm đề xuất) | 4.4 |
| Đặc trưng thực với nhãn tổng hợp | Khác | 4.4.4 |
| California Housing, TCGA | Dùng dữ liệu của tác giả; thêm chưng cất hoặc đo độ ổn định | 4.4.5 |
| Phân nhóm ung thư vú (Mục 4.6 của bài báo) | Không tái lập | – |

### L5. VIBMask (cho J1, I2)

Tài liệu tham khảo mới (đã mở trang IJCAI): Lu Sun, Jun Sakuma. Learning Local Feature Masks with Variational Information Bottleneck. Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, pages 4867–4875, 2026. https://doi.org/10.24963/ijcai.2026/542

Câu cho mục 4.1.2: "VIBMask [số mới] là phương pháp lựa chọn đặc trưng theo từng mẫu dựa trên nút thắt thông tin biến phân, dùng nhiều bộ chọn để tạo mặt nạ. Nhóm huấn luyện VIBMask và Hide&Seek trên cùng dữ liệu. Trong cùng đợt chạy, Hide&Seek đạt F1 97,0% còn VIBMask đạt 83,4%, thấp hơn 13,6 điểm phần trăm (Hình 6b)."

Câu về cấu hình và chú thích Hình 6: xem L8.

### L6. Bảng thuật ngữ (cho J12), xếp theo quy ước "tiếng Anh (tiếng Việt)"

- VIBMask: phương pháp lựa chọn đặc trưng theo từng mẫu dựa trên nút thắt thông tin biến phân.
- CDY: nhãn vỡ nợ thực tế của bộ Credit Default.
- CRISP-DM (quy trình chuẩn liên ngành cho khai phá dữ liệu).
- Jaccard index (chỉ số Jaccard): tỷ số giữa phần giao và phần hợp của hai tập.

### L7. Rà hình thức toàn báo cáo (làm sau cùng, trên PDF đã biên dịch)

1. Biên dịch không còn `??` và cảnh báo tham chiếu thiếu; mục lục, danh mục hình, bảng cập nhật đúng số trang.
2. Mọi hình, bảng, thuật toán đều được nhắc trong lời văn (J3).
3. Mọi công thức đứng riêng có số ở lề phải (K5).
4. Căn đều hai lề, không có trang chỉ một vài dòng lẻ (J11), bảng không bị cắt qua trang.
5. Chữ trong bảng, hình bằng tiếng Việt (trừ Hình 5, nhóm giữ); thuật ngữ tiếng Anh có tiếng Việt trong ngoặc.
6. Tài liệu tham khảo: mục nào cũng được trích dẫn, đánh số liên tục sau khi thêm VIBMask.
7. Số liệu trong Tóm tắt, Chương VI khớp với bảng.

Codex:

### L8. Hình 6: đã kiểm log (thay cho J2, I1 và câu cấu hình ở L5)

Hình 6b, nguồn `results/archives/hs_earlier_phase.zip`, thư mục `results_vibmask_validation_01` (config.json, metrics.jsonl). Trung bình 3 seed (0, 1, 2), ρ = 0, tập xác thực, 10.000 mẫu huấn luyện và 10.000 mẫu xác thực, Hide&Seek λ = 0,3 và 500 vòng.

| Bộ | Hide&Seek F1 (%) | VIBMask F1 (%) |
|---|---|---|
| Syn4 | 97,19 | 93,00 |
| Syn5 | 97,00 | 83,40 |
| Syn6 | 94,02 | 85,55 |

Chú thích Hình 6b: "So sánh thăm dò trên Syn5, ρ = 0; F1 trung bình của 3 seed trên tập xác thực. Hide&Seek dùng λ = 0,3; VIBMask dùng cấu hình gốc của tác giả."

Câu ở mục 4.1.2: "Cấu hình VIBMask của tác giả chưa được thiết kế cho dữ liệu này. Nhóm thử thêm nhân hai trọng số β và γ với 0,3 và 3; F1 trên Syn5 đạt 84,81% và 61,11%, vẫn thấp hơn Hide&Seek. Đây là phép thử thăm dò." KHÔNG viết "chưa dò lại", vì đã có hai lượt đổi trọng số.

Nên nêu cả Syn4 và Syn6 (bảng trên), vì Syn5 là bộ có chênh lệch lớn nhất.

Hình 6a: không gói kết quả nào trong `results/archives` chứa log của phép trung bình mặt nạ. Chú thích: "Thử trung bình mặt nạ trên Syn6; không còn lưu đầy đủ cấu hình của lần chạy dùng trong hình." Không lấy ρ, λ, số lần chạy từ thí nghiệm khác.

Codex:

---

## K. Đối chiếu yêu cầu của thầy (slide Hình thức / Nội dung): làm cùng mục J

Bản dịch bài báo: làm sau, chưa nằm trong đợt này.

### K1. Công bố khoa học của tác giả (mục 1.2): còn thiếu

Thầy yêu cầu trình bày công bố của cả 3 tác giả trên DBLP, Scopus, Google Scholar. Báo cáo mới nêu 1–2 bài mỗi người. Thêm cho mỗi tác giả một bảng: Năm | Công trình | Nơi công bố, kèm link hồ sơ.

**Số liệu chính thức, nhóm tự xem và gửi ảnh ngày 30/12/2026. Đưa bảng này vào mục 1.2, ghi rõ ngày xem.** Không dùng số OpenAlex.

| Tác giả | DBLP (bản ghi) | Scopus (tài liệu) | Google Scholar: trích dẫn / h / i10 | Đơn vị ghi trên hồ sơ Scholar |
|---|---|---|---|---|
| Tal Ellinson | 1 | 1 | 0 / chưa thấy / chưa thấy | University of Technology Sydney |
| Hadi Mohasel Afshar | 8 | 7 | 296 / 8 / 7 | University of Sydney |
| Sally Cripps | 25 | 33 + 16 + 2 + 1 (bốn hồ sơ tách rời) | 2923 / 24 / 38 | University of Technology Sydney |

- Scopus của Cripps: bốn hồ sơ (Sally Ann Cripps, The University of Sydney, 33, gồm các tên Wood, Sally; Cripps, S.; Sally Cripps, University of Technology Sydney, 16; hai hồ sơ UTS 2 và 1). Ghi từng hồ sơ, KHÔNG cộng tổng vì chưa kiểm tra trùng. Đơn vị hiện tại: University of Technology Sydney (ghi "giáo sư tại UTS", không ghi chức danh quản lý).
- Cripps còn công bố dưới tên Sally Wood, nên số DBLP theo tên Cripps không đầy đủ.
- Đơn vị của Afshar trên Scholar khác với bài báo (UTS): ghi theo bài báo, đây chỉ là thông tin hồ sơ.
- Hồ sơ Scholar của Afshar: https://scholar.google.com/citations?user=nwBe2UcAAAAJ . URL Scholar của Ellinson, Cripps: nhóm dán vào, không tự đoán.

Công trình được trích dẫn nhiều nhất trên Scholar (số trích dẫn ngày 30/12/2026):
- Afshar: Reflection, refraction, and Hamiltonian Monte Carlo (NeurIPS 2015, 105); Multilingual semantic parsing and code-switching (CoNLL 2017, 58); Active learning for deep semantic parsing (ACL 2018, 40); Multi-lingual semantic parser based on transferred learning (bằng sáng chế Mỹ 10,460,036, 2019, 27); Closed-form Gibbs sampling... (AAAI 2016, 19).
- Cripps: Forecasting for COVID-19 has failed (International Journal of Forecasting 2022, 632); Risk-sensitive planning for conserving coral reefs under rapid climate change (Conservation Letters 2018, 328); Reporting requirements, targets, and quotas for women in leadership (The Leadership Quarterly 2016, 231); The differential impact of major life events on cognitive and affective wellbeing (SSM - Population Health 2020, 196); Bayesian mixture of splines for spatially adaptive nonparametric regression (Biometrika 2002, 123); Variable selection and function estimation in additive nonparametric regression using a data-based prior (JASA 1999, 122).

Danh sách DBLP dưới đây:

Ellinson:
- 2026 | Hide&Seek: Learning to Explain in an End-to-End Differentiable Network | ICML

Afshar (DBLP, đủ 8 mục; tệp RDF https://dblp.org/pid/132/9130.rdf do nhóm tải, dữ liệu cập nhật 30/10/2026). Dùng danh sách này thay cho số OpenAlex. Tệp chỉ có mã bản ghi, tên bài được ghép theo mã và đồng tác giả: mở trang DBLP để đối chiếu trước khi đưa vào.
- Hide&Seek | CoRR 2026 (journals/corr/abs-2608-16689)
- Optimal Particle-based Approximation of Discrete Distributions (OPAD) | CoRR 2024 (abs-2412-00545)
- Fixed-Distance Hamiltonian Monte Carlo | NeurIPS 2022 (AfsharC22)
- Non-Volume Preserving Hamiltonian Monte Carlo and No-U-Turn Samplers | AISTATS 2021 (AfsharOC21)
- Closed-Form Gibbs Sampling for Graphical Models with Algebraic Constraints | AAAI 2016 (AfsharSW16)
- Linear-Time Gibbs Sampling in Piecewise Graphical Models | AAAI 2015 (AfsharSA15)
- Reflection, Refraction, and Hamiltonian Monte Carlo | NeurIPS 2015 (AfsharD15)
- On Nicod's Condition, Rules of Induction and the Raven Paradox | CoRR 2013 (AfsharS13)

Ellinson trên Google Scholar (nhóm xem ngày 30/12/2026): nghiên cứu sinh (PhD Candidate), University of Technology Sydney; hướng nghiên cứu: causal discovery, explainable AI, feature importance, education policy (dịch sang tiếng Việt theo A6); 1 công trình (Hide&Seek, ICML 2026), 0 trích dẫn. Mục 1.2.1 đang ghi "chưa xác định được hồ sơ Scopus hoặc Google Scholar cá nhân": câu này sai, đã có cả hai hồ sơ; sửa theo bảng trên. Với cả ba tác giả, thay link tìm kiếm bằng link hồ sơ khi có URL.

Cripps (DBLP, tệp xuất RIS do nhóm tải: 25 bản ghi từ 2017 đến 2026; 21 công trình khác tên sau khi gộp bản CoRR trùng). Đưa vào báo cáo bảng tiêu biểu 8–10 bài, ghi tổng số bản ghi.

- 2026 | Hide&Seek: Learning to Explain in an End-to-End Differentiable Network | CoRR
- 2025 | Plug-and-Play Model-Agnostic Counterfactual Policy Synthesis for Deep Reinforcement Learning-Based Recommendation | IEEE Trans. Neural Networks Learn. Syst
- 2025 | Covariate Dependent Mixture of Bayesian Networks | CoRR
- 2024 | Optimal Particle-based Approximation of Discrete Distributions (OPAD) | CoRR
- 2023 | Distilled Reverse Attention Network for Open-world Compositional Zero-Shot Learning | CoRR
- 2022 | AdaptSPEC-X: Covariate-Dependent Spectral Modeling of Multiple Nonstationary Time Series | J. Comput. Graph. Stat
- 2022 | Remaining useful life prediction: A multiple product partition approach | Commun. Stat. Simul. Comput
- 2022 | Fixed-Distance Hamiltonian Monte Carlo | NeurIPS
- 2021 | Precipitation reconstruction from climate-sensitive lithologies using Bayesian machine learning | Environ. Model. Softw
- 2021 | Non-Volume Preserving Hamiltonian Monte Carlo and No-U-TurnSamplers | AISTATS
- 2020 | Bayesreef: A Bayesian inference framework for modelling reef growth in response to environmental change and biological dynamics | Environ. Model. Softw
- 2019 | Bayeslands: A Bayesian inference approach for parameter uncertainty quantification in Badlands | Comput. Geosci
- 2019 | Langevin-gradient parallel tempering for Bayesian neural learning | Neurocomputing
- 2019 | Structured Variational Inference in Continuous Cox Process Models | NeurIPS
- 2019 | Bayesian Nonparametric Adaptive Spectral Density Estimation for Financial Time Series | CoRR
- 2018 | Coevolutionary multi-task learning for feature-based modular pattern classification | Neurocomputing
- 2018 | Applying machine learning to criminology: semi-parametric spatial-demographic Bayesian regression | Secur. Informatics
- 2018 | Bayesian Multi-task Learning for Dynamic Time Series Prediction | IJCNN
- 2018 | Multi-core parallel tempering Bayeslands for basin and landscape evolution | CoRR
- 2018 | Efficiency and robustness in Monte Carlo sampling of 3-D geophysical inversions with Obsidian v0.1.2: Setting up for success | CoRR
- 2017 | Bayesian Neural Learning via Langevin Dynamics for Chaotic Time Series Prediction | ICONIP

Codex:

### K2. Số trích dẫn và bài báo trích dẫn Hide&Seek (mục 1.1 và 5.2)

Đã xác minh trên Google Scholar (nhóm xem ngày 30/12/2026): bài có 0 trích dẫn.

- Mục 1.1, thay đoạn "Lượt trích dẫn trên Google Scholar": "Tính đến ngày 30/12/2026, Google Scholar chưa ghi nhận lượt trích dẫn nào cho bài báo."
- Mục 5.2, thêm: "Công trình trích dẫn Hide&Seek. Tính đến ngày 30/12/2026, Google Scholar chưa ghi nhận công trình nào trích dẫn bài báo, nên nhóm chỉ phân tích các công trình cùng chủ đề."

Codex:

### K3. Phân tích bài báo (Chương II): thiếu thuật toán và dữ liệu

- Thêm mã giả cho huấn luyện và suy luận (dựa trên II.8–II.14 và `hide_and_seek/`).
- Thêm mục mô tả dữ liệu của bài báo: công thức Syn1–Syn6, số đặc trưng, số mẫu, địa chỉ công bố của Credit Default, MNIST, dữ liệu gen ung thư vú (theo phụ lục bài báo).
- Theo `utils/Data_Generation.py`: r = exp(x1·x2) (Syn1); exp(x3²+x4²+x5²+x6² − 4) (Syn2); exp(−10·sin(0,2·x7) + |x8| + x9 + exp(−x10) − 2,4) (Syn3). Xác suất cột nhãn thứ nhất là r/(1+r). Syn4 = Syn1|Syn2, Syn5 = Syn1|Syn3, Syn6 = Syn2|Syn3, rẽ theo x11 < 0. Đối chiếu quy ước nhãn 0/1 với bài báo trước khi viết.

Codex:

### K4. Triển khai thực nghiệm: thiếu địa chỉ dữ liệu, ngôn ngữ, bảng kịch bản

- Ghi ngôn ngữ lập trình (Python, PyTorch) và địa chỉ mã nguồn ngay đầu Chương III.
- Thêm bảng dữ liệu: Tên | Địa chỉ công bố | Số bản ghi | Số đặc trưng | Dùng ở mục nào. Gồm Credit Default, MNIST, California, TCGA, Superconduct, house_16H, house_sales, Ailerons, elevators, Higgs. Sáu bộ cuối tải bằng `fetch_openml` theo tên trong `utils/prepare_real_x.py` (mỗi bộ chọn 2 nhóm 11 cột). Mở trang nguồn để lấy số liệu, không điền theo trí nhớ.
- Thêm bảng kịch bản: Kịch bản | Giống hay khác tác giả | Mục. Giống: Syn1–Syn6, tương quan, Credit Default, MNIST. Khác: kiểm tra nhiều seed, dữ liệu hỗn hợp, cấu trúc khối/Toeplitz, chưng cất, đặc trưng thực, kiểm định thống kê. Không tái lập: phân nhóm ung thư vú.

Codex:

### K5. Hình thức

- Đánh số công thức còn thiếu: t bắt cặp (trang 46), t hiệu chỉnh (trang 47), D_t(x) và L (trang 56).
- "Nội dung trong bảng và hình cần chuyển sang tiếng Việt": Hình 5 là ảnh chụp tiếng Anh. Nhóm đã chọn giữ nguyên; thành viên nhóm quyết định lại, Codex không tự sửa.
- "Đặt vấn đề": Lời nói đầu đang đảm nhiệm. Nên thêm tiêu đề "Đặt vấn đề" nêu rõ bài toán và giải pháp nhóm phát triển.

Codex:

---

## J. Rà toàn bộ `Hide_Seek (6).pdf` (làm cùng mục K; gộp cả mục I)

### Nên sửa

**J1. Mục 4.1.2 (trang 39): câu "F1 giảm từ 97,0% xuống 83,4%" không nói số nào của phương pháp nào.** Thay bằng:

> Trong cùng đợt chạy, Hide&Seek đạt F1 97,0% còn VIBMask đạt 83,4%, thấp hơn 13,6 điểm phần trăm (Hình 6b).

Kèm theo I2 (nguồn gốc VIBMask; nói rõ cấu hình chưa được dò lại, nếu log xác nhận).

**J2. Hình 6:** thiếu ρ, λ, số lần chạy (xem I1).

**J3. Nhiều hình, bảng không được nhắc trong lời văn.** Thêm "(Hình …)" hoặc "(Bảng …)" vào câu bàn về nó: Hình 2, 3, 4, 7, 12; Bảng III.1, III.3, III.4, III.5, III.6, III.7, III.8, III.9, IV.8, IV.9. Kiểm lại trong .tex bằng cách tìm `\ref`.

**J4. Tên "Distill Hide&Seek" chỉ xuất hiện ở mục 6.4 và tài liệu [1].** Ở mục 4.4.1, sửa "Nhóm gọi phiên bản này là mô hình chưng cất" thành "Nhóm gọi phiên bản này là Distill Hide&Seek (mô hình chưng cất)".

**J6. Mục 4.4.2** giới thiệu đối chứng biến độc lập và đối chứng xác suất đúng, nhưng phần dữ liệu tổng hợp không báo cáo kết quả nào. Thêm: "Kết quả hai đối chứng được trình bày cho đặc trưng thực (Phụ lục A)." Mục 4.4.5 còn dùng đối chứng thứ ba "sinh thêm mẫu giữ nguyên tương quan" chưa được định nghĩa: định nghĩa một câu tại đó theo đúng mã đã chạy.

### Việc nhỏ

- J7. Ký hiệu β vừa là tham số mạng dự đoán (II.12) vừa là hệ số trộn (IV.2). Đổi hệ số trộn thành κ, hoặc thêm một câu phân biệt. Nếu đổi thì Hình 10 đang ghi β, mà hình giữ nguyên, nên chọn cách thêm câu.
- J8. Chú thích Bảng IV.3 và Hình 9 hiện "ρ = 0, 9": viết `0{,}9` trong công thức.
- J9. Cuối 4.4.6: "Hai hình" thành "Hình 11 và Hình 12".
- J10. Mục 6.4: Hình 11 dùng cả `val_rho09`, thêm vào cạnh `val_rho00`, `val_rho05`.
- J11. Trang 25 chỉ có một dòng lẻ.
- J12. Bảng thuật ngữ thêm VIBMask, CDY, CRISP-DM, Jaccard.

Codex:

---

## I. Rà bản `Hide_Seek (6).pdf` (chi tiết I1, I2)

Đã đưa vào báo cáo, không cần làm lại: H1, H2, H6; H4 (Hình 11, 12 và IWFS); H5 (λ ở mục 4.3.3 và Hình 9, số bảng ở mục 5.3.4). Hai hình kiến trúc giữ nguyên.

### I1. Hình 6 vẫn thiếu cấu hình (trang 39)

Thiếu ρ, λ và số lần chạy. Chỉ bổ sung từ cấu hình của đúng lần chạy đã cho số trong hình; không có log thì ghi "không còn lưu đầy đủ cấu hình", không tự điền.

Codex:

### I2. Câu mô tả VIBMask còn thiếu nguồn và giới hạn (mục 4.1.2, trang 39)

- Trích dẫn công trình gốc của VIBMask. Tài liệu [1] hiện dẫn ở đó là mã của nhóm, không phải nguồn của VIBMask. Phải mở được bài gốc rồi mới thêm.
- Theo `utils/compare_vibmask.py`: cấu hình của tác giả VIBMask được giữ nguyên, không dò lại cho dữ liệu này; đánh giá trên tập xác thực với ρ = 0. Nếu số 97,0 và 83,4 đến từ script này thì thêm câu: "VIBMask dùng cấu hình gốc của tác giả, chưa được điều chỉnh cho dữ liệu này, nên đây chỉ là phép thử thăm dò." Chưa xác minh được log của hai số đó.

Codex:

### I3. Việc nhỏ

- Hình 5 (trang 37): nhóm quyết định GIỮ NGUYÊN, không vẽ lại.
- Trang 25 chỉ còn một dòng lẻ ("giúp tách ảnh hưởng…"). Chỉnh ngắt trang.
- Bảng thuật ngữ chưa có VIBMask, CDY, CRISP-DM.

Codex:
