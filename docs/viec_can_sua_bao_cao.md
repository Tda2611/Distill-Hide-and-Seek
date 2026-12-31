# Việc cần sửa trong báo cáo (bản Hide_Seek (7).pdf)

Làm mục M. Phần K1 bên dưới là dữ liệu cho M2.1. Không tự điền số liệu. Giữ nguyên Hình 1, 5, 10. Toàn bộ viết bằng tiếng Việt. Làm xong ghi vào dòng "Codex:".

## M. Rà `Hide_Seek (7).pdf` (bản mới nhất, chỉ làm mục này)

Số trang là số in ở chân trang. Đã đọc đủ 64 trang. Các mục A–L cũ chỉ để tham khảo.

### M1. Sai hoặc thiếu so với mã nguồn (sửa trước)

1. **Mục 4.4.1, trang 47: "Trong mỗi lô huấn luyện" là sai.** `utils/synthetic_distill_all.py` huấn luyện trên toàn bộ dữ liệu mỗi vòng, không chia lô. Thay bằng: "Mỗi vòng huấn luyện dùng toàn bộ mẫu gốc và mẫu bổ sung với số lượng bằng nhau, nên tỷ lệ là 1 : 1."
2. **Mục 4.4.1: thiếu cách lấy giá trị thay thế khi huấn luyện chưng cất.** Thêm: "Giá trị thay thế được lấy mẫu riêng trong từng nguồn (mẫu gốc và từng mức β). Với dữ liệu hỗn hợp, lấy mẫu riêng trong từng mức ρ. Khi đánh giá, giá trị thay thế lấy từ mẫu gốc." (Câu cuối áp dụng cho `synthetic_distill_all.py`.)
3. **Mục 4.4.1 hoặc 4.4.2: thiếu cấu hình giáo viên.** Thêm: "Giáo viên là mạng hai lớp ẩn, mỗi lớp 64 nơ-ron, huấn luyện 300 vòng bằng Adam với tốc độ học 0,001."
4. **Mục 4.4.4, trang 50: thiếu bước tiền xử lý quan trọng.** "Nhóm giữ các biến đầu vào từ dữ liệu thực" chưa đúng đủ: `utils/prepare_real_x.py` biến đổi mỗi biến theo thứ hạng về phân phối chuẩn tắc. Thêm đoạn:
   "Trước khi sinh nhãn, nhóm loại các biến có không quá 20 giá trị khác nhau, biến có một giá trị chiếm hơn 30% số mẫu và biến gần trùng (|r| > 0,98). Mỗi biến còn lại được biến đổi theo thứ hạng về phân phối chuẩn tắc, giữ lại cấu trúc phụ thuộc giữa các biến. Từ đó nhóm chọn tham lam 11 biến cho nhóm tương quan cao và 11 biến cho nhóm tương quan thấp. Vì vậy, kết quả phản ánh cấu trúc tương quan của dữ liệu thực, không phản ánh phân phối biên gốc."
   Số biến còn lại sau lọc (theo `results/runs/real_x_v2/config.json`): Superconduct 75, House 16H 12, House Sales 11, Ailerons 15, Elevators 12, Higgs 24.
5. **Bảng III.10:** cột "Đặc trưng" của House Sales ghi "11 mỗi nhóm", khác cách ghi của các hàng còn lại (số biến gốc). Ghi "11 sau lọc" và sửa chú thích bảng cho khớp mục 4; hoặc mở trang OpenML 42079 để ghi số biến gốc.
6. **Mục 4.4.5: California không nói quy tắc sinh nhãn.** Thêm: "Dữ liệu được lọc (tuổi nhà dưới 50, loại giá trị ngoại lai theo phân vị), còn 7 biến đầu vào: medinc, houseage, averooms, avebedrms, population, aveoccup, longitude. Kinh độ chia ba vùng tại −121,5 và −118,5. Sau chuẩn hóa, nhãn ở ba vùng phụ thuộc lần lượt vào averooms − avebedrms; population/aveoccup; 5·medinc − 2·houseage². Tập biến đúng gồm hai biến của vùng và longitude." (theo `utils/california_distill.py`). Bảng III.10 ghi 8 đặc trưng là số biến gốc, nên câu trên phải nói rõ chỉ dùng 7.
7. **Hình 6 và mục 4.1.2, trang 40:** bỏ ý "VIBMask chưa được điều chỉnh/dò lại" (cả chú thích lẫn thân bài). Nhóm đã thử nhân trọng số β, γ với 0,3 và 3, F1 trên Syn5 đạt 84,8% và 61,1%. Viết: "VIBMask dùng cấu hình tác giả. Nhóm thử thêm hai mức trọng số (nhân 0,3 và 3), F1 đạt 84,8% và 61,1%, đều thấp hơn Hide&Seek (97,0%)." Thêm Syn4 (97,2 so với 93,0) và Syn6 (94,0 so với 85,6). Chú thích phần (a) thêm: "Cấu hình chi tiết của phép thử (a) không còn lưu đầy đủ."

### M2. Yêu cầu của thầy còn thiếu

1. **Mục 1.2, trang 12–13: chưa có danh sách công bố.** Hiện chỉ có số đếm. Thêm cho mỗi tác giả một bảng Năm | Công trình | Nơi công bố (dữ liệu ở phần "K1" bên dưới), ghi "xem ngày 30/12/2026" thay cho "theo số liệu nhóm thu thập", thêm link hồ sơ Scholar đã có.
2. **Trang 13, "Thử nghiệm thích ứng Bayes trong chính sách xã hội":** bài này không có trong danh sách DBLP 25 bản ghi. Chưa kiểm được. Nhóm mở lại nguồn; nếu không xác nhận được thì thay bằng một bài trong danh sách.
3. **Phụ lục A, trang 63:** bảng không có số và tên nên không vào Danh sách bảng biểu. Đặt "Bảng A.1".
4. **Danh mục viết tắt:** thêm ICML, PMLR, DBLP, CoRR, DOI, UTS, UCI, OpenML, TD–Syn, ĐL, LT, TB, ĐLC.
5. **Bản dịch bài báo:** chưa có (nhóm làm sau).

### M3. Diễn đạt và nhất quán

1. Trang 26: sau "kho mã nguồn Distill Hide&Seek" thêm [1]. Trang 39: "kho mã nguồn Hide&Seek của nhóm" đổi thành "kho mã nguồn Distill Hide&Seek [1]".
2. Mục 4.4.3, Bảng IV.6, Bảng IV.8 và RQ4 dùng λ, còn nơi khác dùng λmax. Đổi thành λmax.
3. Trang 49: "seed 200–209" đổi thành "giá trị khởi tạo 200–209". Thống nhất "entropy chéo" (bảng thuật ngữ) và "entropi chéo" (thân bài).
4. Trang 50, "Với tương quan đều, X11 quyết định nhánh sinh nhãn": X11 quyết định nhánh ở mọi cấu trúc. Sửa: "Trong đợt tương quan đều, trên Syn6, tỷ lệ chọn X11 tăng từ 42,24% lên 94,50%…"
5. Hình 12: "Độ chính xác chọn đặc trưng X11" đổi thành "Tỷ lệ chọn đặc trưng chuyển mạch X11" (chú thích và danh sách hình). Ảnh đã vẽ lại: lấy `figures/bc_switch_accuracy.png` mới để thay ảnh cũ.
6. Trang 50, "Các đợt chạy bổ sung": đợt xác nhận thêm "λmax = 0,3, giá trị khởi tạo 100–109" (`results/runs/syn_confirm_rho09/config.json`).
7. Mục 4.4.4: thân bài chưa nhắc Bảng IV.7. Thêm "Bảng IV.7 trình bày kết quả trên nhóm tương quan cao." Bỏ câu "Làm tròn đến một chữ số thập phân, hai mức này lần lượt là 56,7% và 61,1%…", viết gọn: "F1 đạt 56,65% và 61,08%, cao hơn bản chưng cất ở λmax = 0,3 (32,86% và 52,39%)."
8. Trang 52: "F1 bằng 81,85" thêm "%". Đoạn "Nguồn số liệu: … Hình 11 và Hình 12" đang nằm cuối mục 4.4.6, chuyển xuống chú thích Hình 11, Hình 12.
9. Bảng IV.9, giai đoạn 5: "AUROC hoặc PR-AUC" đổi thành "AUROC" vì báo cáo không có số PR-AUC.
10. Trang 58, RQ2: "bộ chọn có thể nhận ra đúng nhánh" đổi thành "bộ chọn có thể giữ được biến chuyển mạch".
11. Mục 6.4: thêm nguồn của Hình 6b: `results/archives/hs_earlier_phase.zip`.

### M4. Định dạng đoạn văn (thầy yêu cầu thống nhất)

Trang 57 (mục 5.4) và đoạn cuối trang 60 có giãn dòng, thụt đầu dòng khác phần còn lại. Đoạn đầu mục 4.5 trang 53 không thụt đầu dòng. Kiểm tra trong `.tex` có `\noindent`, `\linespread`, `\small` hoặc `\titlespacing` đặt riêng cho các đoạn này.

### M5. Không sửa

Hình 1, 5, 10 giữ nguyên.

Codex:

---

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


