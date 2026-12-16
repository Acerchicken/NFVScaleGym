# Ôn tập bước 5: forecaster và forecast-bench

File này gom các câu Duong hỏi khi đọc và chạy bước 5 của kế hoạch NFVScaleGym, kèm câu trả lời và vài câu tự kiểm tra.
Câu mới sẽ được thêm vào cuối file. Code liên quan: `nfvscale/forecast/bench.py`, `nfvscale/forecast/models/`,
`nfvscale/profiles/fw_cnf_quarter.yaml`, `nfvscale/profiles/__init__.py`.

Bảng dùng làm ví dụ trong file là kết quả chạy val set ngày 02/11 (26 institution, 28 ngày), nhóm `all`:

| model | MAE | MAE_h1 | MAE_h6 | MAE_rel | pinball90 | cov90 | cov10 | width |
|---|---|---|---|---|---|---|---|---|
| naive | 0,783 | 0,711 | 0,836 | 0,588 | 0,237 | 89,7 % | 10,4 % | 2,09 |
| season_day | 0,998 | 0,998 | 0,998 | 0,733 | 0,317 | 90,1 % | 10,3 % | 2,83 |
| season_week | 0,974 | 0,974 | 0,974 | 0,665 | 0,311 | 90,6 % | 8,9 % | 2,93 |
| holt_winters | 0,709 | 0,633 | 0,773 | 0,523 | 0,225 | 90,2 % | 10,0 % | 2,10 |
| lstm_q | 0,621 | 0,594 | 0,647 | 0,450 | 0,255 | 91,7 % | 6,5 % | 2,51 |
| tft_q | 0,604 | 0,576 | 0,633 | 0,448 | 0,216 | 89,7 % | 10,8 % | 1,70 |

---

## Câu 1. Ý nghĩa từng cột của bảng forecast-bench

Bảng có các cột `model series n MAE MAE_h1 MAE_h6 MAE_rel pinball90 cov90 cov10 width`.

Trước hết cần biết 3 điều:

1. **Mỗi forecaster đưa ra 3 con số cho mỗi bước tương lai**: P10, P50, P90 (quantile 10 %, 50 %, 90 %).
   P50 là "đoán giữa"; P90 là mức mà model tin rằng tải thật chỉ vượt qua 10 % số lần; P10 là mức mà tải thật chỉ
   thấp hơn 10 % số lần. Ví dụ model nói P10 = 8.000, P50 = 10.000, P90 = 13.000 pps.
2. **Origin và horizon**: tại mỗi bước t (1 bước = 10 phút), model dự báo 6 bước tới: h = 1 là 10 phút tới,
   h = 6 là 60 phút tới. Model chỉ được dùng dữ liệu tới bước t − 1.
3. **Đơn vị "instance"**: MAE, pinball90, width không tính bằng pps mà bằng số instance. Sai số pps được chia cho
   2.746,5 pps (lượng tải một instance fw_cnf_quarter gánh được mà vẫn giữ SLA, xem câu 2). Ví dụ đoán 10.000 pps
   mà thật là 12.746 pps thì sai 2.746 pps = sai 1,0 instance. Lý do: bộ co giãn quyết định số instance, và nếu tính
   bằng pps thì vài institution lớn (hoặc vài đỉnh lớn) sẽ lấn át cả bảng.

| cột | nghĩa | cách tính, ví dụ | tốt khi |
|---|---|---|---|
| `model` | tên forecaster | naive, season_day, season_week, holt_winters, lstm_q, tft_q, timesfm | |
| `series` | nhóm institution được chấm | `train` = 21 institution model đã thấy lúc train; `unseen` = 5 institution model chưa từng thấy; `all` = cả 26 | |
| `n` | số dòng được chấm | mỗi dòng = 1 institution × 1 origin × 1 horizon. Ví dụ unseen: 5 institution × 4.032 origin (28 ngày × 144) × 6 horizon = 120.960. Các bước có dữ liệu thiếu đã phải điền (`filled`) không được chấm | càng lớn kết quả càng đáng tin |
| `MAE` | Mean Absolute Error: trung bình \|P50 − tải thật\|, tính bằng instance, gộp mọi horizon | P50 = 10.000, thật = 11.373: sai 1.373 ÷ 2.746,5 = 0,5 instance | nhỏ |
| `MAE_h1` | MAE chỉ tính ở h = 1 (10 phút tới) | | nhỏ |
| `MAE_h6` | MAE chỉ tính ở h = 6 (60 phút tới). Thường lớn hơn MAE_h1 vì càng xa càng khó đoán | season_day và season_week có MAE_h1 = MAE_h6 vì chúng chép tải hôm qua / tuần trước, không phụ thuộc horizon | nhỏ |
| `MAE_rel` | sai số tương đối: \|P50 − tải thật\| chia cho trung vị tải train của chính institution đó; lấy trung bình theo từng institution rồi lấy trung vị qua các institution | institution có tải điển hình 5.000 pps, sai trung bình 2.000 pps: MAE_rel = 0,40 (sai 40 %) | nhỏ |
| `pinball90` | điểm của P90 (CT12, pinball loss ở q = 0,9): đoán thấp bị phạt gấp 9 lần đoán cao | xem câu 3 | nhỏ |
| `cov90` | coverage 90: tỉ lệ số lần tải thật ≤ P90 | 1.000 lần dự báo, tải thật ≤ P90 ở 897 lần: cov90 = 89,7 % | gần 90 % (đạt nếu 85-95 %) |
| `cov10` | tỉ lệ số lần tải thật < P10 | | gần 10 % |
| `width` | trung bình (P90 − P10), bằng instance: độ rộng của khoảng dự báo | P90 = 13.000, P10 = 8.000: width = 5.000 ÷ 2.746,5 = 1,8 instance | hẹp, miễn cov90 và cov10 vẫn đúng |

**Vì sao cần cả cov90 lẫn width?** Một model "gian" có thể đặt P90 thật cao để cov90 = 100 %, nhưng khi đó width rất
rộng và bộ co giãn sẽ cấp thừa instance. Model tốt là model có cov90 ≈ 90 % với width nhỏ nhất. Trong bảng, tft_q
có cov90 89,7 % với width 1,70; lstm_q có cov90 91,7 % nhưng width 2,51, và ở nhóm unseen LSTM có cov90 99 %,
width 5,4: khoảng quá rộng vì LSTM không biết gì về institution mới.

**Nguồn**: docstring đầu `nfvscale/forecast/bench.py`, hàm `score()` và `_summ()`; README mục bước 5, bảng "Cách đọc bảng".

---

## Câu 2. Tại sao 1 instance = 2.747 pps?

Ngắn gọn: **2.746,5 pps = μ × ρ_SLA = 3.250 × 0,845**. README chỗ thì ghi 2.746, chỗ ghi 2.747; cả hai đều là
2.746,5 làm tròn (giá trị chính xác là 2.746,52).

### Bước 1: μ = 3.250 pps (năng lực tối đa của một instance)

- μ (đọc là "mu") là số gói tin một instance xử lý được trong 1 giây khi chạy hết sức.
- Ghrada, Zhani, Elkhatib (2018), arXiv:1804.08787, hình 5: một firewall chạy trên 1 vCPU của máy AWS t2.micro xử lý
  khoảng 13.000 pps.
- Profile `fw_cnf_quarter` là firewall dạng container chỉ được cấp 1/4 vCPU. Giả định thông lượng tỉ lệ với phần CPU:
  13.000 × 0,25 = **3.250 pps**.
- Lý do chọn 1/4 vCPU: tải từng institution của CESNET quá nhỏ so với một máy t2.micro (chỉ 7/283 institution cần
  từ 3 instance trở lên), nên với instance to thì bài toán co giãn gần như không có gì để học.

### Bước 2: ρ_SLA = 0,845 (chỉ được dùng 84,5 % năng lực)

- ρ (đọc là "rho") là utilization, tức mức bận của instance: ρ = tải ÷ μ. Ví dụ tải 1.625 pps trên một instance
  μ = 3.250 thì ρ = 0,5 (bận 50 %).
- Nếu chạy instance tới 100 %, hàng đợi gói tin dài vô hạn và trễ tăng vọt. SLA của firewall là
  **trễ p95 ≤ 6 ms** (95 % số gói phải qua firewall trong 6 ms). ρ_SLA là mức bận cao nhất mà vẫn giữ được SLA đó.
- Gym mô hình mỗi instance là một hàng đợi M/M/1 (gói đến ngẫu nhiên, thời gian xử lý ngẫu nhiên, một bộ xử lý).
  Với M/M/1, trễ trung bình là 1 ÷ (μ − λ), với λ (lambda) là tải đến mỗi instance; và trễ p95 bằng ln(20) ≈ 3,0
  lần trễ trung bình (vì thời gian trễ có phân phối mũ, 95 % số gói nằm dưới ln(20) × trung bình).
- Đặt trễ p95 + trễ cơ bản ≤ D rồi giải ra, được công thức (CT5, trong `nfvscale/profiles/__init__.py`, hàm `rho_sla`):

  ρ_SLA = 1 − ln(20) ÷ (μ × (D − trễ cơ bản))

  - ln(20) = 2,996
  - D = 6 ms (SLA), trễ cơ bản = 0,05 ms (thời gian cố định mỗi gói, giả định), D − trễ cơ bản = 5,95 ms = 0,00595 s
  - μ × 0,00595 = 3.250 × 0,00595 = 19,34
  - ρ_SLA = 1 − 2,996 ÷ 19,34 = 1 − 0,155 = **0,845**
- Tại sao SLA là 6 ms mà không phải 1,5 ms như bản t2.micro? Instance chỉ có 1/4 CPU thì xử lý mỗi gói chậm gấp 4.
  Giữ tích μ × D = 19,5 như bản t2.micro (13.000 × 1,5 ms) để ρ_SLA vẫn khoảng 0,84. Nếu giữ 1,5 ms thì ρ_SLA chỉ
  còn 0,38 (lãng phí 62 % CPU), không thực tế. Đây là giả định (kind: assumed) ghi rõ trong YAML.

### Bước 3: nhân lại

μ × ρ_SLA = 3.250 × 0,845 = **2.746,5 pps**: một instance chỉ nên gánh tối đa chừng này để trễ p95 không vượt 6 ms.
Vì vậy trong bench, sai 2.746,5 pps nghĩa là "sai đúng bằng lượng tải của 1 instance", và policy `fcast:<model>`
cấp c = trần(P90 × b ÷ 2.746,5) instance. Ví dụ P90 = 20.000 pps, b = 1,15: 20.000 × 1,15 ÷ 2.746,5 = 8,4, cấp 9.

**Nguồn**: `nfvscale/profiles/fw_cnf_quarter.yaml` (capacity, sla.latency_p95_ms, base_latency_ms, mỗi số có trường
`source`); lệnh `python -m nfvscale provenance --scenario A_fw_cesnet` in toàn bộ chuỗi suy ra này.

---

## Câu 3. season_day, season_week, holt_winters lấy ở đâu ra? Tài liệu có đề cập không?

**Có trong code**: cả bốn bộ đơn giản (naive, season_day, season_week, holt_winters) nằm trong
`nfvscale/forecast/models/` (`naive.py`, `seasonal.py`, `holt_winters.py`), tự viết bằng numpy, không train gì cả. Chúng là **baseline** (mốc so sánh):
TFT và LSTM phải thắng được chúng thì mới đáng dùng.

**Có trong kế hoạch, nhưng bằng chữ chứ không bằng tên code**: mục 7 "Forecaster" của file kế hoạch viết
"Đơn giản: giá trị cuối (naive), cùng giờ hôm qua, cùng giờ tuần trước, trung bình trượt. Cùng giờ tuần trước thường rất
khó thắng trên lưu lượng mạng; TFT và LSTM phải thắng nó mới đáng dùng. Thống kê: Holt-Winters có chu kỳ ngày".
"Cùng giờ hôm qua" chính là `season_day`, "cùng giờ tuần trước" là `season_week`. Tên code chỉ xuất hiện trong lệnh
`forecast-bench --models naive season_day season_week holt_winters ...` ở bước 5. README (mục bước 5, bảng "Sáu model")
thì có bảng giải thích từng tên. Hai chỗ lệch nhỏ giữa kế hoạch và code: kế hoạch có "trung bình trượt" nhưng code không
làm; kế hoạch ghi Holt-Winters dùng statsmodels nhưng code tự viết bằng numpy cho nhanh.

| tên | dự báo thế nào | ví dụ (1 bước = 10 phút) |
|---|---|---|
| `naive` | mọi bước tới = tải bước vừa rồi | 9h50 tải 4.000 pps thì đoán 10h00 … 10h50 đều 4.000 |
| `season_day` | tải cùng giờ hôm qua (lùi 144 bước = 1 ngày) | đoán 10h00 thứ Ba = tải lúc 10h00 thứ Hai |
| `season_week` | tải cùng giờ tuần trước (lùi 1.008 bước = 7 ngày) | đoán 10h00 thứ Ba = tải lúc 10h00 thứ Ba tuần trước. Bắt được khác biệt giữa ngày thường và cuối tuần |
| `holt_winters` | exponential smoothing có mùa vụ ngày: giữ một "mức" (tải nền) và một "dáng ngày" (mỗi giờ cao hơn hay thấp hơn mức nền bao nhiêu), cập nhật dần sau mỗi bước | xem dưới |

**Holt-Winters (bản cộng tính, không có xu hướng)**, ký hiệu: y = tải thật vừa thấy, l = mức nền, s = độ lệch mùa của
giờ đó, a và c = tốc độ cập nhật (0 đến 1):

- mức mới: l = a × (y − s cũ) + (1 − a) × l cũ
- mùa mới của giờ đó: s = c × (y − l) + (1 − c) × s cũ
- dự báo cho giờ X = l + s của giờ X

Ví dụ: mức nền l = 5.000, độ lệch lúc 10h là s = +2.000 (10h thường đông hơn nền 2.000). Dự báo 10h = 7.000.
Thật ra 10h có 8.000, với a = 0,3: l mới = 0,3 × (8.000 − 2.000) + 0,7 × 5.000 = 1.800 + 3.500 = 5.300. Mức nền
nhích lên một chút chứ không nhảy hẳn lên, nên một đỉnh bất thường không làm model lệch nhiều. a và c được chọn bằng
cách thử a ∈ {0,1; 0,3; 0,6}, c ∈ {0,05; 0,2} trên train set, giữ cặp có sai số nhỏ nhất.

**P10, P90 của các bộ đơn giản lấy từ đâu?** Các bộ này chỉ cho một số (P50). Code xem sai số của chính nó trên 4 tuần
cuối train set: ví dụ nếu 90 % số lần tải thật nhỏ hơn 1,3 lần dự báo thì P90 = 1,3 × dự báo (tính trên thang log để
luôn dương). Làm riêng cho từng institution và từng horizon.

**Đọc kết quả**: holt_winters là bộ đơn giản tốt nhất (MAE 0,709), tốt hơn cả season_week (0,974) vì dự báo ngắn hạn
(10-60 phút) thì "tải vừa rồi" có nhiều thông tin hơn "tải tuần trước". Điều kiện đạt của bước 5 vẫn so với season_week
vì đó là baseline mà các bài báo hay dùng.

---

## Câu 4. MAE_rel bao nhiêu là phù hợp?

**Không có ngưỡng chuẩn chung.** MAE_rel phụ thuộc rất nhiều vào dữ liệu: tải 10 phút của từng institution CESNET rất
bursty (có institution tải điển hình 4 pps nhưng có lúc vọt lên 17.000 pps), nên con số tuyệt đối không so được với bài
báo dùng dữ liệu khác. Cách đọc đúng là **so tương đối với baseline trên cùng dữ liệu**:

- naive 0,59, season_week 0,66, holt_winters 0,52, tft_q 0,45.
- "Skill" so với naive = 1 − 0,45 ÷ 0,59 = 24 %: TFT giảm 24 % sai số so với cách đơn giản nhất.
  So với holt_winters: 1 − 0,45 ÷ 0,52 = 14 %.

Gợi ý thô (đây là đánh giá của tôi cho dữ liệu loại này, không phải chuẩn trong tài liệu): dưới 0,3 là tốt; 0,3-0,5
là chấp nhận được với lưu lượng mạng bursty ở bước 10 phút; nếu một model neural network không thấp hơn naive và
holt_winters thì model đó chưa đáng dùng.

**Nên nhìn MAE (đơn vị instance) nhiều hơn MAE_rel**, vì bộ co giãn quyết định số nguyên instance: TFT sai trung bình
0,60 instance, tức dưới một instance, nên phần lớn thời gian sai số dự báo chỉ làm lệch quyết định 0 hoặc 1 instance.
MAE_rel chỉ để trả lời "với institution điển hình, sai bao nhiêu phần trăm tải của nó", không bị institution lớn lấn át.

Lưu ý cách tính: MAE_rel lấy **trung vị** qua institution (không phải trung bình), nên vài institution rất khó đoán không
kéo con số lên.

---

## Câu 5. pinball90 có giá trị cố định (constant) hay thay đổi (dynamic)?

Có hai thứ khác nhau dễ nhầm:

1. **Số 90 (q = 0,9) là cố định**: luôn chấm quantile P90, phạt đoán thấp gấp 9 lần đoán cao (0,9 ÷ 0,1 = 9).
2. **Giá trị pinball90 trong bảng thay đổi**: nó được tính lại từ dự báo và tải thật mỗi lần chạy bench, khác nhau theo
   model, nhóm institution, tập dữ liệu (val/test). Nó là **điểm chấm**, không phải tham số đặt trước. Còn bản thân P90
   thì thay đổi từng bước: mỗi bước 10 phút model đưa ra một P90 mới.

**Cách tính cho từng dòng** (hàm `score()` trong bench.py), với d = (tải thật − P90) ÷ 2.746,5 (sai lệch đổi ra instance):

- nếu tải thật vượt P90 (d > 0, đoán thấp, nguy cơ vi phạm SLA): loss = 0,9 × d
- nếu tải thật dưới P90 (d < 0, đoán cao, tốn tiền thừa instance): loss = 0,1 × |d|

pinball90 trong bảng = trung bình loss của mọi dòng.

Ví dụ P90 = 10.000 pps:

- tải thật 12.746,5 → d = +1 → loss = 0,9 (đoán thiếu 1 instance, bị phạt nặng)
- tải thật 7.253,5 → d = −1 → loss = 0,1 (đoán thừa 1 instance, bị phạt nhẹ)

Vì thế, model nào giảm pinball90 thì P90 của nó vừa ít khi bị vượt, vừa không cao thừa. pinball90 càng nhỏ càng tốt:
tft_q 0,216 tốt nhất, holt_winters 0,225, naive 0,237, lstm_q 0,255 (bị kéo lên bởi nhóm unseen).

Liên quan: lúc train, TFT và LSTM dùng chính pinball loss (ở cả q = 0,1; 0,5; 0,9) làm loss function, nhưng tính trên
thang log của tải. Trong bench thì tính trên đơn vị instance để chấm.

---

## Câu tự kiểm tra

1. Một dòng bench có MAE_h1 = 0,58 và MAE_h6 = 0,63. Vì sao h6 lớn hơn? Vì sao season_week thì hai số bằng nhau?
2. Model A có cov90 = 99 %, width = 5,4; model B có cov90 = 90 %, width = 1,7. Model nào tốt hơn cho bộ co giãn, vì sao?
3. Nếu đổi SLA của fw_cnf_quarter từ 6 ms sang 3 ms, ρ_SLA và số pps của "1 instance" thay đổi thế nào? (Gợi ý:
   μ × (D − trễ cơ bản) = 3.250 × 0,00295 = 9,59; ρ_SLA = 1 − 2,996 ÷ 9,59 ≈ 0,69; 1 instance ≈ 2.234 pps.)
4. P90 = 6.000 pps, tải thật = 8.746,5 pps. Loss pinball90 của dòng này là bao nhiêu? (Đáp án: d = 1, loss = 0,9.)
5. season_day đoán gì cho 10h00 thứ Hai sau một Chủ nhật? Vì sao nó tệ hơn season_week ở ngày đó?

<!-- Câu mới thêm bên dưới -->
