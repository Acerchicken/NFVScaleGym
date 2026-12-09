# Báo cáo chạy kế hoạch NFVScaleGym, bước 0 đến 7 (08/11/2026)

Tôi chạy lại mọi lệnh trong mục 9 của "Kế hoạch NFVScaleGym" trên dữ liệu thật CESNET. Với từng bước, báo cáo này có bốn phần:
- lệnh nào, làm gì, output nằm ở đâu;
- output thật;
- ý nghĩa của output đối với bài toán co giãn VNF;
- chỗ nào chưa đạt hoặc còn yếu thì đề xuất cách cải thiện và lý do chọn cách đó.

Mục 10 gom mọi đề xuất theo thứ tự ưu tiên. Mục 11 là những gì anh cần chạy trên máy anh.

## 1. Tóm tắt

### Kết quả theo điều kiện đạt của kế hoạch

| bước | điều kiện đạt (theo kế hoạch) | kết quả | đạt? |
|---|---|---|---|
| 0. Môi trường | mọi test qua; `info` đủ thư viện | 83 passed; đủ thư viện | **đạt** |
| 1. Dữ liệu | `validate` không ERROR; khoảng 30 institution có đỉnh 3–40 instance | 0 ERROR; 26 institution | **đạt một phần**: 26 < 30, anh đã chấp nhận ngày 30/10 |
| 2. Provenance | đủ hàng, mỗi hàng có nguồn và loại | 14 hàng, 5 hàng giả định | **đạt** |
| 3. Simulator | p95 mô phỏng từng gói lệch công thức < 10 % | lệch ≤ 1,5 %; 98 % số phút thật lệch < 10 % | **đạt** |
| 4. Gym và baseline | thứ tự hợp lý giữa static, threshold, hpa, oracle | 9/9 kiểm tra OK; oracle 0,33 % / 78,2 instance-hours, trùng máy anh | **đạt** |
| 5. Forecaster | tft_q MAE < season_week; cov90 85–95 %; calendar weight ≠ 0 | 0,60 < 0,97; 89,7 %; 25 % | **đạt** |
| 6. RL | ≥ 4/5 seed hội tụ; PPO không tệ hơn threshold trên val | 4/5 seed (cả hai cấu hình); reward −84 so với −188 | **đạt**, nhưng PPO rất đắt (mục 8) |
| 7. Thí nghiệm | đủ bảng và hình TN1–TN6 trong `reports\thesis` | đủ 6 báo cáo; TN2 mới chạy bản rút gọn; scenario B, C chưa có dữ liệu | **đạt một phần** |

### Năm điều rút ra

1. **Simulator và baseline đáng tin.** Simulator khớp mô hình hàng đợi của nó tới 1,5 %, và mô hình đó là bảo thủ (vi phạm thật không cao hơn). Số chạy trong máy ảo của tôi trùng số trên máy anh.
2. **Dự báo có ích khi dùng trong luật co giãn.** Trên đường đánh đổi chi phí và vi phạm (TN4), `fcast:tft_q` nằm dưới `hpa` ở mọi mức: cùng vi phạm khoảng 1,9 % thì rẻ hơn 23 %. Khởi động càng chậm, lợi ích càng lớn (TN3: từ 2,6 lên 4,2 điểm % khi startup từ 0 lên 10 phút). Đây là kết quả dương rõ nhất hiện nay cho RQ1 và RQ3.
3. **PPO ít vi phạm nhất nhưng chưa phải tốt nhất.** PPO giữ vi phạm khoảng 1,4 %, thấp hơn hpa 4 lần, nhưng tốn hơn oracle 70–85 %. Trên đường Pareto, PPO tốt hơn hpa nhưng **chưa tốt hơn fcast:tft_q**. Thêm dự báo vào quan sát của PPO không làm nó khác đi (p = 0,2 trên val, 0,8 trên test).
4. **Tôi tìm được hai nguyên nhân, đều sửa được** (mục 10.1, 10.2):
   - agent chỉ được thêm hoặc bớt 2 instance mỗi bước, trong khi ở institution lớn số instance cần đổi nhiều hơn 2 ở 11–42 % số bước;
   - reward tính chi phí chia cho c_max của từng institution, nên "giá" một phút vi phạm khác nhau giữa các institution.
5. **Kết luận bền với giả định** (TN6): thứ tự các policy giữ nguyên khi μ ±20 %, SLA 4–12 ms, dao động × 2. Riêng oracle và fcast sụp khi μ thật thấp hơn khai báo 20 %, còn PPO thì không. Đó là một luận điểm tốt cho RL.

### Việc nên làm tiếp

Theo thứ tự (chi tiết ở mục 10):
1. Đổi action của agent sang "chọn hệ số an toàn" (10.1).
2. Viết reward theo tiền phạt SLA chung (10.2).
3. Train lại và chạy lại TN4.
4. Chạy `ppo_lag` (10.3).

Hai việc đầu đổi thiết kế của luận văn nên cần anh quyết.

### Tôi chạy thế nào

- **Máy**: máy ảo của tôi, 4 CPU, 16 GB RAM, Python 3.13.
- **Code**: đúng bản đang ở nhánh `dev` trên máy anh (commit `65a601c`). Bản chép của tôi không phải repo git nên các file kết quả ghi commit là `unknown`.
- **Dữ liệu**: CESNET-TS24 đã prepare. CESNET-AGG23 tôi chép từ `D:\Git_repo\NFVScaleGym\Data\processed\cesnet_agg23` trên máy anh. Lần chạy hôm 07/11 của tôi thiếu AGG23 nên các số khác máy anh; lần này đã khớp.
- **Model**: forecaster (tft_q, lstm_q) dùng lại bản đã train ngày 02/11. Mọi model RL đều train lại từ đầu trong lần chạy này, có AGG23.
- **Đường dẫn**: trên máy anh, output nằm trong `results\` và `runs\` của repo. Ở máy tôi, tôi đặt `NFV_RESULTS` và `NFV_RUNS` sang thư mục riêng; cấu trúc bên trong giống hệt.
- **Thời gian máy**: khoảng 7 giờ. Lâu nhất là TN3 (khoảng 2 giờ 20), TN6 (98 phút), TN4 (69 phút).
- **Hai lệnh bị dừng giữa chừng** vì máy ảo giới hạn 2 giờ cho một lệnh nền: TN3 (đã xong 3/5 mức) và TN1 (đang train tft_q_nocal). Tôi chạy nốt TN3 bằng `evaluate --set`, và chạy lại TN1 từ đầu. Chi tiết ở 9.1 và 9.3.

Toàn bộ log, bảng của lệnh `report` và bảng tóm tắt nằm trong thư mục dự án `reports/nfvscalegym/chay-ke-hoach/`.

## 2. Bước 0: repo và môi trường Python

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu |
|---|---|---|
| `pytest -q` | Chạy mọi test tự động trong `tests\`. Test dùng dữ liệu giả, không cần mạng. | màn hình, dòng cuối "N passed" |
| `python -m nfvscale info` | In phiên bản thư viện, chỗ để dữ liệu và kết quả, bộ dữ liệu nào đã `prepare`. | màn hình |

### Output

```
83 passed, 2 warnings in 169.04s (0:02:49)
```

```
nfvscale 0.1.0  |  Python 3.13.17
  numpy 2.5.4 · pandas 3.0.6 · gymnasium 1.4.0 · scipy 1.18.1 · torch 2.15.0
  lightning 2.6.6 · pytorch-forecasting 1.8.0 · timesfm 3.0.2 · stable-baselines3 2.9.2 · tensorboard 2.21.0
Bộ dữ liệu: cesnet_ts24, cesnet_agg23, vigo_kpi
  cesnet_ts24   đã prepare
  cesnet_agg23  đã prepare
  vigo_kpi      chưa prepare
```

### Phân tích và ý nghĩa

- **Đạt.** Kế hoạch ghi "16 passed" vì lúc đó mới có 16 test; nay có 83 test (mỗi bước thêm test của nó), tất cả đều qua.
- Không có dòng "CHƯA CÀI": đủ thư viện cho cả 7 bước, kể cả RL (`stable-baselines3`) và TimesFM.
- `vigo_kpi chưa prepare` là đúng: Vigo dành cho scenario B (5G UPF), chưa làm.
- Ý nghĩa cho bài toán: kết quả các bước sau tái lập được. Mỗi file kết quả ghi kèm phiên bản thư viện và commit git (`meta.json`, `manifest.json`), nên khi viết luận văn anh biết số nào sinh ra từ code nào.

## 3. Bước 1: dữ liệu (validate, explore)

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu |
|---|---|---|
| `validate cesnet_ts24` | Kiểm tra chất lượng từng chuỗi (institution): trùng mốc giờ, số âm, ô thiếu, số 0 lạc loài, đoạn đứng yên, điểm nhảy bất thường. | màn hình; `Data\processed\cesnet_ts24\validate_report.csv` |
| `explore cesnet_ts24 --vnf fw_cnf_quarter` | Với VNF profile chính, tính mỗi institution cần bao nhiêu instance lúc cao điểm, đánh dấu institution dùng được (đỉnh cần 3–40 instance, thiếu ≤ 5 %). | `results\explore\cesnet_ts24__fw_cnf_quarter\report.html` |
| `explore cesnet_ts24 --vnf fw_t2micro` | Như trên với profile máy ảo t2.micro (instance mạnh gấp 4). | `results\explore\cesnet_ts24__fw_t2micro\report.html` |

### Output

```
cesnet_ts24: 283 chuỗi  |  OK 6  WARN 277  ERROR 0  |  ô thiếu toàn bộ 8.42%
KẾT LUẬN: ĐẠT (không có ERROR)
```

```
series_id    mean     p99  p99_over_mean  c_mean  c_peak  daily_acf  missing_frac
inst_0022  1397.3  7408.3           5.30     1.0     3.0      0.239        0.0002
inst_0236   142.9  5577.2          39.02     1.0     3.0      0.007        0.0047
...
inst_0000 19266.5 46576.8           2.42     8.0    18.0      0.794        0.0002
inst_0002 20106.6 64432.5           3.20     8.0    25.0      0.183        0.0002
26 / 283 chuỗi đạt (c_peak trong 3-40 máy, thiếu <= 5 %, không ERROR).     <- fw_cnf_quarter
 7 / 283 chuỗi đạt                                                         <- fw_t2micro
```

Cột của explore: `mean` tải trung bình (gói/giây), `p99` mức tải chỉ bị vượt 1 % thời gian, `c_mean` và `c_peak` số instance cần ở mức trung bình và ở P99, `daily_acf` mức giống nhau giữa hôm nay và hôm qua (1 = lặp lại y hệt, 0 = không liên quan).

Số instance cần tính theo CT2: c = ⌈λ ÷ (μ × ρ)⌉, tức tải chia cho phần một instance được phép gánh. Ký hiệu ⌈x⌉ là làm tròn lên. explore dùng ρ = 0,8 (mức utilization mục tiêu khi lập kế hoạch). Ví dụ inst_0000 lúc P99: λ = 46.577 gói/s, μ × ρ = 3.250 × 0,8 = 2.600 gói/s, nên c = ⌈17,9⌉ = 18, đúng như cột `c_peak`. Simulator ở các bước sau dùng ρ_SLA = 0,845 nên cần ít hơn một chút (17).

**μ = 3.250 lấy từ đâu, và vì sao không có trong bảng của inst_0000.** μ (capacity, số gói/giây một instance xử lý được) **không phải metric đo trên dữ liệu**, mà là một tham số của VNF profile `fw_cnf_quarter`, khai báo trong file `nfvscale\profiles\fw_cnf_quarter.yaml` (khóa `capacity`). Bảng explore chỉ có các cột đo từ tải của từng institution (mean, p99, c_mean, c_peak...). μ thì giống nhau cho cả 283 institution, vì mọi institution đều được giả định chạy cùng một loại firewall, nên nó không xuất hiện thành một cột. explore chỉ dùng μ ở bước chia để ra c_mean và c_peak. Con số được tính thế này:
- Ghrada, Zhani, Elkhatib (2018), arXiv:1804.08787, hình 5, đo một firewall chạy trên máy AWS t2.micro (1 vCPU): xử lý được khoảng **13.000 gói/giây**. Đây là profile `fw_t2micro`.
- Với tải CESNET, một máy t2.micro quá lớn: chỉ 7/283 institution cần 3–40 máy (mục explore ở trên). Nên ngày 30/10 anh chọn profile chính là firewall dạng container (CNF) được cấp **1/4 vCPU**.
- Giả định thông lượng tỉ lệ với phần CPU được cấp: μ = 13.000 × 0,25 = **3.250 gói/giây**. Vì là phép suy ra từ số đo của paper chứ không phải số đo trực tiếp, profile ghi `kind: derived` (bảng provenance ở mục 4 ghi là "suy ra").
- Đi kèm μ, SLA được nới từ 1,5 ms lên D = 6 ms. Lý do: instance chậm 4 lần thì mỗi gói xử lý lâu gấp 4. Giữ μ × D = 3.250 × 0,006 = 19,5, bằng bản t2.micro (13.000 × 0,0015 = 19,5), thì ρ_SLA vẫn là 1 − ln 20 ÷ (3.250 × (0,006 − 0,00005)) = 1 − 3,00 ÷ 19,34 ≈ **0,845** (CT5, mục 4). Nếu giữ D = 1,5 ms thì ρ_SLA chỉ còn khoảng 0,38, nghĩa là mỗi instance chỉ được chạy tới 38 % công suất.

Muốn xem lại các số này trên máy anh: `python -m nfvscale profiles` in bảng các profile kèm μ, giá, startup, SLA và ρ_SLA của từng cái (in ra màn hình); `python -m nfvscale provenance --scenario A_fw_cesnet` in nguồn của từng tham số và ghi bản Markdown vào `results\provenance\A_fw_cesnet.md` (chính là bảng ở mục 4).

### Phân tích và ý nghĩa

- **validate đạt** (không ERROR). Nhưng 277/283 chuỗi bị WARN, và trong 229 chuỗi thiếu ≤ 5 % thì 223 vẫn WARN, gần hết vì "điểm nhảy bất thường". Quy tắc hiện tại coi một điểm là nhảy nếu lớn gấp ≥ 10 lần (hoặc nhỏ hơn 1/10) so với trung vị 24 giờ quanh nó. Với một institution nhỏ, tải đêm thấp hơn ngày hơn 10 lần là bình thường, nên quy tắc này bắt nhầm dao động ngày đêm. Trung vị là 4 % số điểm của mỗi chuỗi bị gắn cờ. Cảnh báo này vì vậy không giúp phân biệt chuỗi tốt với chuỗi xấu. Nó không làm sai các bước sau (WARN chỉ để thông tin).
- **explore**: 26 institution dùng được với `fw_cnf_quarter`, ít hơn mức "khoảng 30" của kế hoạch. Anh đã chấp nhận con số này ngày 30/10 (21 để train, 5 unseen). Hai điều cần ghi trong luận văn:
  - 11/26 institution có `c_peak = 3` và `c_mean = 1`: phần lớn thời gian chỉ cần 1 instance. Ở các institution này, quyết định co giãn gần như chỉ là "1 hay 2 instance". Bài toán thật sự khó nằm ở khoảng 10 institution có đỉnh từ 5 instance trở lên.
  - `daily_acf` thấp ở nhiều institution (0,007 đến 0,4): tải hôm nay ít giống hôm qua. Đó là lý do forecaster theo mùa đơn giản (`season_day`, `season_week`) đoán kém (bước 5).
- Với `fw_t2micro` chỉ 7 institution đủ lớn, đúng như dự kiến (instance mạnh gấp 4 nên cần ít instance hơn). Scenario này giữ vai trò kiểm tra phụ.

### Đề xuất

| vấn đề | đề xuất | vì sao chọn cách này |
|---|---|---|
| Cảnh báo nhảy bậc bắt nhầm dao động ngày đêm | So mỗi điểm với trung vị **cùng giờ** của 7 ngày trước (thay vì trung vị 24 giờ quanh nó), hoặc dùng sai phân của log tải và ngưỡng theo MAD (độ lệch tuyệt đối trung vị). | Cách so cùng giờ đã loại phần ngày đêm nên chỉ còn bắt các bước nhảy thật (đổi cách đếm, sự cố). Việc sửa nhỏ, chỉ trong `nfvscale/data/validate.py`, không ảnh hưởng kết quả các bước sau. Ưu tiên thấp. |
| Chỉ 26 institution, 11 cái gần như luôn cần 1 instance | (1) Khi báo cáo, tách kết quả theo cỡ institution (nhỏ, vừa, lớn), như bảng ở mục 9.2. (2) Nếu TN5 cần thêm chuỗi unseen: dùng mức `institution_subnets` của CESNET-TS24 (cùng nguồn, cùng định dạng, nhiều chuỗi hơn). | (1) không tốn gì và cho thấy chỗ khác biệt thật giữa các policy. (2) giữ nguyên nguồn dữ liệu nên không thêm giả định mới, chỉ cần thêm tùy chọn cho `prepare`. Tôi không đề xuất nới khoảng 3–40 xuống 2–40: thêm institution chỉ cần 1–2 instance không làm bài toán khó hơn. |

## 4. Bước 2: VNF profile và provenance

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu |
|---|---|---|
| `profiles` | In bảng các VNF profile: năng lực μ, startup time, giá, SLA, ρ_SLA, và mỗi số là đo thật, suy ra hay giả định. | màn hình |
| `provenance --scenario A_fw_cesnet` | In bảng "tham số, giá trị, nguồn, loại" của scenario A. Đây là bảng dán vào chương phương pháp. | màn hình; `results\provenance\A_fw_cesnet.md` |

### Output (rút gọn)

```
profile         dạng       μ mỗi instance  khởi động                 giá USD/giờ  SLA                         ρ_SLA
fw_cnf_quarter  container  3.250 pps       trung vị 30 s, p90 60 s   0,0030       p95 ≤ 6,0 ms; loss ≤ 0,1 %  0,845
fw_t2micro      vm        13.000 pps       trung vị 120 s, p90 240 s 0,0120       p95 ≤ 1,5 ms; loss ≤ 0,1 %  0,841
...
14 hàng, 5 hàng là giả định (sẽ quét độ nhạy).
```

| tham số | giá trị | loại |
|---|---|---|
| Tải λ(t) | n_packets / 600 của từng institution | đo thật |
| μ | 3.250 pps | suy ra (13.000 pps của t2.micro × 1/4 vCPU) |
| D (SLA) | p95 ≤ 6 ms | giả định |
| ρ_SLA | 0,845 | suy ra (CT5) |
| Intra-step fluctuation | khung 10 phút bốc từ CESNET-AGG23 | đo thật (nhưng của cả mạng, không phải từng institution) |
| Startup | trung vị 30 s, p90 60 s | giả định |
| Giá | 0,003 USD/giờ | suy ra |

### Phân tích và ý nghĩa

- **Đạt**: đủ 14 hàng, hàng nào cũng có nguồn và loại.
- ρ_SLA tính theo CT5: ρ_SLA = 1 − ln(20) ÷ (μ × (D − trễ cơ bản)). Ký hiệu: μ là số gói một instance xử lý được mỗi giây; D là trễ p95 tối đa SLA cho phép; ln(20) ≈ 2,996 đến từ p95 của phân phối mũ (5 % gói chờ lâu hơn mức này). Thay số: 1 − 2,996 ÷ (3.250 × 0,00595) = 1 − 0,155 = 0,845. Nghĩa là mỗi instance chỉ nên chạy tới 84,5 % công suất; cao hơn thì 5 % gói chậm nhất sẽ trễ quá 6 ms.
- Năm giả định có ảnh hưởng lớn nhất đến kết luận là μ, D và startup. Kế hoạch đã có thí nghiệm cho từng cái: TN6 quét μ ±20 % và D, TN3 quét startup. Kết quả ở mục 9.

### Đề xuất

Không có gì phải sửa. Nếu muốn giảm bớt phần "giả định": gửi hai email xin dữ liệu 5G3E và 5GC-Bench (bản nháp ở `docs\emails\`). Có CPU đo thật của container sẽ thay được μ "suy ra" bằng μ "đo thật".

## 5. Bước 3: simulator và kiểm chứng

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu |
|---|---|---|
| `check-sim --scenario A_fw_cesnet` | Kiểm chứng simulator bốn phần: (1) code ra đúng các ví dụ số trong kế hoạch; (2) mô phỏng từng gói tin ở utilization cố định rồi so trễ p95 với công thức; (3) như (2) trên 20 bước 10 phút thật; (4) bảo toàn tải, tất định theo seed. | màn hình; `results\check_sim\A_fw_cesnet\` |

### Output

```
Intra-step fluctuation: cesnet_agg23 (9,687 khung)
1) 9/9 ví dụ số OK (CT1–CT9)
2) utilization   p95 công thức   p95 từng gói   lệch    p95 nếu xử lý cố định (M/D/1)
   0.500         1.844 ms        1.871 ms       1.5%    0.939 ms
   0.845         5.947 ms        5.978 ms       0.5%    2.993 ms
   0.900         9.218 ms        9.135 ms       0.9%    4.728 ms
3) 20 bước (200 phút). Phút lệch < 10 %: 98.0% (cần >= 95 %). Lệch trung vị 1.5%, lệch p95 6.7%
4) OK  tải đến = tải phục vụ + tải bỏ  (lệch 0)
   OK  cùng seed cho cùng kết quả; khác seed thì khác; trễ tăng khi tải tăng; số instance trong [c_min, c_max]
KẾT LUẬN: ĐẠT
```

### Phân tích và ý nghĩa

- **Đạt**: lệch giữa công thức và mô phỏng từng gói tối đa 1,5 % (cần dưới 10 %); trên 200 phút tải thật, 98 % số phút lệch dưới 10 %.
- Công thức trễ p95 của M/M/1 (CT4): T95 = ln(20) ÷ (μ × (1 − ρ)), trong đó ρ là utilization. Ví dụ ρ = 0,8: 2,996 ÷ (3.250 × 0,2) = 4,6 ms, khớp hàng 0,8 của bảng. Khi ρ tiến tới 1, mẫu số tiến tới 0 nên trễ tăng vọt; đó là lý do phải để dư công suất.
- Cột M/D/1 (thời gian xử lý mỗi gói cố định, không ngẫu nhiên) cho trễ chỉ bằng một nửa. Firewall thật nằm giữa hai mô hình, nên simulator dùng M/M/1 là **bảo thủ**: vi phạm trong mọi bảng sau là cận trên. Điều này có lợi cho luận văn: nếu một policy tốt trong simulator thì ngoài đời không tệ hơn vì mô hình hàng đợi.
- Giới hạn: check-sim chỉ kiểm tra simulator **khớp với chính mô hình của nó**, chưa so với firewall thật. Đây là điểm hội đồng dễ hỏi.

### Đề xuất

| vấn đề | đề xuất | vì sao chọn cách này |
|---|---|---|
| Chưa so với VNF thật | Đo một firewall container nhỏ (nftables trong Docker, giới hạn 0,25 CPU) bằng máy phát gói (pktgen hoặc TRex) ở 5–6 mức tải, lấy μ và đường trễ p95 thật, so với cột "công thức". | Cách này rẻ nhất (một máy, vài giờ) và trả lời đúng câu hỏi "M/M/1 có quá bảo thủ không". Xin dữ liệu 5G3E cũng được nhưng phụ thuộc người khác trả lời. Chỉ nên làm nếu còn thời gian; luận văn vẫn đứng được nhờ lập luận "bảo thủ" ở trên. |
| AGG23 là tải của cả mạng, không phải từng institution | Ghi rõ trong phần giới hạn; TN6 quét ×1,5 và ×2 cho thấy kết luận có giữ không khi dao động trong 10 phút mạnh hơn. | Không có dữ liệu 1 phút theo institution, nên quét độ nhạy là cách duy nhất có trong tầm tay. |

## 6. Bước 4: môi trường Gym, baseline và bộ đánh giá

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu |
|---|---|---|
| `evaluate --scenario A_fw_cesnet --policies static threshold hpa oracle --split val` | Với mỗi institution × mỗi ngày của val set × mỗi seed, cho từng policy điều khiển simulator suốt một ngày (144 bước 10 phút). Cùng seed thì mọi policy gặp cùng tải, cùng dao động trong 10 phút và cùng startup time. | `results\A_fw_cesnet\val\episodes.csv` (mỗi dòng một ngày), `steps.parquet`, `meta.json` |
| `compare results\A_fw_cesnet\val` | Gộp thành bảng trung bình ± độ lệch qua seed, so từng ngày với hpa, vẽ Pareto, tự kiểm tra điều kiện đạt. | `summary_mean.csv`, `paired.csv`, `pareto.png` |
| `plot-day --run results\A_fw_cesnet\val --day 2024-05-02` | Vẽ một ngày của institution lớn nhất: tải, số instance cần, số instance mỗi policy cấp, % vi phạm từng bước. | `...\val\plots\day_2024-05-02_inst_0000.png` |

Thời gian: evaluate 2,6 phút (21 institution, 588 ngày, 4 policy, 5 seed = 11.760 episode).

### Output

| policy | vi phạm V̄ | packet loss | instance-hours/ngày | lần scale/ngày | đắt hơn oracle |
|---|---|---|---|---|---|
| static | 0,82 % | 1,25 % | 177,1 | 0,95 | +127 % |
| threshold | 10,37 % | 5,41 % | 74,7 | 7,7 | −4 % |
| hpa | 6,77 % | 4,27 % | 85,0 | 47,0 | +9 % |
| oracle | 0,33 % | 0,52 % | 78,2 | 33,5 | 0 |

```
So từng ngày với hpa:
  oracle vs hpa  vi phạm V̄   chênh -6.43 điểm %   tốt hơn ở 91% số ngày   p = 2.1e-98
  oracle vs hpa  instance-hours chênh -6.85        tốt hơn ở 73% số ngày   p = 8e-40
Kiểm tra thứ tự hợp lý: 9/9 OK
KẾT LUẬN: ĐẠT
```

Số này trùng với lần anh chạy trên máy anh (oracle 0,33 % / 78,16), nên simulator trong máy ảo của tôi và trên máy anh cho cùng kết quả.

![Một ngày của inst_0000](img/bao-cao-chay/p4_day_inst0000.png)

### Đọc các chỉ số

- **V̄ (vi phạm)**: tỉ lệ số phút trong ngày mà trễ p95 vượt 6 ms hoặc packet loss vượt 0,1 %, lấy trung bình qua mọi ngày. Ví dụ V̄ = 6,77 % nghĩa là trung bình mỗi ngày có khoảng 0,0677 × 1.440 ≈ 97 phút SLA bị vi phạm.
- **instance-hours/ngày**: tổng số giờ chạy của mọi instance trong một ngày, tức chi phí. 4 instance chạy 6 giờ = 24 instance-hours.
- **đắt hơn oracle**: chi phí so với oracle. Oracle biết trước tải 10 phút tới và cấp đúng số instance cần, nên là mốc "gần tối ưu".
- **p**: p-value của kiểm định cặp theo ngày. p < 0,05 nghĩa là khác biệt khó do may rủi.

### Phân tích và ý nghĩa

- **Đạt**: oracle vi phạm dưới 1 % và không policy nào vừa rẻ hơn vừa ít vi phạm hơn nó; static ít vi phạm nhưng đắt nhất; hpa và threshold rẻ nhưng vi phạm nhiều hơn oracle.
- **Khoảng trống cần lấp**: hpa tốn gần bằng oracle (+9 %) nhưng vi phạm gấp 20 lần (6,77 % so với 0,33 %). Hình một ngày cho thấy vì sao: tải nhảy lên xuống mạnh giữa hai bước 10 phút liền nhau (số instance cần đổi từ 10 lên 20 rồi về 10 trong nửa giờ). hpa chỉ thấy tải **sau** khi nó đã lên, nên luôn trễ một bước, và mỗi lần trễ là một khung 10 phút vi phạm. Đó chính là chỗ dự báo (bước 5) và RL (bước 6) có thể giúp.
- threshold rẻ hơn oracle 4 % nhưng vi phạm gấp 31 lần: nó under-provisioning, không phải "tốt hơn oracle".
- Oracle vẫn có 0,52 % packet loss vì (1) tải dao động trong 10 phút (AGG23) mà oracle chỉ biết trung bình 10 phút, (2) một số ngày tải vượt cả c_max (ví dụ inst_0236 có đỉnh gấp 39 lần trung bình). Đây là phần vi phạm không policy nào tránh được.
- Các seed cho kết quả gần như trùng nhau (± 0,01) vì baseline là luật cố định; độ lệch chỉ đến từ startup time ngẫu nhiên. So sánh theo cặp ngày (cùng institution, cùng ngày) mới là kiểm định có ý nghĩa ở đây.

### Đề xuất

Không có gì chưa đạt. Một điểm nên thêm vào báo cáo luận văn: tách kết quả theo cỡ institution (mục 9.2), vì vi phạm của hpa tập trung ở 4 institution lớn (14,5 % so với 3,9 % ở institution nhỏ).

## 7. Bước 5: forecaster

### Lệnh đã chạy

Các lệnh train và bench chạy ngày 02/11 và 07/11 trên máy 4 CPU của tôi (cùng dữ liệu thật). Forecaster không phụ thuộc AGG23 nên tôi dùng lại model và cache đã có. Lần này tôi chạy lại phần `evaluate` (có AGG23).

| lệnh | làm gì | output ở đâu | thời gian |
|---|---|---|---|
| `forecast-train --model tft_q` | Train TFT trên 219 institution (224 đủ dữ liệu trừ 5 unseen): mỗi epoch 300 batch × 128 window (144 bước nhìn lại, đoán 6 bước), giữ model tốt nhất trên val. | `runs\forecast\A_fw_cesnet\tft_q\best.ckpt`, `train_info.json` | 13 epoch, 20 phút |
| `forecast-train --model lstm_q` | Như trên với LSTM quantile cùng đầu vào. | `runs\forecast\A_fw_cesnet\lstm_q\` | 27 epoch, 11 phút |
| `forecast-bench --models naive season_day season_week holt_winters lstm_q tft_q` | Mỗi model đoán P10, P50, P90 của 6 bước tới tại mọi bước 10 phút của val set, cho 26 institution; chấm điểm theo số instance. | `results\forecast\A_fw_cesnet\bench_val.csv`, cache `<model>\pred_val.parquet` | |
| `forecast-explain --model tft_q` | Đọc weight chọn biến và attention của TFT trên các window val. | `results\forecast\A_fw_cesnet\tft_q\explain.json`, `explain.png` | |
| `forecast-bench --models tft_q season_day --split test` (và `--split train`) | Cache dự báo cho test (đánh giá) và train (quan sát khi train RL). | `pred_test.parquet`, `pred_train.parquet` | test 3 phút, train 37 phút |
| `evaluate --policies hpa fcast:season_week fcast:tft_q oracle --split val --out ...\val_fcast` rồi `compare` | Đem dự báo đi co giãn: `fcast:<model>` cấp đủ instance cho P90 dự báo của những bước tới. | `results\A_fw_cesnet\val_fcast\` | 3,5 phút |

### Output: sai số dự báo (val set, đơn vị instance)

| model | MAE (all) | MAE train | MAE unseen | pinball90 | cov90 | width |
|---|---|---|---|---|---|---|
| naive | 0,783 | 0,801 | 0,711 | 0,237 | 89,7 % | 2,09 |
| season_day | 0,998 | 1,031 | 0,863 | 0,317 | 90,1 % | 2,83 |
| season_week | 0,974 | 1,015 | 0,803 | 0,311 | 90,6 % | 2,93 |
| holt_winters | 0,709 | 0,727 | 0,632 | 0,225 | 90,2 % | 2,10 |
| lstm_q | 0,621 | 0,622 | 0,619 | 0,255 | 91,7 % | 2,51 |
| **tft_q** | **0,604** | **0,617** | **0,551** | **0,216** | **89,7 %** | **1,71** |

Trên test set: tft_q MAE 0,394, cov90 91,3 % (unseen 0,374); season_day 0,640.

Đọc các chỉ số:
- **MAE**: sai số trung bình của P50, quy ra số instance (sai 2.746 gói/s = sai 1 instance). MAE 0,6 nghĩa là trung bình đoán lệch khoảng 0,6 instance.
- **cov90**: tỉ lệ số lần tải thật ≤ P90 dự báo. Nếu P90 "đúng nghĩa" thì con số này phải gần 90 %.
- **pinball90**: điểm phạt cho P90. Đoán thấp hơn thật bị phạt nặng gấp 9 lần đoán cao hơn (vì P90 phải ít khi bị vượt). Thấp hơn là tốt.
- **width**: khoảng cách P90 − P10, tính bằng instance. Hẹp mà vẫn giữ cov90 ≈ 90 % là dự báo "tự tin đúng chỗ".

### Output: TFT dựa vào gì (forecast-explain)

```
encoder: ly 0.555, flows 0.192, hour_cos 0.069, hour_sin 0.068, school_break 0.045, holiday 0.032, dow_sin 0.026, dow_cos 0.014
calendar_weight encoder 0.253
attention_top_lag 140
```

![TFT explain](img/bao-cao-chay/p5_explain_tft_q.png)

### Output: đem dự báo đi co giãn (val set, có AGG23)

| policy | V̄ | instance-hours/ngày | lần scale/ngày | đắt hơn oracle |
|---|---|---|---|---|
| hpa | 6,77 % | 85,0 | 47,0 | +9 % |
| fcast:season_week | 2,67 % | 124,2 | 42,3 | +59 % |
| **fcast:tft_q** | **3,85 %** | **90,5** | **17,7** | **+16 %** |
| oracle | 0,33 % | 78,2 | 33,5 | 0 |

```
fcast:tft_q vs hpa  vi phạm V̄       chênh -2.91 điểm %   tốt hơn ở 70% số ngày, kém hơn ở 12%   p = 2.3e-49
fcast:tft_q vs hpa  instance-hours   chênh +5.51          (tức +6,5 %)                            p = 2.6e-18
```

### Phân tích và ý nghĩa

- **Đạt cả ba điều kiện**: tft_q có MAE thấp hơn season_week (0,60 so với 0,97); cov90 = 89,7 % (trong khoảng 85–95 %); calendar feature chiếm 25 % weight phần nhìn lại (khác 0).
- **TFT so với LSTM**: hai model gần bằng nhau về MAE trên institution đã thấy (0,617 so với 0,622). TFT hơn rõ ở hai chỗ quan trọng cho co giãn:
  - **P90 tốt hơn** (pinball90 0,216 so với 0,255; khoảng P10–P90 hẹp hơn 32 %). Policy co giãn dùng P90, không dùng P50, nên đây là chỗ đáng kể.
  - **institution chưa thấy**: TFT 0,551, LSTM 0,619; LSTM để P10–P90 rộng gấp 3 (cov90 99,1 %, tức "đoán cho chắc"), vì embedding của institution lạ chưa được train.
- **season_week và season_day thua cả naive** (lặp lại bước vừa rồi). Khớp với `daily_acf` thấp ở bước 1: tải CESNET ít lặp lại theo ngày.
- **explain**: TFT dựa nhiều nhất vào tải quá khứ (`ly`, 55 %) và số flow (19 %); calendar 25 %. Attention cao nhất ở lag 140 bước ≈ 23 giờ 20 phút, tức TFT nhìn "khoảng cùng giờ hôm qua" dù tương quan ngày trung bình thấp. Nó học được khi nào hôm qua có ích.
- **Dự báo có giúp co giãn**: fcast:tft_q giảm vi phạm từ 6,77 % xuống 3,85 % (giảm 43 %) với chi phí +6,5 % so với hpa, và scale ít hơn gần 3 lần (17,7 so với 47 lần/ngày). Theo cỡ institution, chỗ lợi nhất là institution lớn: V từ 14,5 % xuống 6,2 %.
- **Khoảng cách tới oracle còn lớn** (3,85 % so với 0,33 %). Lý do:
  1. Sai số dự báo còn khoảng 0,6 instance mỗi bước;
  2. fcast cấp theo P90, nên khoảng 10 % số bước tải vượt dự báo;
  3. luật fcast là luật cố định, không biết "lúc này nên cẩn thận hơn" (ví dụ khi vừa thấy một đỉnh). Đây là phần bước 6 (RL) được kỳ vọng lấp.
- season_week ít vi phạm hơn tft_q (2,67 %) nhưng chỉ vì nó đoán quá rộng (P90 cao), tốn hơn oracle 59 %. Không phải dự báo tốt hơn.

### Đề xuất

| vấn đề | đề xuất | vì sao chọn cách này |
|---|---|---|
| fcast:tft_q còn vi phạm 3,85 % | So cả đường Pareto theo quantile (P50, P70, P90, P95) thay vì một điểm P90; TN4 đã làm việc này (mục 9.4). | Một điểm đơn lẻ không cho biết fcast thua oracle vì dự báo kém hay vì chọn quantile thấp. Quét quantile tách được hai nguyên nhân mà không phải train lại gì. |
| P90 có thể chưa "đúng 90 %" ở từng institution | Hiệu chỉnh P90 online bằng conformal prediction (cộng thêm một khoảng bằng quantile của sai số gần đây của chính institution đó). | Đã có trong báo cáo nghiên cứu 12/10. Cách này không cần train lại TFT, đảm bảo coverage theo từng chuỗi, và rẻ khi chạy. Chỉ nên làm nếu TN4 cho thấy fcast vẫn thua RL khi so cùng mức chi phí. |
| LSTM yếu ở institution lạ | Embedding dropout cho LSTM (thỉnh thoảng thay embedding của institution bằng embedding "không biết" lúc train). | Sửa đúng nguyên nhân (embedding chưa train), so sánh TFT–LSTM công bằng hơn. Ưu tiên thấp: TFT đã là model chính. |
| Chưa so với TimesFM | Anh chạy `forecast-bench --models tft_q timesfm --every 6 --use-cache` trên máy anh (Hugging Face bị chặn ở máy ảo của tôi). | Hội đồng có thể hỏi "sao không dùng foundation model". Một dòng trong bảng TN1 trả lời câu này. |

## 8. Bước 6: agent RL

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu | thời gian (máy 4 CPU) |
|---|---|---|---|
| `train --scenario A_fw_cesnet --algo ppo --obs base --seeds 0 1 2 3 4 --jobs 3` | Train 5 agent PPO (5 seed), quan sát không có dự báo. Mỗi seed 500.000 bước (khoảng 3.470 ngày mô phỏng); cứ 25.000 bước chấm trên 63 ngày val cố định, giữ checkpoint có reward val cao nhất. `--jobs 3` chạy 3 seed song song. | `runs\rl\A_fw_cesnet\ppo-base\seed<k>\model_best.zip`, `val_curve.csv`, `train_info.json`, `tb\` (TensorBoard) | 18 phút |
| `train ... --obs fcast:tft_q ...` | Như trên, quan sát có thêm P50/P90 của TFT cho 3 bước tới. | `runs\rl\A_fw_cesnet\ppo-fcast-tft_q\...` | 14 phút |
| `evaluate --policies hpa fcast:tft_q oracle ppo:base ppo:fcast:tft_q --split val --out results\A_fw_cesnet\val_rl` rồi `compare` | Chạy các policy trên toàn bộ val set (588 ngày); seed k của evaluate dùng model train với seed k. | `results\A_fw_cesnet\val_rl\` | 12,5 phút |

Lệnh evaluate cuối không có trong kế hoạch. Tôi thêm vào để so PPO với các bước trước trên cùng 588 ngày (bản `train` chỉ chấm trên 63 ngày).

### Output: train

```
ppo:base
 seed  timesteps violation  inst_hours  reward converged
    0     475000     1.11%      136.61  -84.00        có
    1     425000     1.24%      129.56  -83.67        có
    2     500000     1.42%      128.43  -84.75        có
    3     400000     1.24%      132.67  -85.30        có
    4     450000     1.26%      130.68  -84.18      chưa
  threshold trên cùng 63 ngày val: V 10.28%, 75.68 instance-hours, reward -188.36
  hpa       trên cùng 63 ngày val: V 6.42%, 86.20 instance-hours, reward -143.52
  OK  4/5 seed hội tụ (cần ít nhất 4)
  OK  reward val trung bình -84.38 không kém threshold (-188.36)
KẾT LUẬN: ĐẠT

ppo:fcast:tft_q
 seed  timesteps violation  inst_hours  reward converged
    0     502272     1.04%      142.24  -86.61        có
    1     325000     0.98%      142.43  -86.19        có
    2     500000     1.16%      137.60  -84.13        có
    3     500000     1.62%      128.97  -87.97      chưa
    4     475000     1.54%      124.48  -83.86        có
  OK  4/5 seed hội tụ;  OK  reward val trung bình -85.75 không kém threshold
KẾT LUẬN: ĐẠT
```

(`timesteps` là bước của checkpoint được chọn.)

### Output: evaluate trên toàn bộ val set

| policy | V̄ | instance-hours/ngày | lần scale/ngày | over-provisioning O | đắt hơn oracle |
|---|---|---|---|---|---|
| hpa | 6,77 % | 85,0 | 47,0 | 21 % | +9 % |
| fcast:tft_q | 3,85 % | 90,5 | 17,7 | 26 % | +16 % |
| ppo:base | 1,46 ± 0,13 % | 131,9 ± 5,4 | 15,4 | 78 % | +69 % |
| ppo:fcast:tft_q | 1,35 ± 0,12 % | 136,6 ± 3,9 | 23,5 | 82 % | +75 % |
| oracle | 0,33 % | 78,2 | 33,5 | 10 % | 0 |

So PPO có và không có dự báo (kiểm định Welch qua 5 seed, mỗi seed là một lần train riêng): V̄ 1,35 % so với 1,46 % (p = 0,20); instance-hours 136,6 so với 131,9 (p = 0,15). **Không khác biệt có ý nghĩa.**

Theo cỡ institution (đắt hơn oracle):

| cỡ | hpa | fcast:tft_q | ppo:base | ppo:fcast:tft_q |
|---|---|---|---|---|
| nhỏ (c_max ≤ 6, 11 institution) | +2 % | +4 % | +46 % | +47 % |
| vừa (7–15, 6 institution) | +10 % | +17 % | +78 % | +83 % |
| lớn (> 15, 4 institution) | +11 % | +20 % | +73 % | +82 % |

### Đọc các chỉ số

- **reward** (CT13), tính cho mỗi bước 10 phút rồi cộng cả ngày:

  r = −( w_v × V + w_c × c ÷ c_max + w_s × |a| )

  | ký hiệu | nghĩa | mặc định |
  |---|---|---|
  | V | tỉ lệ phút vi phạm trong bước (0 đến 1) | |
  | c | số instance tính tiền trong bước | |
  | c_max | số instance tối đa của institution đó (1,5 × đỉnh) | 2 đến 39 |
  | \|a\| | số instance thêm hoặc bớt | |
  | w_v, w_c, w_s | weight của vi phạm, chi phí, thao tác | 10; 1; 0,05 |

  Ví dụ một bước của institution có c_max = 25, đang chạy 10 instance, 1 phút trong 10 phút bị vi phạm (V = 0,1), không đổi số instance: r = −(10 × 0,1 + 1 × 10 ÷ 25 + 0) = −(1 + 0,4) = −1,4.
- **hội tụ**: reward trung bình 20 % episode cuối cao hơn 20 % đầu (có học), và 10 % cuối lệch 10 % trước đó không quá 5 % (đã đi ngang).
- **over-provisioning O**: phần instance cấp thừa so với số cần thật, cộng cả ngày, chia cho tổng số cần. O = 78 % nghĩa là cấp thừa gần 4/5 so với cần.

### Phân tích và ý nghĩa

- **Đạt theo tiêu chí kế hoạch**: cả hai cấu hình có 4/5 seed hội tụ; reward val (−84 đến −86) tốt hơn hẳn threshold (−188) và hpa (−144).
- **PPO học được điều quan trọng nhất**: vi phạm giảm từ 6,77 % (hpa) xuống 1,4 %, ít hơn 4,7 lần, ở 88 % số ngày. Nó cũng scale ít hơn hpa 2–3 lần, tức ổn định hơn.
- **Nhưng PPO đắt**: hơn oracle 69–75 %, cấp thừa 78–82 %. Nếu hội đồng hỏi "PPO tốt hơn hpa không", câu trả lời đúng hiện nay là "không so được trực tiếp": PPO nằm ở một chỗ khác trên đường đánh đổi (ít vi phạm, nhiều tiền), không đè bẹp hpa ở cả hai chỉ số.
- **Nguyên nhân thứ nhất: reward bảo nó như vậy.** Agent tối đa reward, và reward hiện tại "định giá" một phút vi phạm rất cao so với một instance:
  - Một phút vi phạm (V = 0,1 trong một bước) bị phạt w_v × 0,1 = 1.
  - Thêm một instance trong một bước tốn w_c ÷ c_max. Ở institution có c_max = 25 là 0,04.
  - Vậy để tránh 1 phút vi phạm, agent sẵn lòng trả tới 1 ÷ 0,04 = 25 instance-bước = 25 × 10 phút ≈ **4,2 instance-hours**. Ở institution có c_max = 3, cái giá chấp nhận chỉ là 0,5 instance-hours.

  Hai hệ quả: (1) agent để dư nhiều; (2) "giá" một phút vi phạm khác nhau tùy institution, trong khi bảng đánh giá cộng instance-hours của mọi institution như nhau. Bảng theo cỡ khớp với giải thích này: PPO đắt hơn oracle +46 % ở institution nhỏ nhưng +73–83 % ở institution vừa và lớn, nơi chiếm 82 % tổng chi phí.
- **Nguyên nhân thứ hai: agent không đuổi kịp tải.** Mỗi bước agent chỉ được thêm hoặc bớt tối đa 2 instance. Ở 4 institution lớn, số instance cần thật đổi hơn 2 trong một bước ở 11–42 % số bước. Agent vì vậy phải để dư sẵn, nếu không sẽ vi phạm mỗi khi tải nhảy. hpa, fcast và oracle không bị giới hạn này. TN4 xác nhận điều này: giảm w_v xuống 2 chỉ làm PPO rẻ đi một phần (mục 9.4), tức reward không phải nguyên nhân duy nhất. Số liệu chi tiết ở mục 10.1.
- **Dự báo không giúp PPO** (p = 0,20). Đây là câu trả lời tạm cho RQ1 và nó âm. Giải thích hợp lý: khi đã để dư khoảng 80 %, agent không cần biết trước tải 30 phút tới; dự báo chỉ có giá trị khi phải chạy sát. Hơn nữa, với giới hạn ±2 instance mỗi bước, biết trước tải sẽ tăng mạnh cũng không giúp được bao nhiêu. Kết luận RQ1 cho PPO chỉ đáng tin sau khi sửa hai nguyên nhân trên.
- **Seed không hội tụ** ở cả hai cấu hình đều vì reward **vẫn đang tăng** ở 500.000 bước (ppo:base seed 4: −89,6 lên −84,6, tăng 5,8 %, quá ngưỡng 5 %), không phải vì dao động hay hỏng. Agent chưa học xong.

### Đề xuất

| vấn đề | đề xuất | vì sao chọn cách này |
|---|---|---|
| PPO cấp thừa ~80 % | Đổi action sang "chọn hệ số an toàn" (10.1), rồi viết reward theo tiền phạt SLA chung (10.2), rồi chạy `ppo_lag` (10.3). TN4 (quét w_v) đã chạy, xem 9.4. | Lý do chọn từng cách ở mục 10. Tóm tắt: quét w_v chỉ dời điểm làm việc của PPO, không sửa được hai nguyên nhân trên. |
| Dự báo chưa giúp PPO | Kiểm tra lại sau 10.1–10.2, thêm `ppo:fcast:perfect` để biết trần lợi ích của dự báo (10.4). | Tách được lỗi do dự báo hay do cách agent dùng dự báo. |
| 1/5 seed chưa hội tụ | Tăng số bước lên 1.000.000 cho bản chính (`--timesteps 1000000`), hoặc dùng val_curve để kiểm tra hội tụ thay vì reward train. | Đường val cho thấy reward vẫn đang lên, nên nhiều bước hơn là cách sửa trực tiếp nhất (thêm khoảng 7 phút mỗi seed). Không cần đổi hyperparameter. |

## 9. Bước 7: thí nghiệm TN1–TN6 và lệnh report

### Lệnh đã chạy

| lệnh | làm gì | output ở đâu |
|---|---|---|
| `run-exp configs\experiments\tnX.yaml` | Chạy trọn một thí nghiệm theo file cấu hình: train model nếu chưa có, rồi evaluate với các policy, seed và tham số quét ghi trong file. Bước đã xong thì bỏ qua (train), còn evaluate thì chạy lại. | `results\experiments\tnX_...\`, kèm `manifest.json` ghi commit, cấu hình và thời gian từng bước |
| `report --out reports\thesis` | Gom mọi thí nghiệm đã chạy thành bảng Markdown, CSV và hình PNG cho luận văn. Mất 2 giây. | `reports\thesis\README.md` (mục lục), `tnX_....md/.csv/.png` |

Tôi chạy theo thứ tự TN4, TN2, TN5, TN3, TN6, TN1 (TN4 trước vì nó kiểm tra trực tiếp vấn đề "PPO đắt" của bước 6), rồi `report`.

**Đánh giá chung bước 7: đạt một phần.**
- Có đủ 6 báo cáo, và mọi số trong báo cáo này lấy từ đó.
- TN2 mới chạy bản rút gọn (7 policy). Bản đầy đủ cần train thêm 5 cấu hình RL (khoảng 3–4 giờ máy).
- Scenario B và C chưa có dữ liệu nên chưa có cột của chúng.

### 9.1 TN1: so sánh forecaster trên test set

**Lệnh**: `run-exp tn1_forecast`.
- tft_q và lstm_q đã train nên được bỏ qua.
- Train mới `tft_q_nocal`: TFT bỏ hết calendar feature (giờ, thứ, ngày lễ, nghỉ hè), chỉ còn chỉ số thời gian tương đối. 14 epoch, 43 phút.
- Rồi `forecast-bench` 7 model trên test set, và `forecast-explain` cho tft_q và tft_q_nocal.
- Tổng 49 phút. Kết quả ở `results\experiments\tn1_forecast\`.

Lần chạy đầu bị dừng giữa lúc train tft_q_nocal (máy ảo của tôi giới hạn 2 giờ cho một lệnh nền); tôi chạy lại từ đầu.

**Output** (test set, 26 institution, đơn vị instance):

| model | MAE all | MAE train | MAE unseen | pinball90 | cov90 | cov10 | width |
|---|---|---|---|---|---|---|---|
| naive | 0,523 | 0,530 | 0,491 | 0,162 | 91,8 % | 8,3 % | 1,67 |
| season_day | 0,640 | 0,648 | 0,609 | 0,202 | 92,8 % | 7,8 % | 2,26 |
| season_week | 0,801 | 0,810 | 0,760 | 0,235 | 92,4 % | 13,0 % | 2,46 |
| holt_winters | 0,504 | 0,514 | 0,466 | 0,158 | 92,3 % | 9,4 % | 1,67 |
| lstm_q | 0,428 | 0,432 | 0,413 | 0,189 | 93,1 % | 7,3 % | 2,03 |
| **tft_q** | **0,394** | **0,399** | **0,374** | 0,144 | 91,3 % | 13,3 % | **1,25** |
| tft_q_nocal | 0,418 | 0,424 | 0,393 | **0,143** | 91,2 % | 5,0 % | 1,39 |

`cov10` là tỉ lệ số lần tải thật ≤ P10. Lý tưởng là 10 %.

explain của tft_q_nocal: tải quá khứ 57 %, số flow 23 %, chỉ số thời gian 20 %; attention cao nhất vẫn ở lag 139 (khoảng 23 giờ trước).

**Phân tích**:
- **TFT tốt nhất trên test**, cả đã thấy lẫn unseen; thứ tự giống val (bước 5). Kết quả bước 5 vì vậy không phải do may với val set.
- **Calendar giúp P50, không giúp P90**: bỏ calendar làm MAE tăng 6 % (0,394 lên 0,418) nhưng pinball90 gần như không đổi (0,144 so với 0,143). Lý do khả dĩ: calendar giúp đoán "mức thường ngày", còn đỉnh (thứ quyết định P90) thì đến bất chợt, không theo lịch. Với bài toán co giãn, vốn dùng P90, calendar vì vậy có ích ít hơn con số 25 % weight gợi ý. Đây là một điểm đáng viết trong luận văn: weight cao trong explain không có nghĩa là có ích cho quyết định cuối.
- Không có calendar, TFT tự học "cùng giờ hôm qua" bằng attention (đỉnh vẫn ở lag 139). Tức thông tin chu kỳ ngày có thể lấy thẳng từ tải quá khứ.
- **P10 của tft_q chưa chuẩn**: cov10 = 13,3 %, tức P10 hơi cao. Không ảnh hưởng tới co giãn (chỉ dùng P50 và P90), nhưng nên ghi lại.
- Trên test, mọi model có sai số thấp hơn trên val (tft_q 0,39 so với 0,60). Test là mùa hè, tải thấp hơn nên sai số tính bằng instance nhỏ hơn. Chỉ so các model trong cùng một tập.

**Đề xuất**:

| vấn đề | đề xuất | vì sao |
|---|---|---|
| Calendar không làm P90 tốt hơn | Giữ tft_q làm model chính (P50 tốt hơn, P90 bằng). Trong luận văn, báo cáo cả MAE lẫn pinball90, và nói rõ chỉ số nào quan trọng cho co giãn. | Trả lời trước câu hỏi "calendar có cần không" bằng số liệu. Không cần làm gì thêm. |
| Chưa có TimesFM | Anh chạy trên máy anh (mục 11). | Hugging Face bị chặn ở máy ảo của tôi. |

### 9.2 TN2: so sánh các policy trên test set

**Lệnh**: `run-exp tn2_lite.yaml`.

Đây là bản rút gọn của `tn2_main`: chỉ phần `evaluate` trên test set (21 institution, 1.155 ngày, 5 seed = 40.425 episode), với 7 policy đã có model. Mất 49 phút.

Bản đầy đủ train thêm 5 cấu hình RL × 5 seed: `ppo:fcast:lstm_q`, `ppo:fcast:perfect`, `dqn`, `a2c`, `ppo_lag`. Phần đó cần thêm khoảng 3–4 giờ máy. Anh chạy trên máy anh (mục 11).

**Output**:

| policy | V̄ | packet loss | instance-hours/ngày | lần scale/ngày | O (cấp thừa) |
|---|---|---|---|---|---|
| static | 1,40 % | 1,28 % | 177,1 | 1,0 | 242 % |
| threshold | 8,39 % | 5,04 % | 53,4 | 5,4 | 8 % |
| hpa | 5,90 % | 4,23 % | 60,0 | 36,1 | 16 % |
| oracle | 0,68 % | 0,27 % | 56,2 | 25,1 | 8 % |
| fcast:tft_q | 3,17 % | 3,60 % | 66,5 | 11,1 | 24 % |
| ppo:base | 1,48 ± 0,09 % | 2,34 % | 102,9 ± 5,4 | 16,2 | 81 % |
| ppo:fcast:tft_q | 1,46 ± 0,10 % | 2,34 % | 104,6 ± 4,1 | 22,5 | 83 % |

So từng ngày với hpa: fcast:tft_q ít vi phạm hơn ở 57 % số ngày (kém hơn ở 9 %); PPO ít vi phạm hơn ở 79 % số ngày nhưng đắt hơn ở 93 % số ngày. ppo:fcast:tft_q so với ppo:base (Welch qua 5 seed): V̄ p = 0,78, instance-hours p = 0,59, **không khác nhau**.

Theo cỡ institution (V̄ / đắt hơn oracle):

| cỡ | hpa | fcast:tft_q | ppo:fcast:tft_q | oracle |
|---|---|---|---|---|
| nhỏ (11) | 3,24 % / 0 % | 2,89 % / 0 % | 2,12 % / +30 % | 1,23 % |
| vừa (6) | 6,17 % / +6 % | 2,71 % / +20 % | 0,66 % / +102 % | 0,09 % |
| lớn (4) | 12,80 % / +11 % | 4,62 % / +26 % | 0,86 % / +107 % | 0,04 % |

**Phân tích**: thứ tự trên test giống trên val (bước 4–6), nên kết quả không phụ thuộc vào việc chọn checkpoint trên val:
- fcast:tft_q giảm vi phạm của hpa gần một nửa, với chi phí +11 %.
- PPO giảm 4 lần nhưng chi phí hơn hpa 72–74 %.
- Dự báo không làm PPO khác đi.

Ở institution lớn, fcast giảm vi phạm của hpa từ 12,8 % xuống 4,6 %. Đây là nhóm có ích nhất cho dự báo, vì tải đổi nhanh theo số instance.

### 9.3 TN3: lợi ích của dự báo theo startup time (RQ3)

**Lệnh**: `run-exp tn3_startup`: evaluate 6 policy trên test (5 seed) với startup time trung vị 0, 1, 2, 5, 10 phút (gốc 30 giây). Lần chạy đầu bị dừng sau 3 mức (giới hạn 2 giờ). Tôi chạy nốt hai mức 5 và 10 phút bằng `evaluate --set startup_s=300` và `--set startup_s=600`, cùng policy và seed, rồi ghép lại. Tổng khoảng 2 giờ 20 phút máy.

**Output** (từ lệnh `report`):

| startup (phút) | hpa V̄ | fcast:tft_q V̄ | ppo:fcast:tft_q V̄ | oracle V̄ | lợi ích fcast so với hpa (điểm %) |
|---|---|---|---|---|---|
| 0 | 5,84 % | 3,21 % | 1,46 % | 0,68 % | +2,63 |
| 1 | 6,01 % | 3,18 % | 1,47 % | 0,68 % | +2,83 |
| 2 | 6,20 % | 3,20 % | 1,48 % | 0,68 % | +3,00 |
| 5 | 6,73 % | 3,26 % | 1,51 % | 0,94 % | +3,47 |
| 10 | 7,46 % | 3,31 % | 1,53 % | 1,03 % | +4,15 |

Chi phí gần như không đổi theo startup (hpa 59,9 lên 60,9; fcast 66,1 lên 66,7). Ở mức 10 phút, `compare` báo một dòng SAI: "oracle vi phạm 1,03 % ≥ 1 %". Đó là điều kiện của bước 4 áp cho startup gốc, không phải lỗi.

![TN3](img/bao-cao-chay/tn3_startup.png)

**Phân tích**:
- **Khởi động càng chậm, dự báo càng có giá trị**: lợi ích của fcast so với hpa tăng từ 2,6 lên 4,2 điểm %. hpa chỉ thêm instance sau khi tải đã lên, nên phải chờ thêm startup time mới có instance; fcast thêm từ trước. Đây là câu trả lời cho RQ3, và là kết quả rõ nhất của luận văn hiện nay về giá trị của dự báo.
- **Mức tăng nhỏ** (hpa từ 5,8 lên 7,5 % khi startup từ 0 lên 10 phút) vì bước điều khiển đã là 10 phút: startup 5 phút là nửa bước, chưa phải chuyện lớn. Với máy ảo khởi động 2–4 phút (`fw_t2micro`), hoặc với bước 1 phút (scenario C), lợi ích của dự báo sẽ lớn hơn.
- PPO gần như không bị ảnh hưởng (1,46 lên 1,53 %), vì nó đã để dư khoảng 80 % (mục 8). Không phải vì nó "dự đoán" giỏi.

**Đề xuất**:

| vấn đề | đề xuất | vì sao |
|---|---|---|
| Bước 10 phút che bớt tác dụng của startup | Chạy TN3 trên `A_t2micro_check` (máy ảo, startup trung vị 2 phút, p90 4 phút) và quét tới 20–30 phút (gồm cả trường hợp cần khởi động máy ảo mới hoàn toàn). | Không cần dữ liệu mới: scenario đã có. Mở rộng khoảng quét cho thấy rõ xu hướng, và gần với thực tế VNF trên máy ảo hơn. |

### 9.4 TN4: đánh đổi chi phí và vi phạm (đường Pareto)

**Lệnh**: `run-exp configs\experiments\tn4_pareto.yaml`.
- Train thêm 4 cấu hình `ppo:fcast:tft_q@wv2`, `@wv5`, `@wv20`, `@wv50` (w_v = 2, 5, 20, 50; mỗi cái 3 seed, tổng 12 lần train).
- Evaluate trên test set (3 seed) 15 policy: hpa với ρ* từ 0,5 đến 0,9, fcast:tft_q với P50/P70/P90/P95, PPO với 5 mức w_v, và oracle.
- Thời gian: 69 phút. Kết quả ở `results\experiments\tn4_pareto\`.

Tôi chạy thêm một lệnh ngoài kế hoạch, để hai đầu đường cong gặp nhau:

`evaluate --policies fcast:tft_q:p97 fcast:tft_q:p99 hpa:0.4 hpa:0.3 --split test --seeds 3`

Lý do: với các mức trong file cấu hình, fcast và hpa không xuống được vùng vi phạm thấp nơi PPO nằm. Lệnh này mất 4 phút.

**Output** (test set, trung bình 3 seed):

| policy | tham số | V̄ | instance-hours/ngày |
|---|---|---|---|
| oracle | | 0,68 % | 56,2 |
| hpa | ρ* = 0,9 / 0,7 / 0,5 / 0,4 / 0,3 | 15,96 / 8,59 / 3,99 / 2,73 / 1,87 % | 45,8 / 53,9 / 68,6 / 81,4 / 102,1 |
| fcast:tft_q | P50 / P70 / P90 / P95 / P97 / P99 | 10,56 / 5,75 / 3,17 / 2,59 / 2,32 / 1,92 % | 47,4 / 55,0 / 66,5 / 72,1 / 75,8 / 82,9 |
| ppo:fcast:tft_q | w_v = 2 / 5 / 10 / 20 / 50 | 3,00 / 1,93 / 1,43 / 1,20 / 0,91 % | 72,5 / 88,7 / 104,9 / 123,7 / 163,9 |

Mọi lần train ở TN4 đều hội tụ, trừ 1/3 seed của w_v = 50.

![TN4 Pareto](img/bao-cao-chay/tn4_pareto.png)

**Cách đọc hình**: trục ngang là chi phí, trục dọc là vi phạm, cả hai càng thấp càng tốt, nên càng gần góc dưới trái càng tốt. Mỗi đường là một phương pháp với các mức tham số khác nhau. Một đường nằm hoàn toàn dưới và trái đường kia là tốt hơn ở **mọi** mức đánh đổi.

**Phân tích**:

- **Đường fcast:tft_q nằm dưới đường hpa ở mọi mức.** Ví dụ, ở cùng vi phạm khoảng 1,9 %:
  - fcast P99 tốn 82,9 instance-hours/ngày;
  - hpa ρ* = 0,3 tốn 102,1, tức đắt hơn 23 %.

  Đây là bằng chứng rõ nhất của luận văn hiện nay cho RQ1 (dự báo có giúp không): **có**, khi dự báo được dùng trong một luật co giãn.
- **Đường PPO nằm dưới hpa nhưng trên fcast**, ở mọi chỗ hai đường cùng có số liệu:
  - Cùng vi phạm 1,9 %: PPO w_v = 5 tốn 88,7, fcast P99 tốn 82,9. PPO đắt hơn 7 %.
  - Gần 3 %: PPO w_v = 2 (3,00 %, 72,5) bị fcast P95 vượt ở **cả hai** chỉ số (2,59 %, 72,1).

  Tức là hiện tại **PPO chưa thắng được một luật đơn giản dùng chung dự báo TFT**.
- **PPO chỉ có mặt ở vùng vi phạm rất thấp** (0,9–1,4 %), nơi fcast không với tới, vì quantile cao hơn P99 không còn giúp mấy. Nếu nhà mạng cần SLA rất chặt thì PPO là lựa chọn duy nhất trong ba cách, nhưng phải trả gấp 2–3 lần oracle.
- **Giảm w_v không làm PPO rẻ đi bao nhiêu**: từ w_v = 10 xuống 2, chi phí chỉ giảm từ 104,9 xuống 72,5, vẫn đắt hơn oracle 29 %. Nếu chỉ do reward thì ở w_v = 2 agent phải chọn được chi phí gần hpa. Phải có nguyên nhân thứ hai (mục 10.1: action ±2 quá hẹp).
- Trên test set, oracle vi phạm 0,68 % và tốn 56 instance-hours/ngày. Cả hai khác val (0,33 %, 78), vì test là mùa hè (20/05–15/07, có nghỉ hè): tải thấp hơn. Vi phạm của oracle trên test gần như nằm hết ở các institution nhỏ: 1,23 % ở nhóm c_max ≤ 6, so với 0,04–0,09 % ở nhóm vừa và lớn (bảng theo cỡ ở mục 9.2). Nhiều khả năng ở đó đỉnh tải mùa hè vượt c_max (c_max chỉ có 2–6 và tính từ train set), hoặc dao động trong 10 phút lớn so với 1–2 instance. Đó là phần vi phạm mà policy nào cũng khó tránh. Vì vậy chỉ nên so các policy **trong cùng một tập**, không so số của val với số của test.

**Ý nghĩa cho bài toán**: kết luận "PPO tốt hơn baseline" (điều đạt của bước 6) chỉ đúng khi so với hpa và threshold. So với fcast:tft_q trên đường Pareto, PPO hiện chưa thắng. Trước khi viết chương kết quả, cần làm các cải tiến ở mục 10.1.

### 9.5 TN5: institution chưa thấy (RQ4)

**Lệnh**: `run-exp tn5_generalize`: evaluate 6 policy trên test set, một lần với 21 institution đã train, một lần với 5 institution unseen (TFT và PPO chưa từng thấy). Mất 46 phút. Bảng nhóm train trùng với TN2.

**Output**:

| policy | V̄ train → unseen | instance-hours/ngày train → unseen |
|---|---|---|
| threshold | 8,39 → 11,63 % | 53,4 → 52,9 |
| hpa | 5,90 → 6,90 % | 60,0 → 60,6 |
| oracle | 0,68 → 0,05 % | 56,2 → 56,0 |
| fcast:tft_q | 3,17 → 2,96 % | 66,5 → 67,1 |
| ppo:base | 1,48 → 0,74 % | 102,9 → 106,7 |
| ppo:fcast:tft_q | 1,46 → 0,68 % | 104,6 → 108,3 |

**Phân tích**:
- **Không thấy suy giảm** khi ra ngoài train set: fcast và PPO vi phạm bằng hoặc ít hơn ở institution unseen, chi phí tương đương. Khớp với bước 5: MAE của TFT ở unseen (0,37) còn thấp hơn ở train (0,40).
- Nhưng **chưa đủ để kết luận mạnh**: chỉ có 5 institution unseen, và oracle gần như không vi phạm ở đó (0,05 %). Tức 5 institution này "dễ" hơn nhóm train (không có kiểu đỉnh vượt c_max như nhóm nhỏ ở TN2). Hội đồng có thể hỏi "unseen có đại diện không".

**Đề xuất**:

| vấn đề | đề xuất | vì sao |
|---|---|---|
| Chỉ 5 institution unseen, lại dễ | Thêm chuỗi unseen từ mức `institution_subnets` của CESNET-TS24, hoặc chia lại train/unseen theo kiểu cross-validation (5 lần, mỗi lần giữ ra 5 institution khác nhau). | Cross-validation dùng đúng dữ liệu đang có, không cần tải gì mới, và cho khoảng tin cậy thay vì một con số. Chi phí là train lại TFT và PPO 5 lần, nên chỉ làm cho cấu hình chính (`ppo:fcast:tft_q`). |
| Chưa có tập ngoài CESNET | Telecom Italia và CESNET-TS26 vẫn chưa có (kế hoạch ghi tùy chọn). Nếu cần: dùng WorldCup98 hoặc NAB đã chuyển sẵn trong `ExternalDatasets` làm tập "khác miền", chỉ evaluate, không train lại. | Dữ liệu đã có sẵn trên máy anh. Đó là tải web chứ không phải NFV, nên chỉ dùng để nói "agent không sụp khi tải có hình dạng khác", không dùng làm kết quả chính. |

### 9.6 TN6: độ nhạy theo giả định

**Lệnh**: `run-exp tn6_sensitivity`: evaluate 5 policy trên test (3 seed) ở 7 "thế giới":
- base;
- μ thật bằng 0,8 và 1,2 lần μ khai báo (policy không biết);
- dao động trong 10 phút × 1,5 và × 2;
- SLA 4 ms và 12 ms (gốc 6 ms).

Mất 98 phút.

**Output** (V̄ / instance-hours mỗi ngày):

| thế giới | threshold | hpa | oracle | fcast:tft_q | ppo:fcast:tft_q |
|---|---|---|---|---|---|
| base | 8,39 % / 53,4 | 5,90 % / 60,0 | 0,68 % / 56,2 | 3,17 % / 66,5 | 1,43 % / 104,9 |
| μ × 0,8 | 11,94 % / 62,0 | 8,38 % / 70,7 | **18,04 %** / 56,2 | 7,61 % / 66,5 | 2,55 % / 114,3 |
| μ × 1,2 | 6,18 % / 47,5 | 4,32 % / 52,9 | 0,13 % / 56,2 | 1,50 % / 66,5 | 0,69 % / 98,3 |
| dao động × 1,5 | 8,46 % / 53,4 | 5,97 % / 60,0 | 0,68 % / 57,5 | 3,06 % / 67,6 | 1,44 % / 105,0 |
| dao động × 2 | 8,57 % / 53,4 | 6,06 % / 60,0 | 0,68 % / 58,8 | 2,96 % / 68,9 | 1,45 % / 105,1 |
| SLA 4 ms | 11,74 % / 53,6 | 8,27 % / 60,0 | 0,97 % / 60,2 | 3,65 % / 71,6 | 1,93 % / 107,7 |
| SLA 12 ms | 6,11 % / 53,2 | 4,34 % / 59,9 | 0,40 % / 52,9 | 2,78 % / 62,2 | 1,05 % / 102,2 |

![TN6](img/bao-cao-chay/tn6_sensitivity.png)

**Phân tích**:
- **Thứ tự giữa các policy giữ nguyên** trong mọi thế giới: threshold vi phạm nhiều nhất, rồi hpa, fcast, PPO. Ngoại lệ duy nhất là oracle khi μ thật thấp hơn khai báo. Vậy kết luận chính bền với các giả định μ, D và dao động trong 10 phút.
- **μ × 0,8 làm oracle sụp** (0,68 % lên 18 %), tệ hơn cả threshold. Oracle và fcast tính số instance từ μ khai báo nên cấp thiếu đúng 20 %, và chúng không có cơ chế nào nhận ra điều đó. hpa và threshold đo utilization thật nên tự sửa một phần. PPO bền nhất (2,55 %) nhờ để dư nhiều và nhờ được train với μ ngẫu nhiên ±15 % (domain randomization). Đây là một luận điểm tốt cho RL trong luận văn: **policy học được bền hơn với sai số mô hình**, còn policy dựa trên công thức thì không.
- **Dao động trong 10 phút gần như không ảnh hưởng** (×2 chỉ làm hpa tăng 0,16 điểm %). Lý do: AGG23 là tải của cả mạng CESNET2, cộng của hàng trăm institution nên rất mượt. Dù nhân đôi, dao động vẫn nhỏ. Tải một institution trong 10 phút chắc chắn dao động mạnh hơn thế, nên TN6 có thể đánh giá thấp vai trò của dao động.
- **SLA chặt (4 ms)** làm mọi policy vi phạm nhiều hơn, nhưng fcast và PPO tăng ít hơn hpa: 3,2 lên 3,7 % và 1,4 lên 1,9 %, so với hpa 5,9 lên 8,3 %.

**Đề xuất**:

| vấn đề | đề xuất | vì sao |
|---|---|---|
| fcast và oracle không bền khi μ sai | Thêm vào luật fcast một vòng phản hồi nhỏ: nếu utilization đo được của bước trước vượt ρ_SLA thì tăng hệ số an toàn, và giảm dần khi ổn. Tức là ước lượng lại μ online. | Đây là cách nhà mạng thật làm (đo rồi chỉnh), sửa đúng chỗ yếu mà TN6 chỉ ra, và làm cho so sánh RL với baseline công bằng hơn. Không cần train lại gì. |
| Dao động trong 10 phút có thể bị đánh giá thấp | Quét mạnh hơn (× 4, × 8) để tìm ngưỡng mà thứ tự policy bắt đầu đổi. Ghi rõ trong phần giới hạn rằng AGG23 là tải cả mạng. | Không có dữ liệu 1 phút cho từng institution (CESNET-TS24 chỉ có 10 phút), nên quét mạnh hơn là cách duy nhất trong tầm tay. Nó không cần dữ liệu mới, chỉ thêm hai mức vào `tn6_sensitivity.yaml`. |

## 10. Tổng hợp: chỗ chưa đạt và đề xuất cải thiện

Xếp theo mức ảnh hưởng tới kết luận của luận văn. Mục 10.1 và 10.2 quan trọng nhất: chúng quyết định câu trả lời cho câu hỏi chính "RL có tốt hơn cách đơn giản không".

### 10.1 Action của agent quá hẹp (ưu tiên 1)

**Vấn đề.** Agent chỉ được thêm hoặc bớt tối đa 2 instance mỗi bước 10 phút (action −2, −1, 0, +1, +2). Tôi đếm trên train set: số instance cần thật đổi hơn 2 trong một bước ở

| institution | c_max | % số bước cần đổi > 2 | % số bước cần đổi > 4 |
|---|---|---|---|
| nhỏ (11 institution) | ≤ 6 | 0–1,2 % | 0–0,1 % |
| inst_0061 | 15 | 7,2 % | 2,7 % |
| inst_0048 | 23 | 16,5 % | 5,4 % |
| inst_0000 | 27 | 11,0 % | 2,0 % |
| inst_0002 | 36 | **42,2 %** | 19,9 % |
| inst_0049 | 39 | **28,4 %** | 14,0 % |

Ở institution lớn, agent không thể đuổi kịp tải, nên cách duy nhất để ít vi phạm là **để dư sẵn**. Điều này giải thích ba quan sát cùng lúc:
1. PPO đắt nhất ở institution lớn;
2. giảm w_v xuống 2 cũng không làm PPO rẻ được như hpa;
3. dự báo không giúp PPO: biết trước tải sẽ lên 10 instance cũng vô ích nếu mỗi bước chỉ thêm được 2.

hpa, fcast và oracle không bị giới hạn này (chúng đặt thẳng số instance), nên so sánh hiện nay **không công bằng với PPO**.

**Các phương án**:

| phương án | cách làm | ưu | nhược |
|---|---|---|---|
| A. Mở rộng tập action | {−8, −4, −2, −1, 0, +1, +2, +4, +8} | sửa ít nhất | vẫn phụ thuộc cỡ institution: +8 là quá nhiều ở institution nhỏ, quá ít ở inst_0002 |
| B. Action tương đối | thêm hoặc bớt 0 %, ±10 %, ±25 %, ±50 % số instance hiện có | không phụ thuộc cỡ | ở institution 1–2 instance, 10 % làm tròn về 0, agent bị "kẹt" |
| **C. Agent chọn hệ số an toàn (đề xuất)** | mỗi bước agent chọn m ∈ {0,8; 0,9; 1,0; 1,1; 1,25; 1,5; 2,0}. Số instance đặt là c = ⌈m × L̂ ÷ (μ × ρ_SLA)⌉, với L̂ là P90 dự báo (`ppo:fcast`) hoặc tải lớn nhất 30 phút qua (`ppo:base`) | không phụ thuộc cỡ; nhảy bao nhiêu instance cũng được trong một bước; agent bắt đầu từ chỗ luật fcast đã tốt, chỉ phải học **khi nào cẩn thận hơn hay mạnh dạn hơn** | agent phụ thuộc vào L̂, nên câu hỏi nghiên cứu đổi nhẹ thành "RL có điều khiển tốt hơn luật cố định dùng cùng dự báo không" |

**Vì sao chọn C.** Nó sửa đúng nguyên nhân (giới hạn số instance mỗi bước), đồng thời làm phép so sánh trong luận văn sạch nhất. TN4 cho thấy luật fcast với một quantile cố định đang dẫn đầu đường Pareto. Câu hỏi đáng hỏi nhất vì vậy là: "học cách đổi hệ số an toàn theo tình huống (giờ cao điểm, vừa thấy một đỉnh, dự báo đang sai nhiều) có đẩy đường Pareto xuống thấp hơn không". C trả lời đúng câu đó. Ví dụ: L̂ = 20.000 gói/s, m = 1,25 thì c = ⌈1,25 × 20.000 ÷ 2.746⌉ = ⌈9,1⌉ = 10 instance.

Kiểu "RL chỉnh một luật có sẵn" có tên là residual RL, và hay được dùng khi luật có sẵn đã khá tốt. A và B có thể giữ làm thí nghiệm phụ ("action space ảnh hưởng ra sao").

**Việc cần làm**:
1. Thêm `action_mode` vào `ObsConfig`/`NFVScaleEnv` (mặc định giữ kiểu cũ để không phá kết quả đã có).
2. Thêm spec dạng `ppo:fcast:tft_q@margin`.
3. Train 5 seed, chạy lại TN4.

Ước lượng: nửa ngày code và test, khoảng 1 giờ máy.

### 10.2 Reward định giá vi phạm khác nhau giữa các institution (ưu tiên 2)

**Vấn đề.** Phần chi phí của reward chia cho c_max của từng institution. Hệ quả: tránh 1 phút vi phạm "đáng giá" 4,2 instance-hours ở institution c_max = 25, nhưng chỉ 0,5 instance-hours ở institution c_max = 3 (tính ở mục 8). Bảng đánh giá lại cộng instance-hours của mọi institution như nhau. Agent vì vậy tối ưu một thứ khác với thứ ta chấm.

**Đề xuất.** Viết reward theo đơn vị chung:

r = −( P × số phút vi phạm + giá × instance-hours + w_s × |a| ) ÷ K

| ký hiệu | nghĩa |
|---|---|
| P | tiền phạt một phút vi phạm SLA. Đây là một con số kinh doanh, quét trong TN4 thay cho w_v |
| giá | giá một instance-hour (0,003 USD) |
| K | một hằng số chung để reward không quá lớn, ví dụ chi phí trung bình một bước |

Ví dụ P = 0,01 USD/phút: tránh 1 phút vi phạm đáng 0,01 ÷ 0,003 = 3,3 instance-hours ở **mọi** institution.

**Vì sao chọn cách này thay vì chỉ đổi w_v.**
- Đổi w_v dời cả đường đánh đổi nhưng giữ nguyên sự chênh giữa institution.
- Viết theo đơn vị chung làm reward khớp đúng cách chấm (tổng tiền và tổng phút vi phạm), nên "agent tối đa reward" trùng với "agent tốt trên bảng kết quả".
- P dễ giải thích trong luận văn và trước hội đồng: "nếu SLA phạt P đồng mỗi phút thì...".

Rủi ro: institution lớn chiếm phần lớn reward nên có thể lấn át institution nhỏ khi train. Nếu thấy vậy, chuẩn hóa advantage theo từng institution, hoặc lấy mẫu ngày train cân bằng theo cỡ.

Làm 10.1 trước, rồi 10.2. Nếu làm cả hai cùng lúc thì không biết cái nào có tác dụng.

### 10.3 Chưa có cấu hình RL đặt SLA làm ràng buộc (ưu tiên 3)

`ppo_lag:fcast:tft_q` (PPO-Lagrangian) đã có code nhưng chưa chạy. Nó đặt bài toán theo kiểu nhà mạng: "V̄ ≤ 1 %, tốn ít nhất". Thay vì chọn w_v bằng tay, agent tự tăng hoặc giảm "giá phạt" β cho tới khi vi phạm trung bình chạm 1 %. Đây là cách đúng để có **một** con số so sánh công bằng: mọi phương pháp cùng V̄ ≈ 1 %, ai rẻ hơn. Chạy sau 10.1 (với action cũ, nó vẫn bị kẹt như PPO thường).

### 10.4 Dự báo chưa giúp PPO (hệ quả của 10.1, 10.2)

Ghi kết quả âm này trung thực trong luận văn. Sau 10.1–10.2, kiểm tra lại bằng ba cấu hình:
- `ppo:base@margin`;
- `ppo:fcast:tft_q@margin`;
- `ppo:fcast:perfect@margin`: dự báo hoàn hảo, cho biết trần lợi ích của dự báo.

Nếu cả `perfect` cũng không giúp thì vấn đề nằm ở quan sát hoặc reward, không ở TFT.

### 10.5 Policy dựa trên công thức không bền khi μ sai (TN6)

Thêm phản hồi utilization vào fcast (mục 9.6). Việc này quan trọng cho tính công bằng: hiện fcast thua PPO rất xa khi μ × 0,8, một phần vì luật fcast quá đơn giản chứ không hẳn vì RL giỏi.

### 10.6 Các việc nhỏ

| việc | vì sao |
|---|---|
| Train 1.000.000 bước cho bản chính | 1/5 seed chưa hội tụ vì reward còn đang lên |
| Quy tắc "nhảy bất thường" của validate so với cùng giờ tuần trước | 223/229 chuỗi tốt bị WARN nhầm |
| Báo cáo kết quả theo cỡ institution (nhỏ, vừa, lớn) | khác biệt thật giữa các policy nằm ở nhóm lớn; trung bình chung che mất |
| TN5 cross-validation 5 lần | 5 institution unseen là ít và lại dễ |
| TN6 quét dao động × 4, × 8 | AGG23 là tải cả mạng nên dao động bị đánh giá thấp |
| Chạy TimesFM trên máy anh | để bảng TN1 trả lời câu "sao không dùng foundation model" |

## 11. Anh cần chạy gì trên máy anh

Model RL tôi train nằm trong máy ảo của tôi, không có trên máy anh. Muốn có số chính thức cho luận văn, anh chạy trên máy anh. Mọi lệnh chạy trong `D:\Git_repo\NFVScaleGym`, sau khi bật môi trường bằng `.\.venv\Scripts\Activate.ps1`.

| lệnh | làm gì | output ở đâu | thời gian ước tính (4 CPU) |
|---|---|---|---|
| `python -m nfvscale run-exp configs\experiments\tn2_main.yaml --jobs 3` | Bản đầy đủ của TN2: train 7 cấu hình RL × 5 seed (ppo:base, ppo:fcast:tft_q, ppo:fcast:lstm_q, ppo:fcast:perfect, dqn, a2c, ppo_lag), 3 seed song song (`--jobs 3`), rồi evaluate 13 policy trên test. Cần cache dự báo `lstm_q` cho test; lệnh tự tạo nếu chưa có. | `results\experiments\tn2_main\`, model ở `runs\rl\A_fw_cesnet\` | 4–5 giờ (DQN chậm hơn PPO) |
| `python -m nfvscale run-exp configs\experiments\tn4_pareto.yaml --jobs 3` | TN4 (cần sau TN2, vì dùng `ppo:fcast:tft_q` của TN2). | `results\experiments\tn4_pareto\` | khoảng 70 phút |
| `python -m nfvscale run-exp configs\experiments\tn3_startup.yaml` (tương tự tn5, tn6, tn1) | Các thí nghiệm còn lại. Có thể mở nhiều cửa sổ PowerShell để chạy song song. | `results\experiments\...` | TN3 khoảng 2 giờ, TN6 khoảng 1,5 giờ, TN5 và TN1 mỗi cái khoảng 50 phút |
| `python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q timesfm --split test --every 6 --use-cache` | So TFT với TimesFM (foundation model của Google) trên test: dùng lại cache của TFT, TimesFM dự báo mỗi 6 bước một lần cho đỡ chậm. Lần đầu tải trọng số TimesFM từ Hugging Face. | màn hình, `results\forecast\A_fw_cesnet\bench_test.csv` | khoảng 30–60 phút |
| `python -m nfvscale report --out reports\thesis` | Gom kết quả thành bảng và hình. | `reports\thesis\` | vài giây |

Cập nhật sau mục 12–14: `tn2_main.yaml` và `tn4_pareto.yaml` đã có thêm các cấu hình action hệ số an toàn (`@margin`). TN2 vì vậy lâu hơn khoảng 30 phút, TN4 lâu hơn khoảng 40 phút.

## Phụ lục: các số đo thời gian (máy 4 CPU của tôi)

| việc | thời gian |
|---|---|
| `pytest -q` | 2 phút 49 giây |
| `validate` / `explore` / `check-sim` | 51 giây / 3 giây / 8 giây |
| `evaluate` 4 baseline trên val (11.760 episode) | 2,6 phút |
| `evaluate` có 2 policy PPO trên val (14.700 episode) | 12,5 phút |
| `train` PPO 5 seed × 500.000 bước, `--jobs 3` | 14–18 phút |
| TN4 (12 lần train + evaluate 15 policy) | 69 phút |
| TN2 rút gọn (40.425 episode) | 49 phút |
| TN5 / TN6 / TN1 | 46 / 98 / 49 phút |

## 12. Cập nhật: đã làm đề xuất 10.1 (action hệ số an toàn)

Anh chọn làm 10.1 trước, rồi 10.2. Phần này ghi kết quả của 10.1.

**Code** (commit `9dbc66a` trên `dev`):
- Lệnh `train` có thêm `--action margin`.
- Agent chọn m ∈ {0,8; 0,9; 1,0; 1,1; 1,25; 1,5; 2,0}. Số instance đặt là c = trần(m × L × b ÷ (μ × ρ_SLA)), với L là P90 dự báo lớn nhất tới lúc instance mới kịp khởi động; b = 1,05 với dữ liệu thật.
- m = 1 cho đúng luật `fcast:tft_q`. Test kiểm tra điều này.
- Cách dùng ở README, mục bước 6.

**Lệnh đã chạy**:

| lệnh | làm gì | thời gian |
|---|---|---|
| `train --spec ppo:fcast:tft_q@margin --action margin --seeds 0 1 2 3 4 --jobs 3` | train 5 seed với w_v = 10 | 17 phút |
| `train --spec ppo:base@margin --action margin ...` | như trên, không có dự báo (L = tải lớn nhất 3 bước gần nhất) | 15 phút |
| `train --spec ppo:fcast:tft_q@margin_wv<w> --action margin --w-v <w> --seeds 0 1 2` | w = 2, 5, 20 để vẽ đường Pareto | 9 phút mỗi mức |
| `evaluate --policies ... --split test` | chạy các model trên test set | khoảng 20 phút |

**Output, train** (val, 63 ngày):

| cấu hình | seed hội tụ | V̄ | instance-hours | reward val |
|---|---|---|---|---|
| ppo:fcast:tft_q (action ±2, mục 8) | 4/5 | 1,0–1,6 % | 124–142 | −85,8 |
| **ppo:fcast:tft_q@margin** | 4/5 | 1,4–2,0 % | 112–129 | **−83,5** (tốt nhất từ trước tới giờ) |
| ppo:base@margin | 3/5 | 1,2–2,1 % | 117–145 | −92,5 |

**Output, test set** (3 seed):

| w_v | ppo:fcast:tft_q@margin | ppo:fcast:tft_q (action ±2) | fcast:tft_q ở mức vi phạm gần nhất |
|---|---|---|---|
| 2 | 3,09 % / 67,6 | 3,00 % / 72,5 | P90: 3,17 % / 66,5 |
| 5 | 2,23 % / 78,3 | 1,93 % / 88,7 | P97: 2,32 % / 75,8 |
| 10 | 1,93 % / 85,4 | 1,43 % / 104,9 | P99: 1,92 % / 82,9 |
| 20 | 1,49 % / 104,1 | 1,20 % / 123,7 | (fcast không xuống được mức này) |

![Pareto có action hệ số an toàn](img/bao-cao-chay/tn4_pareto_margin.png)

Agent chọn hệ số nào (15 ngày val, w_v = 10): `ppo:fcast:tft_q@margin` dùng m = 1,5 ở 64 % số bước, 1,25 ở 25 %, 0,9 ở 7 %, 1,1 ở 4 %; `ppo:base@margin` gần như luôn chọn m = 2 (97 %).

**Phân tích**:
- **Đường PPO hạ xuống 4–7 %** so với action ±2 ở cùng mức vi phạm. Ví dụ quanh 3 % vi phạm: 67,6 so với 72,5 instance-hours. Giới hạn ±2 instance đúng là một nguyên nhân làm PPO đắt.
- **Nhưng đường PPO mới trùng với đường fcast:tft_q** (chênh 1–3 %), chưa nằm dưới nó. Agent học được gần đúng luật "P90 × một hệ số cố định", và chỉ đổi hệ số theo tình huống một chút. Nói cách khác, với reward hiện tại, RL chưa tìm được gì tốt hơn luật cố định đã chọn đúng quantile.
- **Có dự báo thì PPO tốt hơn hẳn** khi dùng action margin (reward val −83,5 so với −92,5; trên test cùng mức vi phạm khoảng 1,8–1,9 % thì rẻ hơn 14 %: 85,4 so với 99,1). Với action ±2, dự báo không giúp gì (mục 8). Đây là câu trả lời tốt hơn cho RQ1: **dự báo giúp RL khi agent có cách dùng nó**.
- PPO vẫn là cách duy nhất xuống được dưới 1,9 % vi phạm (w_v = 20: 1,49 %), nơi fcast phải dùng quantile trên P99 mà cache không có.

**Bước tiếp theo: 10.2 (reward theo tiền phạt SLA chung).** Hiện reward cho agent "giá" của một phút vi phạm khác nhau giữa các institution. Tôi kỳ vọng đây là chỗ RL có thể vượt luật cố định: một luật cố định dùng cùng quantile cho mọi institution, còn agent với reward đúng có thể để dư nhiều ở chỗ thiếu thì phạt nặng, ít ở chỗ thừa thì tốn. Nếu 10.2 cũng không đẩy được đường PPO xuống dưới fcast, đó là một kết luận đáng viết: với bài toán này, một forecaster tốt cộng một luật đơn giản đã gần tối ưu, và RL chỉ có lợi khi cần SLA rất chặt hoặc khi mô hình sai (TN6).

## 13. Cập nhật: đã thử đề xuất 10.2 (reward chi phí chung)

**Code** (cùng commit với mục này):
- Lệnh `train` có thêm `--c-ref`. Phần chi phí của reward chia cho hằng số chung c_ref thay vì c_max của từng institution.
- Mặc định vẫn là c_max, nên kết quả cũ không đổi.
- Với c_ref = 10, tránh 1 phút vi phạm đáng 1,7 instance-hours ở mọi institution (mục 10.2).

**Lệnh đã chạy**:
- `train --spec ppo:fcast:tft_q@margin_cref_wv<w> --action margin --c-ref 10 --w-v <w> --seeds 0 1 2 --jobs 3`, với w = 2, 5, 10, 20 (mỗi mức 8 phút);
- rồi `evaluate` trên test (3 seed).

**Output** (test set, 3 seed, V̄ / instance-hours mỗi ngày):

| w_v | reward chia c_max (mục 12) | reward chia c_ref = 10 | fcast:tft_q gần nhất |
|---|---|---|---|
| 2 | 3,09 % / 67,6 | 3,54 % / 65,5 | P90: 3,17 % / 66,5 |
| 5 | 2,23 % / 78,3 | 2,44 % / 76,0 | P97: 2,32 % / 75,8 |
| 10 | 1,93 % / 85,4 | 2,01 % / 84,0 | P99: 1,92 % / 82,9 |
| 20 | 1,49 % / 104,1 | 1,79 % / 89,5 | |

Hội tụ: **0/3 seed ở cả 4 mức**. Reward train vẫn dao động hơn 5 % ở cuối; checkpoint tốt nhất thường rơi vào khoảng 25.000–250.000 bước.

![Pareto có reward chi phí chung](img/bao-cao-chay/tn4_pareto_cref.png)

**Phân tích**:
- **Reward chi phí chung không đẩy được đường PPO xuống**. Các điểm mới nằm trên cùng một đường với hai biến thể kia, và vẫn không dưới đường fcast:tft_q.
- **Train kém ổn định hơn**. Với c_ref chung, reward của một ngày ở institution lớn lớn hơn nhiều so với ở institution nhỏ (chi phí tỉ lệ với số instance), nên reward giữa các episode dao động mạnh và tiêu chí "đi ngang" không đạt. Chia cho c_max hóa ra có một tác dụng phụ có ích: mọi institution đóng góp reward cùng cỡ, nên gradient cân bằng hơn. Đây là rủi ro tôi đã ghi ở 10.2.
- **Đề xuất: giữ reward chia c_max** (mặc định) cho cấu hình chính. Ghi trong luận văn rằng đã thử c_ref chung và không thấy khác.

## 14. Kết luận sau 10.1 và 10.2, và việc nên làm tiếp

1. **Cấu hình RL chính nên là `ppo:fcast:tft_q@margin`** (action hệ số an toàn, reward mặc định). So với action ±2, nó rẻ hơn 4–7 % ở cùng mức vi phạm, reward val tốt nhất, và dự báo thực sự giúp nó. Tôi đã thêm cấu hình này vào `tn2_main.yaml` (cả `ppo:base@margin` để so có và không có dự báo), và thêm các mức w_v của nó vào `tn4_pareto.yaml`. Hình Pareto của lệnh `report` vẽ mỗi biến thể (`@margin`, `@margin_cref`) thành một đường riêng.
2. **Kết luận đáng viết trong luận văn**:
   - Trên CESNET, dự báo TFT cộng một luật quantile đơn giản đã nằm sát đường Pareto tốt nhất mà PPO tìm được.
   - RL không thắng luật đó ở cùng mức chi phí.
   - RL có ba lợi thế:
     - xuống được vùng vi phạm rất thấp (dưới 1,9 %);
     - bền khi μ thật sai so với khai báo (TN6: 2,6 % so với 7,6 % của fcast);
     - không phải chọn tay quantile cho từng mức đánh đổi.
   - Đây là một kết quả trung thực và có giá trị. Nhiều bài báo chỉ so RL với hpa hay threshold nên thấy RL thắng lớn; luận văn này so thêm với một baseline mạnh.
3. **Nếu muốn RL vượt luật cố định**, hướng có cơ sở nhất là cho agent **thông tin mà luật không dùng**: sai số dự báo của vài bước gần nhất (dự báo đang lệch cao hay thấp), độ rộng P10–P90, số phút vi phạm gần đây của chính institution. Khi đó agent có lý do để đổi hệ số an toàn theo tình huống. Hiện agent chọn m = 1,5 hoặc 1,25 gần như cố định, vì quan sát không cho nó biết lúc nào dự báo đáng tin. Đây là việc cỡ nửa ngày: thêm khối quan sát, train lại 5 seed, chạy lại TN4.
4. `ppo_lag` (10.3) vẫn đáng chạy với action margin, để có một con số so sánh ở V̄ = 1 %.
