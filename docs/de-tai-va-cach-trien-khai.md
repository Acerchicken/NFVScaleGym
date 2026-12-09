# Đề tài và cách triển khai NFVScaleGym

## 1. Đề tài trong một đoạn

Luận văn nghiên cứu bài toán **tự co giãn VNF (VNF autoscaling)**: một VNF (ở đây là firewall) chạy thành nhiều instance, tải mạng thay đổi theo thời gian, và hệ thống phải tự quyết định lúc nào thêm hay bớt instance. Thêm nhiều thì tốn tiền. Thêm ít thì gói tin phải xếp hàng lâu, vi phạm SLA. Khó nhất là instance mới cần thời gian khởi động (startup), nên quyết định phải đi trước tải. Đề tài kết hợp hai thứ:
- **Dự báo tải** bằng TFT (Temporal Fusion Transformer), có LSTM làm mốc so sánh;
- **Ra quyết định** bằng Reinforcement Learning (PPO là chính, thêm DQN, A2C, PPO-Lagrangian),

và so sánh với các cách đang dùng trong thực tế (luật ngưỡng, Kubernetes HPA). Để so sánh công bằng và lặp lại được, tôi xây một môi trường mô phỏng mới tên **NFVScaleGym**: tải lấy từ lưu lượng mạng thật, năng lực VNF lấy từ số đo thật trong paper.

## 2. Bốn câu hỏi nghiên cứu

| mã | câu hỏi | thí nghiệm trả lời |
|---|---|---|
| RQ1 · Dự báo | TFT dự báo quantile tải tốt hơn LSTM và các cách đơn giản (tuần trước, Holt-Winters) bao nhiêu, tính bằng số instance? Đầu vào nào (lịch, số flow, số byte) giúp nhiều nhất? | TN1 |
| RQ2 · Điều khiển | PPO có cân bằng chi phí và vi phạm SLA tốt hơn HPA, luật ngưỡng và "dự báo + luật" không? Đưa dự báo vào trạng thái của PPO thì tốt lên bao nhiêu? | TN2, TN4 |
| RQ3 · Khởi động | Khi VNF khởi động chậm dần, lợi ích của dự báo tăng hay giảm? | TN3 |
| RQ4 · Tổng quát | Policy học trên một nhóm institution có dùng được cho institution chưa thấy không? | TN5 |

Thêm TN6 kiểm tra độ nhạy: kết luận có giữ nguyên khi các giả định (năng lực μ, SLA, dao động tải) sai lệch không.

## 3. Vì sao phải tự xây gym

Theo khảo sát tài liệu (29/10), **không có bộ dữ liệu NFV công khai nào có đủ cùng lúc** tải thật, năng lực VNF, độ trễ và thời gian khởi động. Các paper NFV autoscaling đều dùng cách "hybrid trace-driven simulation": lấy tải thật, ghép với mô hình hàng đợi và số đo năng lực. Tôi làm đúng như vậy, chia thành ba lớp, lớp nào cũng có nguồn:

| lớp | lấy từ | loại |
|---|---|---|
| Tải theo thời gian | CESNET-TimeSeries24: số gói tin mỗi 10 phút của 283 institution trong mạng học thuật Séc, 40 tuần (10/2023–7/2024) | đo thật |
| Năng lực một instance | Ghrada, Zhani, Elkhatib 2018: firewall trên AWS t2.micro (1 vCPU) xử lý 13.000 gói/giây | đo thật trong paper |
| Startup time | các paper đo khởi động container và máy ảo (mỗi paper một kiểu đo) | giả định, có quét nhiều mức |

Mọi tham số được ghi vào **bảng provenance** (lệnh `provenance`): giá trị, nguồn, loại (đo thật, suy ra, giả định). Hàng nào là giả định thì có thí nghiệm độ nhạy đi kèm (TN3, TN6).

Hai hướng trước đã bỏ: SNDZoo (anh đánh giá tải là tổng hợp, không thật) và Huawei (là FaaS, không phải NFV).

## 4. Scenario chính A: firewall trên lưu lượng CESNET

- **Tải** λ (lambda, gói/giây) = số gói trong 10 phút ÷ 600 giây.
- **VNF profile `fw_cnf_quarter`**: firewall dạng container (CNF) được cấp 1/4 vCPU.
  - Năng lực μ (mu) = 13.000 × 0,25 = **3.250 gói/giây** mỗi instance. Đây là số suy ra, với giả định thông lượng tỉ lệ với CPU.
  - Ngưỡng SLA: độ trễ p95 ≤ D = **6 ms**.
  - Startup: trung vị 30 giây, p90 60 giây.
  - Giá: 0,003 USD/giờ mỗi instance (1/4 giá t2.micro).
- **Chọn institution**: chỉ giữ những institution mà lúc cao điểm cần 3–40 instance và dữ liệu thiếu ≤ 5 %. Được **26 institution**: 21 dùng để train, 5 giữ lại làm "chưa thấy" (cho RQ4).
- **Chia thời gian**: train tuần 1–28, val tuần 29–32 (chọn checkpoint), test tuần 33–40 (số chính thức).
- **Dao động trong 10 phút**: dữ liệu chỉ có bước 10 phút, nên tôi lấy hình dạng dao động theo từng phút từ CESNET-AGG23 (toàn mạng CESNET2, bước 1 phút) rồi ghép vào.
- **Kiểm tra phụ**: profile t2.micro nguyên gốc (13.000 gói/giây) trên 7 institution lớn.
- Scenario B (5G core UPF) và C (bước 1 phút) có trong kế hoạch nhưng chưa có dữ liệu, nên chưa chạy.

## 5. Simulator: từ tải ra độ trễ, vi phạm và chi phí

Mỗi instance được coi là một hàng đợi **M/M/1** (gói đến ngẫu nhiên, thời gian xử lý ngẫu nhiên, một máy phục vụ). Tải được chia đều cho các instance đang chạy. Độ trễ p95 của một instance:

T95 = ln(20) ÷ (μ − λᵢ) + trễ cơ bản

- λᵢ: tải của một instance (gói/giây);
- μ − λᵢ: phần năng lực còn trống;
- ln(20) ≈ 3,0: hằng số để ra phân vị 95 %;
- trễ cơ bản 0,05 ms.

Ví dụ: λᵢ = 2.746 gói/giây thì μ − λᵢ = 504, T95 = 3,0 ÷ 504 giây ≈ 5,95 ms + 0,05 ms = 6 ms, vừa chạm SLA. Vì vậy mỗi instance chỉ được chạy tới **ρ_SLA = 2.746 ÷ 3.250 ≈ 0,845** (84,5 % công suất). Số instance cần ở tải λ là c = ⌈λ ÷ (μ × ρ_SLA)⌉ (⌈ ⌉ là làm tròn lên).

Simulator chạy từng phút trong mỗi bước 10 phút. Ở mỗi phút nó:
- tính độ trễ, phút đó có vi phạm SLA không, có mất gói không;
- cho instance mới khởi động theo thời gian startup ngẫu nhiên;
- tính tiền cả instance đang khởi động và instance đang rút (drain 30 giây).

Một **episode** là một ngày của một institution (144 bước 10 phút). Các chỉ số đánh giá chính:
- **V̄**: tỉ lệ phút vi phạm SLA (càng thấp càng tốt);
- **instance-hours mỗi ngày**: chi phí;
- packet loss, số lần scale, mức cấp thừa O.

Đã kiểm chứng (lệnh `check-sim`): mô phỏng từng gói khớp công thức trong vòng 1,5 %. Công thức M/M/1 là bảo thủ: hàng đợi thật ít biến động hơn nên trễ thật không cao hơn công thức.

## 6. Các policy được so sánh

**Baseline (không học):**
- `static`: một số instance cố định đủ cho đỉnh; ít vi phạm nhưng rất đắt.
- `threshold`: luật ngưỡng, utilization cao thì thêm, thấp thì bớt.
- `hpa`: mô phỏng Kubernetes Horizontal Pod Autoscaler.
- `oracle`: biết trước tải tương lai, là mức tốt nhất có thể; chỉ để so sánh, không dùng được thật.

**Dự báo + luật (`fcast:tft_q`):** TFT dự báo P50 và P90 (mức tải chỉ bị vượt 10 % thời gian) cho 6 bước tới (1 giờ). Luật lấy P90 lớn nhất trong khoảng thời gian instance mới kịp khởi động, nhân hệ số đỉnh trong bước, rồi tính c theo công thức trên.

**Forecaster:**
- TFT và LSTM dự báo quantile (P10, P50, P90), nhìn lại 144 bước (1 ngày), có thêm đầu vào lịch: giờ, thứ, ngày lễ Séc.
- Cả hai được train trên 224 chuỗi CESNET tốt, trừ 5 institution chưa thấy.
- Các cách đơn giản làm mốc: lặp lại hôm qua, lặp lại tuần trước, Holt-Winters.

**RL (Stable-Baselines3):**
- **Quan sát** (agent nhìn thấy gì): tải 6 bước gần nhất, số instance đang chạy và đang khởi động, utilization, vi phạm và packet loss của bước trước, giờ và thứ trong tuần, và (nếu bật) P50/P90 dự báo của TFT. Mọi lượng tải được đổi thành "số instance tương đương" để agent dùng chung cho institution lớn và nhỏ.
- **Action**, có hai kiểu:
  - `delta`: thêm −2, −1, 0, +1, +2 instance (bản đầu).
  - `margin`: chọn hệ số an toàn m trong {0,8 … 2,0} nhân với dự báo P90. Ví dụ dự báo 20.000 gói/giây, m = 1,25 thì c = ⌈1,25 × 20.000 ÷ 2.746⌉ = 10 instance. Bản này làm theo đề xuất 10.1 của báo cáo, vì `delta` không đủ nhanh cho institution lớn.
- **Reward** mỗi bước: r = −(w_v × V + w_c × c ÷ c_max + w_s × |a|).
  - V: tỉ lệ phút vi phạm trong bước;
  - c: số instance bị tính tiền; c_max: trần số instance của institution;
  - |a|: số instance thay đổi;
  - các trọng số mặc định w_v = 10, w_c = 1, w_s = 0,05.

  Ví dụ V = 0,2, c = 10, c_max = 40, thêm 1 instance: r = −(2 + 0,25 + 0,05) = −2,30. Agent học cách giữ r gần 0, tức ít vi phạm, ít instance, ít đổi.
- **Domain randomization**: lúc train, μ được đổi ngẫu nhiên ±15 % để agent không quá tin vào một con số.
- Train 5 seed × 500.000 bước. Cứ 25.000 bước chấm trên val một lần và giữ checkpoint tốt nhất.

## 7. Code và cách chạy

Repo `D:\Git_repo\NFVScaleGym`, gói Python `nfvscale`, nhánh `dev`. Mọi việc chạy qua một CLI `python -m nfvscale <lệnh>`. Các lệnh đi theo 8 bước của kế hoạch:

| bước | lệnh chính | việc |
|---|---|---|
| 0 | `info`, `pytest` | kiểm tra môi trường (86 test) |
| 1 | `download`, `prepare`, `validate`, `explore` | tải CESNET, đưa về bảng chuẩn, kiểm tra chất lượng, chọn institution |
| 2 | `profiles`, `provenance` | VNF profile và bảng nguồn tham số |
| 3 | `check-sim` | kiểm chứng simulator |
| 4 | `evaluate`, `compare`, `plot-day` | chạy baseline, so sánh, vẽ một ngày |
| 5 | `forecast-train`, `forecast-bench`, `forecast-explain` | train và chấm TFT, LSTM |
| 6 | `train` | train RL |
| 7 | `run-exp`, `report` | chạy TN1–TN6 theo file cấu hình, gom thành bảng và hình cho luận văn |

Phân công: tôi viết code, chạy thử và chạy bản đầy đủ trong máy ảo của tôi; anh chạy bản chính thức trên máy anh. Mỗi bước xong tôi commit lên `dev`, anh push.

## 8. Kết quả đến nay (trên test set, báo cáo ngày 08/11)

- **RQ1:** TFT sai số 0,60 instance, LSTM 0,62, Holt-Winters 0,71, tuần trước 0,97. Giá trị thật nằm dưới P90 của TFT ở 89,7 % số lần (đúng mức mong muốn 85–95 %), tức P90 đáng tin để dùng làm mức an toàn. Đầu vào lịch giúp giảm sai số 6 %.
- **RQ2:**
  - `fcast:tft_q` giảm vi phạm của hpa gần một nửa (5,9 % xuống 3,2 %), chi phí chỉ tăng 11 %. Trên đường đánh đổi, nó luôn tốt hơn hpa: cùng mức vi phạm khoảng 1,9 % thì rẻ hơn 23 %.
  - PPO vi phạm ít nhất (khoảng 1,5 %) nhưng đắt hơn hpa khoảng 73 %.
  - Với action `margin`, PPO có lợi từ dự báo và **ngang bằng** `fcast:tft_q` trên đường đánh đổi, nhưng chưa vượt.
- **RQ3:** khởi động càng chậm, dự báo càng có ích: lợi thế so với hpa tăng từ 2,6 lên 4,2 điểm % khi startup đi từ 0 lên 10 phút.
- **RQ4:** trên 5 institution chưa thấy, policy không kém đi. Nhưng 5 institution này "dễ" hơn nhóm train, nên kết luận còn yếu.
- **TN6:** thứ tự các policy giữ nguyên khi đổi giả định. Riêng khi μ thật thấp hơn khai báo 20 %, oracle và fcast vi phạm tăng mạnh (oracle lên 18 %), còn PPO chỉ lên 2,6 %. Đây là luận điểm tốt nhất cho RL: **bền hơn khi mô hình VNF sai**.

## 9. Việc còn lại

1. Anh chạy bản đầy đủ của TN2 (thêm DQN, A2C, PPO-Lagrangian, PPO với dự báo LSTM và dự báo hoàn hảo) và TN4 trên máy anh, với cấu hình RL chính `ppo:fcast:tft_q@margin`.
2. So TFT với TimesFM (foundation model của Google). Code đã có; cần chạy trên máy anh vì máy ảo của tôi không tải được trọng số từ Hugging Face.
3. Hướng có thể giúp PPO vượt `fcast:tft_q`: cho agent thấy sai số dự báo gần đây, để nó biết lúc nào nên tin dự báo (đang chờ anh quyết).
4. Làm RQ4 chắc hơn: chia train/unseen kiểu cross-validation thay vì chỉ 5 institution cố định.

Chi tiết từng lệnh, output và phân tích nằm trong `docs\bao-cao-chay-ke-hoach.md`. Kế hoạch gốc: https://claude.ai/artifact/MUbXd2jkzDdEm3CJiHw5ZJ
