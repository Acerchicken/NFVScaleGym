# NFVScaleGym

**Tự động co giãn VNF (VNF autoscaling) bằng dự báo tải và Reinforcement Learning, trên lưu lượng mạng thật.**

Một VNF (ở đây là firewall) chạy thành nhiều instance. Tải mạng thay đổi liên tục, và hệ thống phải tự quyết định lúc
nào thêm hay bớt instance. Thêm nhiều thì tốn tiền, thêm ít thì gói tin xếp hàng lâu và vi phạm SLA. Instance mới
cần thời gian khởi động (startup), nên quyết định phải đi trước tải.

Repo này gồm:

- **NFVScaleGym**: môi trường Gymnasium mô phỏng một cụm firewall gánh lưu lượng thật của mạng CESNET
  (trace-driven simulation), với năng lực VNF lấy từ số đo trong paper và độ trễ tính theo mô hình hàng đợi M/M/1.
- **Forecaster**: dự báo quantile tải (P10, P50, P90) bằng TFT, so với LSTM, TimesFM và các cách đơn giản.
- **Policy**: RL (PPO, DQN, A2C, PPO-Lagrangian) so với các cách dùng trong thực tế (luật ngưỡng, Kubernetes HPA)
  và cận trên `oracle` (biết trước tải).
- **Hai thí nghiệm TN1 (dự báo) và TN2 (co giãn)**, mỗi thí nghiệm chạy bằng một lệnh, kết quả ghi kèm commit git để lặp lại được.

## Đọc gì trước

| tài liệu | nội dung |
|---|---|
| [docs/de-tai-va-cach-trien-khai.md](docs/de-tai-va-cach-trien-khai.md) | tổng quan dữ liệu, simulator và policy (viết ở giai đoạn đầu nên còn liệt kê 4 câu hỏi nghiên cứu; khóa luận đã rút gọn còn 2, xem mục dưới) |
| [docs/ke-hoach-nfvscalegym.html](docs/ke-hoach-nfvscalegym.html) | kế hoạch đầy đủ: công thức CT1-CT15, các bước, thiết kế thí nghiệm (tải về rồi mở bằng trình duyệt) |
| [docs/bao-cao-chay-ke-hoach.md](docs/bao-cao-chay-ke-hoach.md) | kết quả chạy toàn bộ bước 0-7 trên dữ liệu thật |
| [docs/bao-cao-buoc6-7.md](docs/bao-cao-buoc6-7.md) | chi tiết phần RL (bước 6) và thí nghiệm (bước 7) |
| [docs/bao-cao-train-tft.md](docs/bao-cao-train-tft.md) | quá trình train và đánh giá TFT |
| [docs/huong-dan-chay-tung-buoc.md](docs/huong-dan-chay-tung-buoc.md) | hướng dẫn chạy chi tiết từng bước, ý nghĩa từng cột kết quả, thuật ngữ và từ viết tắt |

## Câu hỏi nghiên cứu và hai thí nghiệm

Khóa luận có hai câu hỏi nghiên cứu, mỗi câu một thí nghiệm:

| thí nghiệm | câu hỏi | file cấu hình |
|---|---|---|
| **TN1**: bước dự báo | RQ1: TFT dự báo quantile tải tốt hơn LSTM và các cách đơn giản bao nhiêu, tính bằng số instance? Calendar feature giúp bao nhiêu? Có dùng được cho institution chưa thấy không? | `configs/experiments/tn1_forecast.yaml` |
| **TN2**: bước co giãn | RQ2: với mục tiêu tối thiểu chi phí sao cho SARate (tỉ lệ phút đạt SLA) ≥ 98 %, cách nào đạt mục tiêu rẻ nhất: HPA, luật dùng dự báo TFT, hay agent PPO? Có giảm được dao động (oscillation) mà không làm giảm SARate không? | `configs/experiments/tn7_stability.yaml` |

Lưu ý: file cấu hình của TN2 có tên `tn7_stability.yaml` vì được đặt tên trong lúc phát triển. Các file
`tn2_main`, `tn2_lag_margin`, `tn3`-`tn6`, `tn5_cv*` là các thí nghiệm thăm dò ở giai đoạn trước, không đưa vào
khóa luận; riêng `tn2_main` và `tn2_lag_margin` vẫn cần chạy vì chúng train các model PPO mà TN2 dùng lại.

## Thiết lập chính (scenario A)

- **Tải**: CESNET-TimeSeries24, số gói tin mỗi 10 phút của các institution trong mạng học thuật Séc, 40 tuần.
  Chọn 26 institution (cần 3-40 instance lúc cao điểm): 21 để train, 5 giữ riêng làm "chưa thấy".
- **Chia thời gian**: train tuần 1-28, val tuần 29-32 (chọn checkpoint), test tuần 33-40 (số chính thức).
- **VNF profile `fw_cnf_quarter`**: firewall container 1/4 vCPU, μ = 3.250 gói/giây mỗi instance, SLA là p95 latency ≤ 6 ms,
  startup trung vị 30 giây.
- **Dao động trong 10 phút** lấy từ CESNET-AGG23 (bước 1 phút).
- **Chỉ số đánh giá**: SARate (tỉ lệ phút đạt SLA, mục tiêu ≥ 98 %), instance-hours mỗi ngày (chi phí), packet loss,
  số lần dao động (oscillation).

Mọi tham số có nguồn và loại (đo thật, suy ra, giả định) trong bảng provenance (`python -m nfvscale provenance`).

## Cài đặt

Cần Python 3.10-3.13. Trên Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,forecast,rl]"     # bỏ ",forecast,rl" nếu chỉ cần simulator và baseline
pytest -q                               # test chạy trên dữ liệu giả, không cần tải gì
python -m nfvscale info
```

Thêm `foundation` vào danh sách extra nếu muốn chạy TimesFM.

## Chạy nhanh

```powershell
# 1. Tải và chuẩn hóa dữ liệu (khoảng 1 GB, chỉ làm một lần)
python -m nfvscale download cesnet_ts24
python -m nfvscale download cesnet_agg23
python -m nfvscale prepare cesnet_ts24
python -m nfvscale prepare cesnet_agg23

# 2. Kiểm chứng simulator
python -m nfvscale check-sim --scenario A_fw_cesnet

# 3. So các baseline trên val set
python -m nfvscale evaluate --scenario A_fw_cesnet --policies static threshold hpa oracle --split val
python -m nfvscale compare results\A_fw_cesnet\val

# 4. TN1: train forecaster và so 7 mô hình dự báo
python -m nfvscale run-exp tn1_forecast

# 5. TN2: tạo cache dự báo và train các model PPO mà TN2 dùng lại, rồi chạy thí nghiệm co giãn
python -m nfvscale run-exp tn2_main tn2_lag_margin --jobs 2
python -m nfvscale run-exp tn7_stability --jobs 4

# 6. Xuất bảng và hình
python -m nfvscale report
```

Dùng môi trường Gym trong code:

```python
from nfvscale.env import NFVScaleEnv
env = NFVScaleEnv("A_fw_cesnet", split="train", forecast="tft_q")   # forecast=None nếu không đưa dự báo vào quan sát
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(2)             # action 0..4 = thêm -2, -1, 0, +1, +2 instance
```

Mọi lệnh, thời gian chạy và cách đọc kết quả: xem [docs/huong-dan-chay-tung-buoc.md](docs/huong-dan-chay-tung-buoc.md).

## Cấu trúc thư mục

```
NFVScaleGym/
├─ nfvscale/              mã nguồn (python -m nfvscale <lệnh>)
│  ├─ data/               tải, chuẩn hóa, kiểm tra dữ liệu (CESNET-TS24, CESNET-AGG23, Vigo KPI)
│  ├─ profiles/           VNF profile: năng lực, giá, startup, SLA, mỗi số có nguồn
│  ├─ sim/                simulator: hàng đợi M/M/1, startup, dao động trong bước, mô phỏng từng gói để kiểm chứng
│  ├─ env/                môi trường Gymnasium NFVScaleEnv, quan sát và reward
│  ├─ policies/           baseline: static, threshold, hpa, oracle, fcast:<model>
│  ├─ forecast/           forecaster: naive, season, Holt-Winters, LSTM, TFT, TimesFM; bench và explain
│  ├─ rl/                 train PPO, DQN, A2C, PPO-Lagrangian (Stable-Baselines3)
│  ├─ eval/               evaluate, compare (kiểm định Welch, Pareto), vẽ một ngày
│  └─ exp/                chạy thí nghiệm (run-exp) và xuất báo cáo (report)
├─ configs/scenarios/     scenario: chuỗi tải nào, VNF profile nào, chia ngày thế nào
├─ configs/experiments/   cấu hình thí nghiệm (TN1 = tn1_forecast, TN2 = tn7_stability)
├─ tests/                 unit test
├─ scripts/               script vẽ hình báo cáo
├─ docs/                  tổng quan, kế hoạch, báo cáo, hướng dẫn chạy
├─ logs/                  log các lần chạy thí nghiệm thật
├─ Data/, results/, runs/ (không có trên git) dữ liệu tải về, kết quả, model đã train
```

Scenario B (5G UPF) và C (bước 1 phút) có trong kế hoạch nhưng chưa có dữ liệu nên chưa chạy.
