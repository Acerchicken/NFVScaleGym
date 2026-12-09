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
- **Thí nghiệm TN1-TN7** chạy bằng một lệnh, kết quả ghi kèm commit git để lặp lại được.

## Đọc gì trước

| tài liệu | nội dung |
|---|---|
| [docs/de-tai-va-cach-trien-khai.md](docs/de-tai-va-cach-trien-khai.md) | **tổng quan đề tài**: câu hỏi nghiên cứu, dữ liệu, simulator, policy, thí nghiệm (nên đọc đầu tiên) |
| [docs/ke-hoach-nfvscalegym.html](docs/ke-hoach-nfvscalegym.html) | kế hoạch đầy đủ: công thức CT1-CT15, các bước, thiết kế thí nghiệm (tải về rồi mở bằng trình duyệt) |
| [docs/bao-cao-chay-ke-hoach.md](docs/bao-cao-chay-ke-hoach.md) | kết quả chạy toàn bộ bước 0-7 trên dữ liệu thật |
| [docs/bao-cao-buoc6-7.md](docs/bao-cao-buoc6-7.md) | chi tiết phần RL (bước 6) và thí nghiệm (bước 7) |
| [docs/bao-cao-train-tft.md](docs/bao-cao-train-tft.md) | quá trình train và đánh giá TFT |
| [docs/huong-dan-chay-tung-buoc.md](docs/huong-dan-chay-tung-buoc.md) | hướng dẫn chạy chi tiết từng bước, ý nghĩa từng cột kết quả, thuật ngữ và từ viết tắt |

## Câu hỏi nghiên cứu

| mã | câu hỏi | thí nghiệm |
|---|---|---|
| RQ1 | TFT dự báo quantile tải tốt hơn LSTM và các cách đơn giản bao nhiêu? Calendar feature giúp bao nhiêu? | TN1 |
| RQ2 | PPO có cân bằng chi phí và vi phạm SLA tốt hơn HPA, luật ngưỡng và "dự báo + luật" không? | TN2, TN4 |
| RQ3 | Khi VNF khởi động chậm dần, lợi ích của dự báo tăng hay giảm? | TN3 |
| RQ4 | Policy học trên một nhóm institution có dùng được cho institution chưa thấy không? | TN5 (kèm cross-validation 5 fold) |
| | Kết luận có giữ nguyên khi giả định (μ, SLA, dao động tải) sai lệch không? | TN6 |
| | Tăng tỉ lệ đạt SLA và giảm dao động số instance (oscillation) | TN7 |

## Thiết lập chính (scenario A)

- **Tải**: CESNET-TimeSeries24, số gói tin mỗi 10 phút của các institution trong mạng học thuật Séc, 40 tuần.
  Chọn 26 institution (cần 3-40 instance lúc cao điểm): 21 để train, 5 giữ riêng làm "chưa thấy".
- **Chia thời gian**: train tuần 1-28, val tuần 29-32 (chọn checkpoint), test tuần 33-40 (số chính thức).
- **VNF profile `fw_cnf_quarter`**: firewall container 1/4 vCPU, μ = 3.250 gói/giây mỗi instance, SLA là p95 latency ≤ 6 ms,
  startup trung vị 30 giây.
- **Dao động trong 10 phút** lấy từ CESNET-AGG23 (bước 1 phút).
- **Chỉ số đánh giá**: V̄ (tỉ lệ phút vi phạm SLA), instance-hours mỗi ngày (chi phí), packet loss, số lần scale.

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

# 4. Chạy thí nghiệm (bản thử nhanh, rồi bản thật) và xuất báo cáo
python -m nfvscale run-exp tn1_forecast tn2_main --quick
python -m nfvscale run-exp tn1_forecast
python -m nfvscale run-exp tn2_main --jobs 2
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
├─ configs/experiments/   thí nghiệm TN1-TN7
├─ tests/                 unit test
├─ scripts/               script vẽ hình báo cáo
├─ docs/                  tổng quan, kế hoạch, báo cáo, hướng dẫn chạy
├─ logs/                  log các lần chạy thí nghiệm thật
├─ Data/, results/, runs/ (không có trên git) dữ liệu tải về, kết quả, model đã train
```

Scenario B (5G UPF) và C (bước 1 phút) có trong kế hoạch nhưng chưa có dữ liệu nên chưa chạy.
