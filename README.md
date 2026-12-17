# NFVScaleGym

**Tự động co giãn VNF (VNF autoscaling) bằng dự báo tải và Reinforcement Learning trên lưu lượng mạng thật.**

Một VNF (trong đề tài này là firewall) được chạy dưới dạng nhiều instance. Vì tải mạng thay đổi liên tục, hệ thống
phải tự quyết định khi nào cần thêm và khi nào cần bớt instance. Nếu cấp thừa instance thì chi phí tăng; nếu cấp thiếu
thì gói tin phải xếp hàng lâu và SLA bị vi phạm. Ngoài ra, mỗi instance mới cần một khoảng thời gian khởi động
(startup), vì vậy quyết định co giãn phải được đưa ra trước khi tải thực sự tăng.

Repo này gồm bốn thành phần chính:

- **NFVScaleGym**: một môi trường Gymnasium mô phỏng cụm firewall phải xử lý lưu lượng thật của mạng CESNET
  (trace-driven simulation). Năng lực của VNF được lấy từ số đo đã công bố trong các bài báo, còn độ trễ được tính
  theo mô hình hàng đợi M/M/1.
- **Forecaster**: các mô hình dự báo quantile của tải (P10, P50, P90). Mô hình chính là TFT, được so sánh với LSTM,
  TimesFM và một số phương pháp đơn giản.
- **Policy**: các agent RL (PPO, DQN, A2C, PPO-Lagrangian) được so sánh với các phương pháp đang dùng trong thực tế
  (luật ngưỡng, Kubernetes HPA) và với cận trên `oracle` (policy biết trước tải).
- **Hai thí nghiệm TN1 (dự báo) và TN2 (co giãn)**: mỗi thí nghiệm được chạy bằng một lệnh duy nhất, và kết quả được
  ghi kèm mã commit git để có thể chạy lại và đối chiếu.

## Tài liệu nên đọc

| tài liệu | nội dung |
|---|---|
| [docs/de-tai-va-cach-trien-khai.md](docs/de-tai-va-cach-trien-khai.md) | Tổng quan về dữ liệu, simulator và các policy. Tài liệu này được viết ở giai đoạn đầu nên vẫn liệt kê 4 câu hỏi nghiên cứu; khóa luận đã rút gọn còn 2 câu hỏi (xem mục bên dưới). |
| [docs/ke-hoach-nfvscalegym.html](docs/ke-hoach-nfvscalegym.html) | Kế hoạch đầy đủ, gồm các công thức CT1-CT15, các bước triển khai và thiết kế thí nghiệm. Cần tải tệp về rồi mở bằng trình duyệt. |
| [docs/bao-cao-chay-ke-hoach.md](docs/bao-cao-chay-ke-hoach.md) | Kết quả chạy toàn bộ các bước 0-7 trên dữ liệu thật. |
| [docs/bao-cao-buoc6-7.md](docs/bao-cao-buoc6-7.md) | Chi tiết về phần RL (bước 6) và phần thí nghiệm (bước 7). |
| [docs/bao-cao-train-tft.md](docs/bao-cao-train-tft.md) | Quá trình huấn luyện và đánh giá mô hình TFT. |
| [docs/huong-dan-chay-tung-buoc.md](docs/huong-dan-chay-tung-buoc.md) | Hướng dẫn chạy chi tiết từng bước, giải thích ý nghĩa từng cột kết quả, kèm bảng thuật ngữ và từ viết tắt. |

## Câu hỏi nghiên cứu và hai thí nghiệm

Khóa luận trả lời hai câu hỏi nghiên cứu, mỗi câu hỏi tương ứng với một thí nghiệm:

| thí nghiệm | câu hỏi nghiên cứu | tệp cấu hình |
|---|---|---|
| **TN1**: bước dự báo | **RQ1.** Mô hình TFT dự báo quantile của tải tốt hơn LSTM và các phương pháp đơn giản bao nhiêu, khi quy đổi sai số ra số instance? Calendar feature giúp cải thiện dự báo đến mức nào? Mô hình có dùng được cho các institution chưa xuất hiện trong lúc huấn luyện hay không? | `configs/experiments/tn1_forecast.yaml` |
| **TN2**: bước co giãn | **RQ2.** Với mục tiêu tối thiểu hóa chi phí sao cho SARate (tỉ lệ số phút đạt SLA) không thấp hơn 98 %, phương pháp nào đạt mục tiêu với chi phí thấp nhất: HPA, luật co giãn dùng dự báo TFT, hay agent PPO? Có thể giảm dao động (oscillation) mà không làm giảm SARate hay không? | `configs/experiments/tn7_stability.yaml` |

Lưu ý: tệp cấu hình của TN2 mang tên `tn7_stability.yaml` vì tên này được đặt trong quá trình phát triển. Các tệp
`tn2_main`, `tn2_lag_margin`, `tn3`-`tn6` và `tn5_cv*` là các thí nghiệm thăm dò ở giai đoạn trước và không được
đưa vào khóa luận. Tuy vậy, vẫn cần chạy `tn2_main` và `tn2_lag_margin`, vì hai thí nghiệm này huấn luyện các model
PPO mà TN2 sử dụng lại.

## Thiết lập chính (scenario A)

- **Tải**: dữ liệu được lấy từ CESNET-TimeSeries24, gồm số gói tin trong mỗi khoảng 10 phút của các institution
  thuộc mạng học thuật Séc, kéo dài 40 tuần. Đề tài chọn 26 institution cần từ 3 đến 40 instance vào giờ cao điểm;
  trong đó 21 institution được dùng để huấn luyện và 5 institution được giữ riêng làm nhóm "chưa thấy".
- **Chia thời gian**: tập train gồm tuần 1-28, tập val gồm tuần 29-32 (dùng để chọn checkpoint), và tập test gồm
  tuần 33-40 (dùng để báo cáo số liệu chính thức).
- **VNF profile `fw_cnf_quarter`**: firewall chạy trong container được cấp 1/4 vCPU. Mỗi instance có năng lực
  μ = 3.250 gói/giây, ngưỡng SLA là p95 latency không quá 6 ms, và thời gian khởi động trung vị là 30 giây.
- **Dao động trong mỗi bước 10 phút**: hình dạng dao động theo từng phút được lấy từ CESNET-AGG23 (dữ liệu có bước
  1 phút).
- **Chỉ số đánh giá**: SARate (tỉ lệ số phút đạt SLA, mục tiêu từ 98 % trở lên), số instance-hours mỗi ngày (chi phí),
  packet loss và số lần dao động (oscillation).

Mọi tham số đều được ghi rõ nguồn và loại (đo thật, suy ra hoặc giả định) trong bảng provenance. Có thể xem bảng
này bằng lệnh `python -m nfvscale provenance`.

## Cài đặt

Dự án cần Python từ 3.10 đến 3.13. Trên Windows, chạy các lệnh sau trong PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev,forecast,rl]"     # bỏ ",forecast,rl" nếu chỉ cần simulator và các baseline
pytest -q                               # test chạy trên dữ liệu giả nên không cần tải dữ liệu thật
python -m nfvscale info
```

Nếu muốn chạy thêm TimesFM, hãy thêm `foundation` vào danh sách extra, ví dụ `".[dev,forecast,rl,foundation]"`.

## Chạy nhanh

```powershell
# 1. Tải và chuẩn hóa dữ liệu (khoảng 1 GB, chỉ cần làm một lần)
python -m nfvscale download cesnet_ts24
python -m nfvscale download cesnet_agg23
python -m nfvscale prepare cesnet_ts24
python -m nfvscale prepare cesnet_agg23

# 2. Kiểm chứng simulator
python -m nfvscale check-sim --scenario A_fw_cesnet

# 3. So sánh các baseline trên tập val
python -m nfvscale evaluate --scenario A_fw_cesnet --policies static threshold hpa oracle --split val
python -m nfvscale compare results\A_fw_cesnet\val

# 4. TN1: huấn luyện các forecaster và so sánh 7 mô hình dự báo
python -m nfvscale run-exp tn1_forecast

# 5. TN2: tạo cache dự báo, huấn luyện các model PPO mà TN2 dùng lại, rồi chạy thí nghiệm co giãn
python -m nfvscale run-exp tn2_main tn2_lag_margin --jobs 2
python -m nfvscale run-exp tn7_stability --jobs 4

# 6. Xuất bảng và hình kết quả
python -m nfvscale report
```

### Màn hình demo

Repo có hai chế độ demo: bản mô phỏng hàng đợi M/M/1 (nhẹ, không cần Docker) và bản chạy thật với container Firewall trên Docker.

#### 1. Demo mô phỏng hàng đợi M/M/1

```powershell
python -m nfvscale demo
```

Lệnh này mở một trang web trên máy (http://localhost:8050) cho thấy tải đi vào, TFT dự báo trực tiếp, hàng đợi của từng
instance và từng bước quyết định thêm bớt instance, so sánh tối đa 6 phương pháp trên cùng một tải (mặc định
HPA và PPO-Lag-Margin, nút + để thêm). Chọn được institution (gồm nhóm unseen), ngày trong tập test và phương pháp, và bơm thêm tải trong lúc chạy. Nút Lùi và Tiến (hoặc phím mũi tên) xem lại
từng bước đã chạy. Đây là mô phỏng: tải là số liệu CESNET thật, còn instance là mô hình hàng đợi M/M/1. Cần có model
`tft_q` và các policy PPO đã huấn luyện; phương pháp chưa huấn luyện không hiện trong danh sách.

#### 2. Demo Firewall chạy thật trên Docker (`demo_live`)

Chế độ này dựng cụm **container Firewall thật** trên Docker (mỗi container bị giới hạn cứng `0.25 vCPU` đúng theo
profile `fw_cnf_quarter`), bơm gói tin thật theo lưu lượng CESNET (tập `test` / `unseen`) qua Load Balancer và đo trực
tiếp độ trễ p95, tỷ lệ rớt gói và CPU container. Hỗ trợ cả hai chế độ để so sánh trực tiếp trên giao diện:
- **L4 (`--mode l4`, mặc định):** Firewall L3/L4 dùng luật kernel `nftables`/`iptables` + bộ lọc gói L4 Stateful ACL, bơm gói UDP thật (`pps`).
- **L7 (`--mode l7`):** Firewall WAF L7 dùng `NGINX` với bộ luật chặn SQLi/XSS/Path Traversal (`403 Forbidden`), bơm HTTP request thật (`rps`).

Yêu cầu: mở **Docker Desktop** (chế độ Linux containers, `docker info` hoạt động) trước khi chạy.

```powershell
.\.venv\Scripts\Activate.ps1

# 1. Build toàn bộ Docker image (lần đầu ~1-2 phút)
python -m demo_live build

# 2. Hiệu chuẩn 1 container 0.25 vCPU (chạy lại khi đổi máy, mất ~1 phút)
python -m demo_live calibrate --mode l4

# 3. Chạy Demo Web Dashboard (mặc định giống bản hàng đợi: inst_0048, ngày 2024-07-05, 06:00 UTC, 2 cụm HPA vs PPO-Lag-Margin)
python -m demo_live run
```

Trang dashboard mở tại `http://127.0.0.1:8055` — chạy **song song tối đa 2 cụm Firewall Docker thật** (`nfv-fw-l0-*` và
`nfv-fw-l1-*`, thêm/bớt làn bằng `+ Thêm phương pháp` / `×`), đo chi tiết 10 phút con trong mỗi bước (đồng hồ chạy mượt
từng phút `06:00 → 06:01 → ...`), đổi được chế độ `L4`/`L7`, institution, ngày test, policy, bơm đột biến `x2`, hoặc bắn
gói tấn công kiểm chứng firewall chặn thật. Trong lúc chạy, có thể mở thêm cửa sổ PowerShell để xem container firewall
thật bật/tắt theo tải:

```powershell
while ($true) { cls; docker ps --filter label=nfvscale.live=true --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}"; Start-Sleep 1 }
```

Dọn sạch toàn bộ container sau khi demo xong:

```powershell
python -m demo_live down
```

Chi tiết kiến trúc và kịch bản trình diễn xem thêm tại [demo_live/README.md](demo_live/README.md).

Có thể dùng môi trường Gym trực tiếp trong code như sau:

```python
from nfvscale.env import NFVScaleEnv
env = NFVScaleEnv("A_fw_cesnet", split="train", forecast="tft_q")   # đặt forecast=None nếu không đưa dự báo vào quan sát
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(2)             # action 0..4 tương ứng thêm -2, -1, 0, +1, +2 instance
```

Danh sách đầy đủ các lệnh, thời gian chạy và cách đọc kết quả được trình bày trong
[docs/huong-dan-chay-tung-buoc.md](docs/huong-dan-chay-tung-buoc.md).

## Cấu trúc thư mục

```
NFVScaleGym/
├─ nfvscale/              mã nguồn, chạy bằng lệnh python -m nfvscale <lệnh>
│  ├─ cli/                dòng lệnh, mỗi nhóm lệnh một file
│  ├─ data/               tải, chuẩn hóa và kiểm tra dữ liệu; adapters/ có mỗi bộ dữ liệu một file
│  ├─ profiles/           các VNF profile (năng lực, giá, startup, SLA), mỗi số liệu đều có nguồn
│  ├─ sim/                simulator: hàng đợi M/M/1, startup, dao động trong bước, mô phỏng từng gói tin để kiểm chứng
│  ├─ env/                môi trường Gymnasium NFVScaleEnv, vector quan sát và hàm reward
│  ├─ policies/           mỗi policy một file: static, threshold, hpa, oracle, forecast (fcast:<model>), rl
│  │  └─ modifiers/       các tùy chọn gắn thêm: tăng SARate (aci, b, react), giảm dao động (o1, cd, db, sm)
│  ├─ forecast/           phần chung của dự báo, lệnh bench và explain; registry.py khai báo tên các forecaster
│  │  └─ models/          mỗi forecaster một file: naive, seasonal, holt_winters, lstm, tft, timesfm
│  ├─ rl/                 huấn luyện PPO, DQN, A2C, PPO-Lagrangian bằng Stable-Baselines3
│  ├─ eval/               evaluate, compare (kiểm định Welch, đường Pareto) và vẽ diễn biến một ngày
│  ├─ demo/               màn hình demo trên trình duyệt (lệnh demo)
│  └─ exp/                chạy thí nghiệm (run-exp); reports/ có mỗi kiểu báo cáo một file (report)
├─ configs/scenarios/     các scenario: dùng chuỗi tải nào, VNF profile nào và chia ngày ra sao
├─ configs/experiments/   cấu hình thí nghiệm (TN1 là tn1_forecast, TN2 là tn7_stability)
├─ demo_live/             demo firewall chạy thật trên Docker (L4 nftables/iptables & L7 NGINX WAF), chạy bằng python -m demo_live
├─ tests/                 unit test
├─ scripts/               script vẽ hình cho báo cáo
├─ docs/                  tài liệu tổng quan, kế hoạch, báo cáo và hướng dẫn chạy
├─ logs/                  log của các lần chạy thí nghiệm thật
├─ Data/, results/, runs/ không có trên git: dữ liệu tải về, kết quả và các model đã huấn luyện
```

Scenario B (5G UPF) và scenario C (bước 1 phút) đã có trong kế hoạch, nhưng chưa được chạy vì chưa có dữ liệu phù hợp.
