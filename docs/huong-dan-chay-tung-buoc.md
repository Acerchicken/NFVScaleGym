# Hướng dẫn chạy NFVScaleGym từng bước (bước 0-7)

Môi trường reinforcement learning (Gymnasium) cho bài toán **tự động co giãn VNF**, chạy trên **tải mạng thật**
(trace-driven): lấy lưu lượng đo được của mạng CESNET rồi mô phỏng một cụm máy chạy tường lửa phải gánh lưu lượng đó.

Kế hoạch đầy đủ (8 bước, công thức, thí nghiệm): [ke-hoach-nfvscalegym.html](ke-hoach-nfvscalegym.html). Tổng quan ngắn ở [README](../README.md).

Đã có bước 0-7: dữ liệu, VNF profile, simulator, môi trường Gym và baseline, forecaster, RL (PPO, DQN, A2C,
PPO-Lagrangian), và thí nghiệm TN1-TN6 kèm lệnh báo cáo. Scenario B (5G UPF) và C (bước 1 phút) chưa có dữ liệu.

## Cấu trúc

```
NFVScaleGym/
├─ nfvscale/
│  ├─ cli/                dòng lệnh: python -m nfvscale <lệnh>, mỗi nhóm lệnh một file
│  ├─ plotting.py         thiết lập matplotlib dùng chung cho mọi hình
│  ├─ paths.py            đường dẫn (dữ liệu .\Data, kết quả .\results, model .\runs; đổi bằng NFV_DATA, NFV_RESULTS, NFV_RUNS)
│  ├─ stamp.py            commit git, phiên bản thư viện, thời điểm: ghi kèm mọi kết quả
│  ├─ scenario.py         đọc configs/scenarios/*.yaml, lấy chuỗi tải của một institution theo train/val/test
│  ├─ provenance.py       bảng provenance tham số
│  ├─ profiles/           VNF profile (năng lực, giá, khởi động, SLA), mỗi số có nguồn và loại
│  │                      startup_templates.yaml: mẫu khởi động container và máy ảo
│  ├─ env/
│  │  ├─ episode.py       dữ liệu theo ngày + một episode (dùng chung cho Gym và evaluate)
│  │  ├─ observation.py   vector quan sát và reward (dùng chung cho Gym và policy RL lúc evaluate)
│  │  └─ gym_env.py       môi trường Gymnasium NFVScaleEnv
│  ├─ policies/
│  │  ├─ base.py          lớp Policy, giao diện chung
│  │  ├─ static.py, threshold.py, hpa.py, oracle.py   các baseline
│  │  ├─ forecast.py      fcast:<model>[:pXX]
│  │  ├─ rl.py            policy dùng model RL đã train
│  │  └─ modifiers/       tùy chọn gắn thêm: sarate.py (aci, b<q>, react), scale_in.py (o1, cd, db, sm)
│  ├─ forecast/
│  │  ├─ models/          mỗi forecaster một file: naive, seasonal, holt_winters, lstm, tft, timesfm
│  │  ├─ registry.py      danh sách tên forecaster (nơi duy nhất khai báo)
│  │  ├─ simple_common.py phần chung của các forecaster đơn giản
│  │  ├─ neural_common.py phần chung của TFT và LSTM: dataset, train, predict
│  │  ├─ features.py      bảng đầu vào + calendar feature
│  │  ├─ tables.py        trục thời gian, bảng dự báo P10/P50/P90
│  │  ├─ runtime.py       forecaster dùng lúc co giãn: perfect, yesterday, đọc cache
│  │  └─ bench.py, explain.py   lệnh forecast-bench, forecast-explain
│  ├─ rl/                 bước 6: spec (tên cấu hình RL), config (hyperparameter), validation (chấm val), callbacks, train
│  ├─ exp/                bước 7: runner (run-exp), reports/ (mỗi kiểu báo cáo một file)
│  ├─ demo/               màn hình demo: live (TFT tính trực tiếp), session, server, index.html
│  ├─ eval/               evaluate, compare (Welch, Pareto), plot-day
│  ├─ sim/
│  │  ├─ queueing.py      công thức CT2-CT6 (số instance cần, utilization, trễ p95, rho_SLA, packet loss)
│  │  ├─ startup.py       bốc startup time (CT7)
│  │  ├─ intrastep.py     dao động trong 10 phút lấy từ CESNET-AGG23 (CT8)
│  │  ├─ engine.py        Simulator: chạy từng bước, tính V, packet loss, instance-hours (CT9)
│  │  ├─ packet.py        mô phỏng từng gói tin để kiểm chứng
│  │  └─ check.py         lệnh check-sim
│  └─ data/
│     ├─ base.py          bảng chuẩn chung cho mọi bộ dữ liệu
│     ├─ tszoo.py         lớp mỏng bọc thư viện cesnet-tszoo
│     ├─ adapters/        mỗi bộ dữ liệu một file:
│     │  ├─ cesnet_ts24.py   CESNET-TimeSeries24 (scenario A, chính)
│     │  ├─ cesnet_agg23.py  CESNET-AGG23 (scenario C, bước 1 phút)
│     │  └─ vigo_kpi.py      Vigo Network Operator KPIs (scenario B, 5G UPF)
│     ├─ validate.py      kiểm tra chất lượng dữ liệu
│     └─ explore.py       mỗi chuỗi cần bao nhiêu máy
├─ configs/scenarios/     scenario: chuỗi nào, VNF profile nào, chia ngày thế nào
├─ configs/experiments/   thí nghiệm TN1-TN6 cho lệnh run-exp
├─ docs/emails/           thư xin dữ liệu 5G3E và 5GC-Bench (bản nháp)
├─ tests/                 test chạy trên file HDF5 giả cùng định dạng, không cần mạng
├─ Data/                  (git bỏ qua) dữ liệu tải về + bảng chuẩn
├─ results/               (git bỏ qua) kết quả
├─ runs/                  (git bỏ qua) model đã train (forecaster, RL)
└─ reports/thesis/        bảng và hình cho luận văn (lệnh report)
```

## Thuật ngữ

| thuật ngữ | nghĩa |
|---|---|
| institution | một đơn vị nối vào mạng CESNET (trường đại học, viện nghiên cứu); mỗi institution là một chuỗi tải, coi như một khách hàng có tường lửa riêng |
| train / unseen institution | 21 institution dùng để train; 5 institution giữ riêng để thử trên khách hàng mới |
| train / val / test set | ba khoảng thời gian không chồng nhau: học, chọn tham số, đánh giá cuối |
| scenario | một bộ ba: chuỗi tải nào, VNF profile nào, startup time bao lâu (file trong configs/scenarios) |
| VNF profile | năng lực μ, giá, startup time, SLA của một loại VNF |
| policy | cách quyết định số instance mỗi bước (static, hpa, oracle, fcast:..., PPO) |
| episode | một ngày chạy trên simulator với một policy |
| forecaster, model | bộ dự báo tải (naive, season_week, holt_winters, lstm_q, tft_q, timesfm) |
| origin, horizon | origin: thời điểm dự báo; horizon h: dự báo cho h bước sau origin |
| quantile (P10, P50, P90) | mức mà tải thật nằm dưới 10 %, 50 %, 90 % số lần |
| coverage | % số lần tải thật nằm dưới P90 |
| batch, epoch | batch: một nhóm window đưa vào mạng một lần; epoch: một lượt train gồm nhiều batch |
| window | một đoạn dữ liệu: 144 bước nhìn lại + 6 bước cần đoán |
| cache | file lưu sẵn dự báo để policy và PPO đọc lại, khỏi dự báo lại |
| utilization (ρ) | mức bận của instance = tải ÷ (số instance × μ) |
| instance-hours | số instance × số giờ chạy, là chi phí |
| over- / under-provisioning | cấp thừa / cấp thiếu instance so với số thật sự cần |
| agent, reward | agent: policy RL đang học; reward: điểm thưởng (âm) sau mỗi bước, agent học cách làm nó lớn nhất |
| seed | số khởi tạo ngẫu nhiên; 5 seed = 5 lần train độc lập, để biết kết quả có ổn định không |
| checkpoint | bản lưu model tại một thời điểm lúc train; model_best là checkpoint có điểm val tốt nhất |
| rollout | một lượt PPO chạy môi trường để gom kinh nghiệm (2.304 bước) trước khi cập nhật mạng |
| Pareto | tập các lựa chọn mà không thể rẻ hơn nếu không chịu vi phạm nhiều hơn |

## Bước 0: cài đặt (PowerShell, làm một lần)

```powershell
cd "D:\Git_repo\NFVScaleGym"
py -3.13 -m venv .venv                 # Python 3.10 đến 3.13 đều được
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip           # BẮT BUỘC: pip cũ không cài được cesnet-tszoo
pip install -e ".[dev]"                # cài cả torch (~200 MB) vì cesnet-tszoo cần nó
pytest -q
python -m nfvscale info
```

**Đạt khi:** `pytest -q` báo `64 passed` (con số này tăng dần qua các bước); `python -m nfvscale info` in ra đường dẫn dữ liệu
`D:\Git_repo\NFVScaleGym\Data` và không có dòng nào ghi `CHƯA CÀI`.

Nếu PowerShell chặn `Activate.ps1`: chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần.

Đưa lên git (thư mục `Data\` và `results\` đã nằm trong `.gitignore` nên không bị đưa lên):

```powershell
git init
git add .
git status          # kiểm tra: không được thấy Data/ hay results/ trong danh sách
git commit -m "Bước 0-1: khung repo và lớp dữ liệu"
```

## Bước 1: tải và kiểm tra dữ liệu

```powershell
# 1. Tải (thư viện tự kiểm SHA-256; thử lần lượt DataZoo CESNET, Google Drive, Zenodo)
python -m nfvscale download cesnet_ts24          # khoảng 1 GB, dữ liệu chính
python -m nfvscale download cesnet_agg23         # nhỏ, dùng sau cho bước 1 phút
python -m nfvscale download vigo_kpi             # nhỏ, dùng sau cho scenario 5G

# 2. Đưa về bảng chuẩn Data\processed\<bộ>\series.parquet
python -m nfvscale prepare cesnet_ts24           # vài phút
python -m nfvscale prepare cesnet_agg23
python -m nfvscale prepare vigo_kpi

# 3. Kiểm tra chất lượng
python -m nfvscale validate cesnet_ts24
python -m nfvscale validate cesnet_agg23
python -m nfvscale validate vigo_kpi

# 4. Khám phá theo profile tường lửa
python -m nfvscale explore cesnet_ts24 --vnf fw_cnf_quarter   # container 1/4 vCPU, 3.250 pps (bản chính)
python -m nfvscale explore cesnet_ts24 --vnf fw_t2micro       # máy ảo t2.micro, 13.000 pps
```

Muốn thử nhanh trước: `python -m nfvscale prepare cesnet_ts24 --limit-series 20`.

### Nếu tải bị đứt giữa chừng

`download` tự thử lại tối đa 30 lần, mỗi lần **tải tiếp từ chỗ dừng** (phần đã tải nằm ở các file
`*.h5.part*` cạnh file đích). Sau mỗi lần thử, nó in ra số MB đã có trên đĩa. Nếu số này vẫn tăng thì cứ để chạy.
Máy chủ CESNET (DataZoo) hay treo, nên chỉ dùng Zenodo:

```powershell
python -m nfvscale download cesnet_ts24 --source zenodo --retries 200
```

Nếu vẫn quá chậm, tải tay bằng trình duyệt hoặc IDM (IDM mở nhiều kết nối nên thường nhanh hơn nhiều):

```powershell
python -m nfvscale urls cesnet_ts24      # in 2 đường dẫn Zenodo (.h5.001, .h5.002) và mã SHA-256
# tải 2 file đó về, ví dụ vào D:\Downloads, rồi:
python -m nfvscale import-file cesnet_ts24 D:\Downloads\CESNET-TimeSeries24-institutions-minutes.h5.001 D:\Downloads\CESNET-TimeSeries24-institutions-minutes.h5.002
```

`import-file` ghép các mảnh theo thứ tự bạn liệt kê, kiểm SHA-256 rồi đặt vào đúng chỗ. Sau đó chạy `prepare` như thường.

**Đạt khi:**

1. `validate cesnet_ts24` in dòng `KẾT LUẬN: ĐẠT (không có ERROR)`. WARN được phép, chỉ cần đọc qua.
2. `explore cesnet_ts24` báo **ít nhất khoảng 30 chuỗi đạt** (cần 3 đến 40 máy lúc cao điểm).
3. Mở `results\explore\cesnet_ts24__fw_t2micro\report.html`: biểu đồ một tuần có dạng ngày/đêm rõ.
4. `prepare cesnet_agg23` in dòng đối chiếu `packet_rate / load`: nếu gần 1.000 thì cách tính gói/giây của mình khớp với bộ dữ liệu.

### Đọc kết quả

`validate` (file `Data\processed\<bộ>\validate_report.csv`), mỗi chuỗi một dòng:

| cột | nghĩa |
|---|---|
| `missing_frac` | tỉ lệ ô thiếu. 0,02 = thiếu 2 % số mốc |
| `isolated_zeros` | số 0 nằm giữa hai số dương: thường là bộ thu mất dữ liệu rồi ghi 0 |
| `longest_flat_h` | đoạn dài nhất (giờ) mà giá trị đứng yên. Lưu lượng thật hiếm khi đứng yên 1 giờ |
| `jumps` | số điểm lớn gấp 10 lần hoặc nhỏ hơn 1/10 trung vị của 1 ngày quanh nó |
| `level` | OK / WARN (dùng được, cần biết) / ERROR (hỏng: trùng mốc, lệch lưới thời gian, số âm) |

`explore` (file `results\explore\<bộ>__<profile>\summary.csv`):

| cột | nghĩa |
|---|---|
| `mean`, `p99` | tải trung bình và tải ở quantile 99 (99 % thời gian thấp hơn mức này), đơn vị pps |
| `c_peak` | số máy cần lúc cao điểm = trần( p99 / (mu × rho) ). Ví dụ p99 = 250.000 pps, mu = 13.000, rho = 0,8: 250.000 / 10.400 = 24,04, làm tròn lên thành 25 máy |
| `c_mean` | như trên nhưng với tải trung bình |
| `p99_over_mean` | đỉnh gấp mấy lần trung bình. Càng lớn thì co giãn càng có lợi so với để cố định |
| `daily_acf` | độ giống nhau giữa hôm nay và hôm qua (từ -1 đến 1). Gần 1 là dễ dự báo |
| `eligible` | True nếu 3 ≤ c_peak ≤ 40, thiếu ≤ 5 %, không ERROR. Danh sách nằm ở `eligible_series.txt` |

Danh sách chuỗi đã chốt (30/10/2026) nằm trong `configs/scenarios/`:

- `A_fw_cesnet.yaml`: scenario chính, profile `fw_cnf_quarter`, 26 institution (21 để train, 5 giữ riêng làm institution "chưa thấy").
- `A_t2micro_check.yaml`: kiểm tra phụ với `fw_t2micro` trên 7 institution lớn.

## Bước 2: VNF profile và bảng provenance

```powershell
python -m nfvscale profiles
python -m nfvscale provenance --scenario A_fw_cesnet
```

`profiles` in một bảng các VNF profile. Cột cuối cho biết từng số là loại gì:
Đ = đo thật trong bài báo, S = suy ra từ số đo bằng một phép tính, T = dẫn tài liệu (bảng giá), G = giả định.

| profile | dùng cho | μ (năng lực một instance) |
|---|---|---|
| `fw_cnf_quarter` | scenario A, chính | 3.250 gói/s (13.000 × 1/4 vCPU) |
| `fw_t2micro` | kiểm tra phụ trên 7 institution lớn | 13.000 gói/s |
| `ids_snort_t2micro`, `nat_t2micro`, `nat_t2xlarge` | dự phòng, mở rộng | 13.000 / 9.000 / 26.000 gói/s |
| `upf_oai_1core` | scenario B (5G UPF) | 665 phiên (1 lõi bận 100 %); 500 phiên ở utilization 75 % |

`provenance` in bảng "tham số, giá trị, lấy từ đâu, loại" của scenario và ghi bản Markdown vào
`results\provenance\A_fw_cesnet.md` để dán vào chương phương pháp. Hàng `c_min, c_max` chỉ có khoảng
giá trị thật khi đã `prepare cesnet_ts24`.

**Đạt khi:** bảng có đủ các hàng tải, năng lực, intra-step fluctuation, ngưỡng SLA, trễ cơ bản, khởi động, giá,
c_min/c_max; hàng nào cũng có nguồn và loại.

Một số đáng chú ý trong bảng: `ρ_SLA` là utilization tối đa mỗi instance mà vẫn giữ SLA (CT5):

    ρ_SLA = 1 − ln(20) ÷ (μ × (D − trễ cơ bản))

- μ: năng lực một instance (gói/giây); D: ngưỡng trễ p95 (giây); trễ cơ bản: phần trễ cố định (giây); ln(20) ≈ 3,0.
- Ví dụ `fw_cnf_quarter`: μ = 3.250, D = 6 ms, trễ cơ bản 0,05 ms → 1 − 3,0 ÷ (3.250 × 0,00595) = 1 − 3,0 ÷ 19,3 = 0,845.
  Nghĩa là mỗi instance được bận tối đa 84,5 %.
- Vì sao D = 6 ms mà không phải 1,5 ms: instance chỉ có 1/4 vCPU nên xử lý mỗi gói chậm gấp 4. Giữ D = 1,5 ms thì
  ρ_SLA chỉ còn 0,38 (phải chạy instance gần như rảnh). Giữ tích μ × D = 19,5 như bản t2.micro thì hai profile có
  cùng độ "khó" về SLA. D là giả định và sẽ được quét.

Thư xin dữ liệu: `docs\emails\5g3e_request.md` và `docs\emails\5gc_bench_request.md` (điền tên trường,
người hướng dẫn rồi gửi nếu muốn; không gửi cũng không ảnh hưởng các bước sau).

## Bước 3: simulator và kiểm chứng

```powershell
python -m nfvscale prepare cesnet_agg23     # nếu chưa làm: cần cho dao động trong 10 phút (CT8)
pytest -q
python -m nfvscale check-sim --scenario A_fw_cesnet
python -m nfvscale check-sim --scenario A_t2micro_check
```

`check-sim` chạy bốn phần (mất khoảng 10-30 giây) và ghi chi tiết vào `results\check_sim\<scenario>\`:

1. **Ví dụ số trong kế hoạch**: code phải ra đúng các con số ở mục 5 (9 instance, utilization 0,769, p95 1,0 ms,
   ρ_SLA 0,846, packet loss 13,3 %, c hiệu dụng 8,8, 216 instance-hours). Mỗi dòng phải là `OK`.
2. **Mô phỏng từng gói, utilization cố định**: cho gói đến ngẫu nhiên vào một instance và đo trễ của từng gói,
   rồi so p95 đo được với công thức CT4. Cột "lệch" phải dưới 10 %. Cột cuối là p95 nếu mỗi gói tốn đúng chừng ấy
   thời gian xử lý (M/D/1): thấp hơn khoảng một nửa, tức công thức M/M/1 ta dùng là cách tính thận trọng (trễ thật
   có lẽ còn thấp hơn).
3. **Bước 10 phút thật**: lấy 20 bước ngẫu nhiên của các institution trong scenario, đặt số instance theo CT2 với ρ_SLA,
   cho tải lên xuống từng phút theo CESNET-AGG23, mô phỏng từng gói rồi so p95 từng phút với công thức.
   Cần ít nhất 95 % số phút lệch dưới 10 %.
4. **Simulator**: tải đến = tải phục vụ + tải bỏ; cùng seed thì cùng kết quả; trễ tăng khi tải tăng; số instance
   luôn trong [c_min, c_max]. Mỗi dòng phải là `OK`.

**Đạt khi:** `pytest -q` qua hết và `check-sim` in `KẾT LUẬN: ĐẠT`. Nếu chưa `prepare cesnet_agg23`, check-sim
in dòng `CHÚ Ý` và chạy không có intra-step fluctuation (vẫn đạt, nhưng phần 3 dễ hơn thực tế).

Simulator dùng trong code (bước 4 sẽ bọc nó thành môi trường Gym):

```python
from nfvscale.scenario import load_scenario, series_load, instance_bounds
from nfvscale.sim import Simulator, summarize

scn = load_scenario("A_fw_cesnet")
tr = series_load(scn, "inst_0000", "train")          # cột load (pps) và filled (ô thiếu đã điền)
c_min, c_max = instance_bounds(scn, tr["load"])
sim = Simulator(scn.profile, scn.step_s, scn.make_intrastep(), c_min, c_max, seed=0)
sim.reset(5, seed=0)
r = sim.step(tr["load"].iloc[0], target=6)          # hoặc delta=+1
print(r.V, r.drop, r.p95_ms, r.inst_hours)
```

## Bước 4: môi trường Gym, baseline và bộ đánh giá

Bước này thêm hai thư viện (gymnasium, scipy), nên cài lại gói một lần:

```powershell
pip install -e ".[dev]"
pytest -q
python -m nfvscale evaluate --scenario A_fw_cesnet --policies static threshold hpa oracle --split val
python -m nfvscale compare results\A_fw_cesnet\val
python -m nfvscale plot-day --run results\A_fw_cesnet\val --day 2024-05-02
```

`evaluate` chạy 4 policy trên 21 institution × 28 ngày của val set (bỏ ngày có hơn 20 % ô thiếu), với 5 seed,
tức khoảng 11.700 episode, mất khoảng 3-5 phút. Muốn thử nhanh: thêm `--seeds 1 --max-days 3`.
Cùng một (seed, institution, ngày), mọi policy gặp đúng cùng tải, cùng dao động trong 10 phút và cùng thời gian
khởi động, nên khác biệt chỉ do cách quyết định.

Bốn policy:

| tên | quyết định thế nào |
|---|---|
| `static` | luôn giữ số instance cần ở mức tải P99 của train set |
| `threshold` | utilization > 0,8 hai bước liền thì +1; < 0,4 hai bước liền thì −1; nghỉ 2 bước sau mỗi lần đổi |
| `hpa` | Kubernetes HPA (CT11): c mới = trần(c × ρ ÷ 0,6), giữ nguyên nếu lệch mục tiêu dưới 10 % |
| `oracle` | biết trước tải thật (cả từng phút) của bước này và bước sau, cấp vừa đủ với ρ_SLA. Là trần có thể đạt |

Đổi tham số bằng dấu hai chấm, ví dụ `hpa:0.7` hoặc `threshold:0.85,0.3`.

`compare` in bảng (trung bình ± độ lệch chuẩn qua các seed), kiểm định Welch so với `hpa`, hình
`pareto.png`, và tự kiểm tra thứ tự. Cách đọc các cột:

| cột | nghĩa |
|---|---|
| vi phạm V̄ | % thời gian vi phạm SLA (CT14). 1 % ≈ 14 phút mỗi ngày |
| packet loss | % gói bị bỏ vì quá tải |
| instance-hours/ngày | chi phí trung bình một institution một ngày (CT9). Nhân với 0,003 USD ra tiền |
| lần scale/ngày | số bước có thêm hoặc bớt instance. Nhiều quá là "giật" |
| over-provisioning O, under-provisioning U | so với số instance thật sự cần ở mỗi bước (CT15) |
| đắt hơn oracle | (chi phí − chi phí oracle) ÷ chi phí oracle |

**Đạt khi** `compare` in `KẾT LUẬN: ĐẠT`, tức: oracle vi phạm dưới 1 % và không policy nào vừa rẻ hơn vừa
ít vi phạm hơn nó; static vi phạm dưới 1 % và đắt nhất; hpa, threshold rẻ hơn static nhưng vi phạm nhiều hơn oracle.
Một policy được phép rẻ hơn oracle nếu nó under-provisioning (ví dụ threshold rẻ hơn 4 % nhưng vi phạm gấp 30 lần):
đó là đánh đổi, không phải lỗi.

Phần "So từng ngày với hpa" so hai policy trên cùng institution, cùng ngày: "tốt hơn ở 90 % số ngày" nghĩa là
trong 100 ngày thì 90 ngày policy đó vi phạm ít hơn (hoặc rẻ hơn) hpa. Không dùng kiểm định Welch qua seed ở
đây vì với baseline các seed gần như trùng nhau; Welch dành cho PPO ở bước 6.

`plot-day` vẽ một ngày (mặc định institution tải lớn nhất ngày đó, đổi bằng `--series inst_0002`) vào
`results\A_fw_cesnet\val\plots\`: vùng xám là tải quy ra instance, đường đứt đen là số instance thật sự cần,
mỗi màu là số instance một policy cấp; ô dưới là % vi phạm của từng bước.

Môi trường Gym dùng trong code (bước 6 sẽ train PPO trên nó):

```python
from nfvscale.env import NFVScaleEnv
env = NFVScaleEnv("A_fw_cesnet", split="train", forecast=None)   # forecast="tft_q" (bước 5) hoặc "perfect"
obs, info = env.reset(seed=0)
obs, reward, done, truncated, info = env.step(3)   # hành động 0..4 = thêm -2, -1, 0, +1, +2 instance
```

Khi `mode="train"` (mặc định) mỗi episode bốc ngẫu nhiên một institution, một ngày, nhân μ với một số trong 0,85-1,15
và nhân startup time với một số trong 0,25-4 (domain randomization). `mode="eval"` tắt phần nhiễu này.

## Bước 5: forecaster (TFT, LSTM quantile và bốn bộ đơn giản)

Bước này cần thêm thư viện pytorch-forecasting (kéo theo torch và lightning, khoảng 1 GB). Cài một lần:

```powershell
pip install -e ".[dev,forecast]"
pytest -q
```

Các bước chạy, theo thứ tự:

```powershell
# 1. Train thử thật nhanh để biết máy chạy được (vài chục giây mỗi model)
python -m nfvscale forecast-train --scenario A_fw_cesnet --model tft_q --quick
# 2. Train bản đầy đủ (mỗi model khoảng 30-60 phút trên CPU, ghi đè bản thử)
python -m nfvscale forecast-train --scenario A_fw_cesnet --model tft_q
python -m nfvscale forecast-train --scenario A_fw_cesnet --model lstm_q
# 3. Dự báo trên val set, lưu cache dự báo, chấm điểm 6 model
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models naive season_day season_week holt_winters lstm_q tft_q
# 4. TFT dựa vào biến nào, nhìn lại bao xa
python -m nfvscale forecast-explain --scenario A_fw_cesnet --model tft_q
# 5. Dùng dự báo để co giãn, so với hpa và oracle trên val set
python -m nfvscale evaluate --scenario A_fw_cesnet --policies hpa fcast:season_week fcast:tft_q oracle --split val --out results\A_fw_cesnet\val_fcast
python -m nfvscale compare results\A_fw_cesnet\val_fcast
# 6. (cho bước 6) cache dự báo của train set và test, để PPO đọc
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q season_week --split train
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q season_week --split test
```

Từng lệnh làm gì và ghi ra đâu:

| lệnh | làm gì | ghi ra |
|---|---|---|
| `pip install -e ".[dev,forecast]"` | cài thêm pytorch-forecasting, torch, lightning | thư viện trong môi trường Python đang dùng |
| `forecast-train --model tft_q --quick` | train thử trên 20 institution, 2 epoch × 20 batch, chỉ để biết mọi thứ chạy | `runs\forecast\A_fw_cesnet\tft_q\` (bị bản đầy đủ ghi đè) |
| `forecast-train --model tft_q` | đọc 224 institution đủ dữ liệu (bỏ 5 institution unseen), train TFT tối đa 30 epoch × 300 batch × 128 window; tự dừng khi sai số trên val không giảm 4 epoch liền | `runs\forecast\A_fw_cesnet\tft_q\best.ckpt` (model tốt nhất), `train_info.json` (thời gian, số epoch, val_loss), `scales.json` (trung vị dùng để chuẩn hóa), `log\` (sai số từng epoch) |
| `forecast-train --model lstm_q` | như trên cho LSTM quantile | `runs\forecast\A_fw_cesnet\lstm_q\` |
| `forecast-bench` | dự báo P10, P50, P90 cho 6 bước tới tại mọi bước 10 phút của val set, cho cả 26 institution; so với tải thật rồi tính điểm | màn hình: bảng điểm và điều kiện đạt; `results\forecast\A_fw_cesnet\bench_val.csv`; cache `results\forecast\A_fw_cesnet\<model>\pred_val.parquet` |
| `forecast-explain` | lấy 4.000 window val ngẫu nhiên, đọc weight chọn biến và attention bên trong TFT | `results\forecast\A_fw_cesnet\tft_q\explain.png`, `explain.json`, `explain_variables.csv` |
| `evaluate --policies ... fcast:tft_q ...` | như bước 4, thêm policy co giãn theo P90 của forecaster (đọc cache của lệnh bench) | `results\A_fw_cesnet\val_fcast\` |
| `compare results\A_fw_cesnet\val_fcast` | bảng so sánh, so từng ngày với hpa, hình Pareto | màn hình và `results\A_fw_cesnet\val_fcast\` |
| `forecast-bench --split train` / `--split test` | tạo cache dự báo cho train set (PPO học) và test (đánh giá cuối) | `results\forecast\A_fw_cesnet\<model>\pred_train.parquet`, `pred_test.parquet` |

Sáu model:

| tên | dự báo thế nào |
|---|---|
| `naive` | mọi bước tới = tải bước vừa rồi |
| `season_day` | tải cùng giờ hôm qua |
| `season_week` | tải cùng giờ tuần trước |
| `holt_winters` | làm trơn hàm mũ có chu kỳ ngày: giữ một "mức" và một "dáng ngày", cập nhật dần sau mỗi bước |
| `lstm_q` | mạng LSTM đọc 144 bước quá khứ (1 ngày) cùng calendar feature, ra P10, P50, P90 cho 6 bước tới |
| `tft_q` | Temporal Fusion Transformer, cùng đầu vào và cùng đầu ra với lstm_q |

Hai model neural network cùng đọc: tải quá khứ (chia trung vị tải train của institution, rồi lấy log(1 + x) để vài đỉnh
gấp 40 lần không lấn át), số luồng, giờ trong ngày, thứ trong tuần (theo giờ Praha), cờ ngày lễ Séc, cờ kỳ nghỉ
đại học (ước lượng: 23/12-1/1 và tháng 7-8), mã institution và cỡ institution (nhỏ, vừa, lớn). Bốn bộ đơn giản lấy P10, P90
từ sai số của chính nó trên 4 tuần cuối train set.

Cách đọc bảng của `forecast-bench` (MAE, pinball90, width tính theo số instance: sai 2.746 pps là sai 1 instance):

| cột | nghĩa | tốt khi |
|---|---|---|
| MAE | trung bình \|P50 − tải thật\|. MAE_h1, MAE_h6: chỉ dự báo 10 phút tới, 60 phút tới | nhỏ |
| MAE_rel | sai số so với tải điển hình của institution (0,40 = sai 40 %), trung vị qua các institution | nhỏ |
| pinball90 | điểm của P90 (CT12): đoán thấp bị phạt gấp 9 lần đoán cao | nhỏ |
| cov90 | % số lần tải thật ≤ P90 | gần 90 % |
| cov10 | % số lần tải thật < P10 | gần 10 % |
| width | P90 − P10 trung bình | hẹp, miễn cov90 và cov10 vẫn đúng |

Dòng `series = unseen` là 5 institution model chưa từng thấy lúc train: cho biết model có dùng được cho institution mới.

**Đạt khi** `forecast-bench` in `KẾT LUẬN: ĐẠT`, tức MAE của tft_q thấp hơn season_week và tải thật ≤ P90 ở
85-95 % số lần; và `forecast-explain` in `OK calendar feature có weight khác 0`. TFT thắng hay thua LSTM đều được ghi
lại (dòng "Ghi nhận"), không phải điều kiện đạt.

Policy `fcast:<model>` đặt c = trần(max P90 của bước này và các bước đến khi instance mới kịp khởi động
× b ÷ (μ × ρ_SLA)), với b là đỉnh phút điển hình so với trung bình 10 phút (lấy từ AGG23, khoảng 1,1-1,2).
Ví dụ P90 = 20.000 pps, b = 1,15: 20.000 × 1,15 ÷ 2.746 = 8,4, cấp 9 instance. Nó giống oracle nhưng thay tải thật
bằng dự báo, nên khoảng cách tới oracle chính là cái giá của sai số dự báo. `fcast:tft_q:p50` dùng P50 thay P90.

Môi trường Gym đọc cùng cache: `NFVScaleEnv("A_fw_cesnet", forecast="tft_q", horizon=6)` thêm P50, P90 của 6 bước
tới vào quan sát. Cần đã chạy `forecast-bench` cho tập tương ứng; thiếu thì báo lỗi kèm lệnh cần chạy.

Máy cần khoảng 4-6 GB RAM trống khi train bản đầy đủ (224 institution × 40 tuần). Nếu thiếu, thêm `--max-series 80`.

### So sánh thêm với TimesFM (tùy chọn)

TimesFM 2.5 là "foundation model" của Google: 231 triệu tham số, đã train sẵn trên dữ liệu chuỗi thời gian chung,
dùng ngay không train lại. Câu hỏi: model lớn train sẵn có thắng TFT nhỏ (89 nghìn tham số) train riêng trên
CESNET không? TimesFM chỉ đọc tải quá khứ (1.024 bước, hơn 1 tuần), không đọc calendar feature, không đọc mã institution.

```powershell
# 1. Cài thư viện timesfm (một lần)
pip install -e ".[dev,forecast,foundation]"
# 2. Dự báo bằng TimesFM cứ 6 bước một origin (mỗi giờ một lần), dùng lại dự báo đã có của các model khác, chấm chung một bảng
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models season_week holt_winters lstm_q tft_q timesfm --every 6 --use-cache
```

| lệnh | làm gì | ghi ra |
|---|---|---|
| `pip install -e ".[dev,forecast,foundation]"` | cài thêm thư viện `timesfm` của Google (torch đã có từ bước 5) | thư viện trong môi trường Python |
| `forecast-bench ... timesfm --every 6 --use-cache` | lần đầu tự tải weight TimesFM (khoảng 900 MB) từ Hugging Face về thư mục cache của máy. Rồi dự báo P10, P50, P90 cho 6 bước tới tại mỗi giờ của val set (khoảng 17.500 lần dự báo, in tiến độ và thời gian còn lại). `--use-cache` lấy lại dự báo đã lưu của các model khác thay vì dự báo lại. Mọi model được chấm trên đúng cùng các origin đó | màn hình: bảng điểm và dòng "Ghi nhận: TFT ... TimesFM"; `results\forecast\A_fw_cesnet\bench_val.csv`; cache `results\forecast\A_fw_cesnet\timesfm\pred_val.parquet` |

Thời gian: trên máy 4 CPU, TimesFM dự báo khoảng 27 lần mỗi giây, nên `--every 6` mất khoảng 10-15 phút; bỏ
`--every 6` (mọi bước, khoảng 105.000 lần) mất khoảng 1 giờ. Chỉ khi chạy mọi bước mới nên thử policy
`fcast:timesfm` trong `evaluate`; với `--every 6` các bước thiếu dự báo sẽ dùng tải hôm qua thay thế.

Nếu `--use-cache` báo chưa có dự báo của tft_q, lệnh tự dự báo lại (thêm khoảng 1 phút). Nếu mạng chặn Hugging Face:
tải thư mục `google/timesfm-2.5-200m-pytorch` bằng trình duyệt rồi đặt `$env:NFV_TIMESFM = "D:\duong\dan\thu_muc"`.

## Bước 6: học tăng cường (PPO, DQN, A2C, PPO-Lagrangian)

Cài thêm Stable-Baselines3 (thư viện có sẵn PPO, DQN, A2C) và TensorBoard (xem đồ thị lúc train), một lần:

```powershell
pip install -e ".[dev,forecast,rl]"
pytest -q
```

Các bước chạy, theo thứ tự:

```powershell
# 1. Cache dự báo tft_q cho train set (PPO đọc khi học) và test (đánh giá cuối); val đã có từ bước 5
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q --split train
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q --split test
# 2. Thử nhanh một seed (vài phút) để biết máy chạy được
python -m nfvscale train --scenario A_fw_cesnet --algo ppo --obs base --quick
# 3. Train bản đầy đủ: 5 seed x 2 cấu hình (không có / có dự báo TFT), mỗi lần 2 seed song song
python -m nfvscale train --scenario A_fw_cesnet --algo ppo --obs base --seeds 0 1 2 3 4 --jobs 2
python -m nfvscale train --scenario A_fw_cesnet --algo ppo --obs fcast:tft_q --seeds 0 1 2 3 4 --jobs 2
# 4. Xem đồ thị lúc train (mở http://localhost:6006 trong trình duyệt, Ctrl+C để tắt)
tensorboard --logdir runs\rl\A_fw_cesnet
# 5. So PPO với các baseline trên val set
python -m nfvscale evaluate --scenario A_fw_cesnet --split val --policies threshold hpa oracle fcast:tft_q ppo:base ppo:fcast:tft_q --out results\A_fw_cesnet\val_rl
python -m nfvscale compare results\A_fw_cesnet\val_rl
```

Từng lệnh làm gì và ghi ra đâu:

| lệnh | làm gì | ghi ra |
|---|---|---|
| `pip install -e ".[dev,forecast,rl]"` | cài thêm stable-baselines3, tensorboard | thư viện trong môi trường Python |
| `forecast-bench --models tft_q --split train` | dự báo P10, P50, P90 của TFT tại mọi bước của train set cho 26 institution (khoảng 730.000 window; đo trên máy 4 CPU mất 37 phút, máy anh có thể 1-1,5 giờ; in tiến độ mỗi 10 %) | `results\forecast\A_fw_cesnet\tft_q\pred_train.parquet` |
| `forecast-bench ... --split test` | như trên cho test set (khoảng 1/3 thời gian của train set) | `pred_test.parquet` cùng thư mục |
| `train ... --quick` | train PPO 20.000 bước (khoảng 140 ngày mô phỏng), chấm val 4 lần trên 21 ngày; chỉ để thử | `runs\rl\A_fw_cesnet\ppo-base\seed0\` (bị bản đầy đủ ghi đè) |
| `train --algo ppo --obs base --seeds 0 1 2 3 4 --jobs 2` | train 5 lần độc lập (5 seed), mỗi lần 500.000 bước (khoảng 3.500 ngày mô phỏng). Cứ 25.000 bước, đem policy chạy trên 63 ngày val cố định (3 ngày mỗi institution) và giữ checkpoint tốt nhất. Cuối cùng in bảng từng seed và điều kiện đạt | `runs\rl\A_fw_cesnet\ppo-base\seed0..4\`: `model_best.zip` (checkpoint chọn theo val), `model_last.zip`, `val_curve.csv`, `train_curve.csv`, `train_info.json`, `tb\` (TensorBoard); `reference.json` (điểm của threshold, hpa trên cùng 63 ngày val) |
| `train --obs fcast:tft_q ...` | như trên, quan sát có thêm P50, P90 của tft_q cho 3 bước tới | `runs\rl\A_fw_cesnet\ppo-fcast-tft_q\` |
| `tensorboard --logdir runs\rl\A_fw_cesnet` | mở trang đồ thị: `rollout/ep_rew_mean` (reward trung bình mỗi episode lúc train), `val/violation`, `val/inst_hours`, `val/reward` | không ghi gì, chỉ hiển thị |
| `evaluate --policies ... ppo:base ppo:fcast:tft_q` | như bước 4. Policy RL ở seed k dùng model train với seed k, nên 5 seed evaluate là 5 lần train khác nhau | `results\A_fw_cesnet\val_rl\` |
| `compare results\A_fw_cesnet\val_rl` | bảng, so từng ngày với hpa, Welch qua seed (có ý nghĩa với PPO vì mỗi seed là một lần train), Pareto | màn hình và cùng thư mục |
| `train ... --report` | không train, chỉ in lại bảng tổng kết các seed đã train | màn hình |

Tên policy RL: `<thuật toán>:<quan sát>[@nhãn]`.

| phần | giá trị | nghĩa |
|---|---|---|
| thuật toán | `ppo`, `dqn`, `a2c`, `ppo_lag` | PPO là chính. DQN, A2C để so. `ppo_lag` là PPO-Lagrangian: tự chỉnh weight của V |
| quan sát | `base` | 6 bước tải gần nhất, số instance đang chạy và đang khởi động, utilization, V, packet loss bước trước, giờ và thứ (sin/cos) |
| | `fcast:tft_q`, `fcast:lstm_q`, `fcast:perfect` | như base, thêm P50 và P90 dự báo cho 3 bước tới. `perfect` là tải thật của tương lai, để biết dự báo hoàn hảo giúp được tối đa bao nhiêu |
| nhãn | ví dụ `@wv20` | phân biệt các lần train khác tham số, ví dụ `--w-v 20 --tag wv20` |

Ví dụ: `ppo:base`, `ppo:fcast:tft_q`, `dqn:fcast:tft_q`, `ppo_lag:fcast:tft_q`. Thư mục model thay `:` bằng `-`
(Windows không cho `:` trong tên thư mục): `runs\rl\A_fw_cesnet\ppo-fcast-tft_q\`.

Reward mỗi bước (CT13): r = −[w_v × V + w_c × c ÷ c_max + w_s × |a|], mặc định w_v = 10, w_c = 1, w_s = 0,05.
V là tỉ lệ phút vi phạm SLA trong bước, c là số instance bị tính tiền, |a| là số instance thêm hoặc bớt.
Ví dụ V = 0,2 (2 trong 10 phút vi phạm), c = 10, c_max = 40, thêm 1 instance:
r = −(10 × 0,2 + 10 ÷ 40 + 0,05 × 1) = −(2 + 0,25 + 0,05) = −2,30.

Chia chi phí cho c_max làm "giá" của một phút vi phạm khác nhau giữa các institution. Tránh 1 phút vi phạm
(10 × 0,1 = 1) đáng 25 bước-instance (4,2 instance-hours) ở institution có c_max = 25, nhưng chỉ 0,5 instance-hours
ở institution có c_max = 3. `--c-ref 10` thay c_max bằng hằng số 10 chung cho mọi institution, nên giá đó là
1,7 instance-hours ở mọi nơi, khớp với cách bảng kết quả cộng instance-hours của mọi institution.

`ppo_lag` thay w_v cố định bằng β tự chỉnh sau mỗi rollout (mỗi 2.304 bước): β mới = max(0, β + η × (V̄ − V_max)),
η = 50, V_max = 1 %. Ví dụ β = 10, rollout vừa rồi vi phạm V̄ = 3 %: β mới = 10 + 50 × (0,03 − 0,01) = 11, tức
phạt vi phạm nặng hơn một chút; nếu V̄ = 0,5 % thì β giảm còn 9,75. Checkpoint của `ppo_lag` được chọn là cái rẻ nhất
trong các checkpoint có V̄ ≤ 1 % trên val.

Tham số đổi được của lệnh `train`: `--timesteps` (mặc định 500.000), `--eval-every` (25.000), `--val-days` (3),
`--horizon` (số bước dự báo đưa vào quan sát, 3), `--no-calendar`, `--w-v`, `--w-c`, `--c-ref`, `--action`. Tham số của từng
thuật toán nằm trong `HYPER` ở `nfvscale\rl\config.py`.

**Hai kiểu action** (`--action`, ghi vào `train_info.json`; evaluate tự đọc lại nên không cần khai báo lần nữa):

| kiểu | agent chọn gì | khi nào dùng |
|---|---|---|
| `delta` (mặc định) | thêm −2, −1, 0, +1, +2 instance so với hiện có | bản đầu của bước 6 |
| `margin` | hệ số an toàn m ∈ {0,8; 0,9; 1,0; 1,1; 1,25; 1,5; 2,0}; số instance đặt là c = trần(m × L × b ÷ (μ × ρ_SLA)) | khi số instance cần có thể đổi nhiều hơn 2 trong một bước (institution lớn) |

Với `margin`: L là P90 dự báo lớn nhất từ bây giờ tới lúc instance mới kịp khởi động (`fcast:<model>`), hoặc tải
lớn nhất 3 bước gần nhất (`base`); b là hệ số đỉnh trong bước lấy từ AGG23 (1,05 với dữ liệu thật). m = 1 với dự báo cho đúng
số instance của luật `fcast:<model>`, nên agent chỉ phải học lúc nào nên cẩn thận hơn hay mạnh dạn hơn luật đó.
Ví dụ L = 20.000 gói/s, b = 1, m = 1,25: c = trần(1,25 × 20.000 ÷ 2.746) = trần(9,1) = 10 instance.
Đặt nhãn để phân biệt với bản delta, ví dụ:

```powershell
python -m nfvscale train --scenario A_fw_cesnet --spec ppo:fcast:tft_q@margin --action margin --seeds 0 1 2 3 4 --jobs 3
```

**Đạt khi** lệnh `train` in `KẾT LUẬN: ĐẠT`, tức ít nhất 4 trong 5 seed hội tụ, và reward trung bình trên val của
các seed không kém threshold. "Hội tụ" nghĩa là reward episode lúc train tăng (20 % episode cuối cao hơn 20 % đầu)
rồi đi ngang (10 % cuối lệch 10 % ngay trước đó không quá 5 %). Trên TensorBoard: `rollout/ep_rew_mean` đi lên rồi
phẳng, `val/violation` đi xuống.

Thời gian (máy 4 CPU): khoảng 1.300-1.900 bước mỗi giây cho một seed, tức khoảng 7 phút cho 500.000 bước; `--jobs 2`
chạy 2 seed cùng lúc (5 seed khoảng 20 phút). `evaluate` có policy RL chậm hơn baseline: 5 policy × 5 seed trên val
mất khoảng 7 phút. torch được đặt dùng 1 luồng vì mạng nhỏ (2 lớp 64): để torch tự dùng nhiều luồng thì chậm hơn
hơn 10 lần do các luồng tranh nhau.

## Bước 7: thí nghiệm TN1-TN6 và báo cáo

Mỗi thí nghiệm là một file trong `configs\experiments\`. Lệnh `run-exp` đọc file, chạy lần lượt các bước
(train, forecast-bench, evaluate...) và ghi kết quả kèm commit git; lệnh `report` gom mọi kết quả thành bảng và hình.

```powershell
# 0. Commit code trước khi chạy, để kết quả ghi đúng commit (manifest ghi cả "có sửa chưa commit")
git status
# 1. Bản thử: ít ngày, 2 seed, PPO 20.000 bước, ghi riêng, không đụng kết quả thật
python -m nfvscale run-exp tn1_forecast tn2_main tn3_startup tn4_pareto tn5_generalize tn6_sensitivity --quick --jobs 2
python -m nfvscale report --quick
# 2. Bản thật, theo thứ tự (TN2 train các model RL mà TN3-TN6 dùng lại)
python -m nfvscale run-exp tn1_forecast
python -m nfvscale run-exp tn2_main --jobs 2
python -m nfvscale run-exp tn3_startup tn4_pareto tn5_generalize tn6_sensitivity --jobs 2
# 3. Báo cáo
python -m nfvscale report
```

| lệnh | làm gì | ghi ra |
|---|---|---|
| `run-exp` (không tên) | in danh sách thí nghiệm có sẵn | màn hình |
| `run-exp <tên> --quick` | chạy bản thử: evaluate 2 ngày mỗi institution và 2 seed, train RL 20.000 bước và 2 seed, forecaster thiếu thì train bản quick, cache dự báo có rồi thì dùng lại | `results\experiments_quick\<tên>\`, model RL ở `runs\rl_quick\` |
| `run-exp <tên>` | chạy bản thật. Bước nào đã xong (model đã train) thì bỏ qua, nên chạy lại sau khi bị ngắt là chạy tiếp | `results\experiments\<tên>\<id bước>\`, `manifest.json` (commit git, cấu hình, thời gian từng bước), `config.yaml` (bản chép file cấu hình) |
| `run-exp <tên> --only <id>` | chỉ chạy lại một vài bước, ví dụ `--only test` | như trên |
| `run-exp <tên> --force` | làm lại cả các bước đã có (train lại model) | như trên |
| `report` | đọc mọi thí nghiệm đã chạy, mỗi thí nghiệm ra một file Markdown, bảng CSV và hình PNG | `reports\thesis\<tên>.md`, `.csv`, `.png`; `reports\thesis\README.md` là mục lục kèm commit |

Sáu thí nghiệm:

| file | trả lời câu hỏi | chạy gì | báo cáo |
|---|---|---|---|
| `tn1_forecast` | forecaster nào tốt nhất; calendar feature giúp bao nhiêu | train `tft_q_nocal` (TFT không có calendar feature), forecast-bench 7 model trên test set, forecast-explain | bảng MAE, pinball90, cov90 (cả nhóm unseen), hình cột, weight calendar của TFT |
| `tn2_main` | policy nào tốt nhất | cache dự báo train/val/test; train 7 cấu hình RL × 5 seed; evaluate 13 policy × 5 seed trên test set | bảng chính (trung bình ± độ lệch qua seed), so từng ngày với hpa, Welch, Pareto |
| `tn3_startup` | dự báo có lợi hơn khi startup time dài không | evaluate 6 policy với startup trung vị 0, 1, 2, 5, 10 phút | đồ thị V̄ và chi phí theo startup time; bảng lợi ích của fcast:tft_q so với hpa |
| `tn4_pareto` | đánh đổi chi phí - vi phạm | train PPO với w_v = 2, 5, 20, 50 (3 seed); evaluate hpa ρ* 0,5-0,9, fcast P50/P70/P90/P95, PPO 5 mức w_v | đường Pareto mỗi họ policy |
| `tn5_generalize` | dùng được cho institution chưa thấy không | evaluate trên 21 institution train và 5 institution unseen | bảng V̄ và mức đắt hơn oracle của hai nhóm |
| `tn6_sensitivity` | kết luận có đứng vững khi giả định sai không | evaluate với μ thật thấp/cao hơn 20 %, intra-step fluctuation ×1,5 và ×2, SLA 4 ms và 12 ms | bảng V̄ và mức đắt hơn oracle theo từng giả định, hình cột |

Ghi chú về các tham số ghi đè (dùng được cả trong `evaluate --set tên=giá_trị`):

| tham số | nghĩa | policy có biết không |
|---|---|---|
| `startup_s` | trung vị startup time (giây); p90 giữ gấp đôi trung vị như profile; 0 = khởi động tức thì | biết (oracle, fcast tính lead time theo p90) |
| `sla_ms` | ngưỡng p95 latency D. Profile dùng 6 ms nên TN6 thử 4 và 12 ms (cùng tỉ lệ 1 : 1,5 : 3 như 1 / 1,5 / 3 ms trong kế hoạch, vì instance 1/4 vCPU chậm hơn t2.micro 4 lần). D = 4 ms thì ρ_SLA = 0,77; 12 ms thì 0,92 | biết |
| `amplify` | phóng đại intra-step fluctuation: g' = 1 + amplify × (g − 1). Cần đã `prepare cesnet_agg23` | biết qua hệ số b của fcast |
| `mu_scale` | năng lực thật của instance so với profile, ví dụ 0,8 = chậm hơn 20 % | không biết (đây là chỗ thử "đoán sai μ") |

Quantile `p70`, `p95` của `fcast:<model>:pXX` suy ra từ P50 và P90 trong cache, coi sai số dự báo phân phối chuẩn:
P_q = P50 + z_q ÷ z_0,9 × (P90 − P50), z là quantile của phân phối chuẩn chuẩn tắc (z_0,7 = 0,524, z_0,9 = 1,282,
z_0,95 = 1,645). Ví dụ P50 = 100, P90 = 130: P70 = 100 + 0,409 × 30 = 112, P95 = 100 + 1,283 × 30 = 138.

Chưa làm được: scenario B (UPF trên Vigo KPI) và C (AGG23 bước 1 phút) chưa có dữ liệu và cấu hình nên không có
trong TN1-TN6; Telecom Italia và CESNET-TS26 không tải được.

## Thêm một bộ dữ liệu mới

Viết một lớp con của `DatasetAdapter` (xem `nfvscale/data/adapters/cesnet_agg23.py`, khoảng 50 dòng), trả về bảng có
ba cột `series_id`, `t`, `load`, rồi thêm một dòng vào hàm `_registry()` trong `nfvscale/data/__init__.py`.
Các lệnh `prepare`, `validate`, `explore` tự dùng được ngay.

## Từ viết tắt

| viết tắt | viết đầy đủ | nghĩa trong đề tài |
|---|---|---|
| μ | mu | năng lực một instance, đơn vị pps |
| ρ, ρ_SLA | rho | utilization; ρ_SLA là utilization lớn nhất mà vẫn giữ SLA (0,845 với fw_cnf_quarter) |
| 5GC | 5G Core | mạng lõi 5G |
| A2C | Advantage Actor-Critic | thuật toán RL đơn giản hơn PPO, dùng để so |
| AGG23 | CESNET-AGG23 | bộ dữ liệu tải 1 phút, dùng cho intra-step fluctuation |
| AWS | Amazon Web Services | dịch vụ đám mây của Amazon; giá t2.micro, t2.xlarge lấy từ đây |
| CESNET | Czech Education and Scientific NETwork | mạng nghiên cứu quốc gia Séc, nguồn dữ liệu tải |
| CNF | Cloud-native Network Function | VNF chạy trong container (Kubernetes) thay vì máy ảo; khởi động nhanh hơn |
| CPU | Central Processing Unit | bộ xử lý |
| CSV, YAML | Comma-Separated Values, YAML Ain't Markup Language | định dạng file bảng và file cấu hình |
| CT | công thức | công thức đánh số CT1, CT2... trong mục công thức |
| D | delay | ngưỡng p95 latency của SLA (6 ms với fw_cnf_quarter) |
| DQN | Deep Q-Network | thuật toán RL học giá trị của từng action, dùng để so |
| DRL | Deep Reinforcement Learning | RL dùng mạng nơ-ron sâu |
| FaaS | Function as a Service | điện toán dạng hàm (serverless); dữ liệu Huawei FaaS đã bị loại vì không phải NFV |
| Gym | Gymnasium | chuẩn giao diện môi trường cho RL (reset, step); NFVScaleGym tuân theo chuẩn này |
| HPA | Horizontal Pod Autoscaler | bộ tự co giãn của Kubernetes; một policy so sánh |
| IDS | Intrusion Detection System | hệ thống phát hiện xâm nhập; một loại VNF trong các profile |
| KPI | Key Performance Indicator | chỉ số đo hiệu năng |
| LSTM | Long Short-Term Memory | một loại mạng nơ-ron hồi quy cho chuỗi thời gian; lstm_q là bản dự báo quantile |
| M/M/1, M/D/1 | Kendall notation | mô hình hàng đợi một máy phục vụ, thời gian xử lý ngẫu nhiên (M) hoặc cố định (D) |
| MAE | Mean Absolute Error | sai số tuyệt đối trung bình |
| MANO | Management and Orchestration | lớp quản lý và điều phối VNF theo chuẩn ETSI NFV |
| NAT | Network Address Translation | đổi địa chỉ IP; một loại VNF trong các profile |
| NFV | Network Functions Virtualization | chạy chức năng mạng (tường lửa, NAT...) bằng phần mềm trên máy chủ thường thay vì thiết bị chuyên dụng |
| OSM | Open Source MANO | bản MANO mã nguồn mở của ETSI; luật ngưỡng của policy threshold lấy theo nó |
| P10, P50, P90 | 10th / 50th / 90th percentile | quantile 10%, 50% (trung vị), 90% của dự báo |
| p95, p99 | 95th / 99th percentile | phân vị 95%, 99%; p95 latency là mức latency mà 95% gói tin không vượt quá |
| PPO | Proximal Policy Optimization | thuật toán RL chính ở bước 6 |
| PPO-Lagrangian (ppo_lag) | PPO với nhân tử Lagrange | PPO tự chỉnh weight của V để giữ V̄ ≤ 1 % (CT13) |
| pps | packets per second | số gói tin mỗi giây; đơn vị tải của tường lửa. 2.747 pps là lượng một instance fw_cnf_quarter xử lý được mà vẫn giữ SLA |
| RAM | Random Access Memory | bộ nhớ trong |
| RL | Reinforcement Learning | học tăng cường: agent học cách ra quyết định qua thưởng/phạt |
| RQ | Research Question | câu hỏi nghiên cứu (mục 2) |
| SB3 | Stable-Baselines3 | thư viện Python có sẵn PPO, DQN, A2C |
| SLA | Service Level Agreement | cam kết chất lượng; ở đây là p95 latency ≤ 6 ms và packet loss ≤ 0,1% |
| SNDZoo | SNDZoo dataset | bộ dữ liệu của gym cũ (VNF Gym), đã bỏ vì tải giống tổng hợp |
| TB | TensorBoard | trang web xem đồ thị lúc train (reward, V theo số bước) |
| TFT | Temporal Fusion Transformer | model dự báo chuỗi thời gian có attention và chọn biến (Lim et al. 2021); forecaster chính |
| TN | thí nghiệm | thí nghiệm trả lời từng RQ (mục 8) |
| TS24 | CESNET-TimeSeries24 | bộ dữ liệu chuỗi tải theo institution (scenario A) |
| UPF | User Plane Function | thành phần chuyển dữ liệu người dùng trong mạng lõi 5G (scenario B) |
| USD | US dollar | đô la Mỹ, đơn vị chi phí |
| VNF | Virtualized Network Function | một chức năng mạng chạy bằng phần mềm, ví dụ một tường lửa |
