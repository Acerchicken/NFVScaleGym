# NFVScaleGym

Môi trường học tăng cường (Gymnasium) cho bài toán **tự động co giãn VNF**, chạy trên **tải mạng thật**
(trace-driven): lấy lưu lượng đo được của mạng CESNET rồi mô phỏng một cụm máy chạy tường lửa phải gánh lưu lượng đó.

Kế hoạch đầy đủ (8 bước, công thức, thí nghiệm): https://claude.ai/artifact/MUbXd2jkzDdEm3CJiHw5ZJ

Hiện xong **bước 0** (khung repo) và **bước 1** (lớp dữ liệu). Mô phỏng, môi trường gym, chính sách và đánh giá là các bước sau.

## Cấu trúc

```
NFVScaleGym/
├─ nfvscale/
│  ├─ cli.py              dòng lệnh: python -m nfvscale <lệnh>
│  ├─ paths.py            đường dẫn (dữ liệu mặc định ở .\Data, đổi bằng biến NFV_DATA)
│  ├─ scenario.py         đọc configs/scenarios/*.yaml, lấy chuỗi tải của một cơ quan theo train/val/test
│  ├─ provenance.py       bảng nguồn gốc tham số
│  ├─ profiles/           hồ sơ VNF (năng lực, giá, khởi động, SLA), mỗi số có nguồn và loại
│  │                      startup_templates.yaml: mẫu khởi động container và máy ảo
│  ├─ env/
│  │  ├─ episode.py       dữ liệu theo ngày + một lượt chạy một ngày (dùng chung cho Gym và evaluate)
│  │  └─ gym_env.py       môi trường Gymnasium NFVScaleEnv
│  ├─ policies/           baseline static, threshold, hpa, oracle và fcast:<mô hình>
│  ├─ forecast/           bộ dự báo: features (bảng + biến lịch), simple, neural (TFT, LSTM), bench, explain
│  ├─ eval/               evaluate, compare (Welch, Pareto), plot-day
│  ├─ sim/
│  │  ├─ queueing.py      công thức CT2-CT6 (số instance cần, mức bận, trễ p95, rho_SLA, mất gói)
│  │  ├─ startup.py       bốc thời gian khởi động (CT7)
│  │  ├─ intrastep.py     dao động trong 10 phút lấy từ CESNET-AGG23 (CT8)
│  │  ├─ engine.py        Simulator: chạy từng bước, tính V, mất gói, instance-giờ (CT9)
│  │  ├─ packet.py        mô phỏng từng gói tin để kiểm chứng
│  │  └─ check.py         lệnh check-sim
│  └─ data/
│     ├─ base.py          bảng chuẩn chung cho mọi bộ dữ liệu
│     ├─ tszoo.py         lớp mỏng bọc thư viện cesnet-tszoo
│     ├─ cesnet_ts24.py   CESNET-TimeSeries24 (kịch bản A, chính)
│     ├─ cesnet_agg23.py  CESNET-AGG23 (kịch bản C, bước 1 phút)
│     ├─ vigo_kpi.py      Vigo Network Operator KPIs (kịch bản B, 5G UPF)
│     ├─ validate.py      kiểm tra chất lượng dữ liệu
│     └─ explore.py       mỗi chuỗi cần bao nhiêu máy
├─ configs/scenarios/     kịch bản: chuỗi nào, hồ sơ VNF nào, chia ngày thế nào
├─ docs/emails/           thư xin dữ liệu 5G3E và 5GC-Bench (bản nháp)
├─ tests/                 test chạy trên file HDF5 giả cùng định dạng, không cần mạng
├─ Data/                  (git bỏ qua) dữ liệu tải về + bảng chuẩn
└─ results/               (git bỏ qua) kết quả, báo cáo
```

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
python -m nfvscale download vigo_kpi             # nhỏ, dùng sau cho kịch bản 5G

# 2. Đưa về bảng chuẩn Data\processed\<bộ>\series.parquet
python -m nfvscale prepare cesnet_ts24           # vài phút
python -m nfvscale prepare cesnet_agg23
python -m nfvscale prepare vigo_kpi

# 3. Kiểm tra chất lượng
python -m nfvscale validate cesnet_ts24
python -m nfvscale validate cesnet_agg23
python -m nfvscale validate vigo_kpi

# 4. Khám phá theo hồ sơ tường lửa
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

`explore` (file `results\explore\<bộ>__<hồ sơ>\summary.csv`):

| cột | nghĩa |
|---|---|
| `mean`, `p99` | tải trung bình và tải ở phân vị 99 (99 % thời gian thấp hơn mức này), đơn vị pps |
| `c_peak` | số máy cần lúc cao điểm = trần( p99 / (mu × rho) ). Ví dụ p99 = 250.000 pps, mu = 13.000, rho = 0,8: 250.000 / 10.400 = 24,04, làm tròn lên thành 25 máy |
| `c_mean` | như trên nhưng với tải trung bình |
| `p99_over_mean` | đỉnh gấp mấy lần trung bình. Càng lớn thì co giãn càng có lợi so với để cố định |
| `daily_acf` | độ giống nhau giữa hôm nay và hôm qua (từ -1 đến 1). Gần 1 là dễ dự báo |
| `eligible` | True nếu 3 ≤ c_peak ≤ 40, thiếu ≤ 5 %, không ERROR. Danh sách nằm ở `eligible_series.txt` |

Danh sách chuỗi đã chốt (30/10/2026) nằm trong `configs/scenarios/`:

- `A_fw_cesnet.yaml`: kịch bản chính, hồ sơ `fw_cnf_quarter`, 26 cơ quan (21 để train, 5 giữ riêng làm cơ quan "chưa thấy").
- `A_t2micro_check.yaml`: kiểm tra phụ với `fw_t2micro` trên 7 cơ quan lớn.

## Bước 2: hồ sơ VNF và bảng nguồn gốc

```powershell
python -m nfvscale profiles
python -m nfvscale provenance --scenario A_fw_cesnet
```

`profiles` in một bảng các hồ sơ VNF. Cột cuối cho biết từng số là loại gì:
Đ = đo thật trong bài báo, S = suy ra từ số đo bằng một phép tính, T = dẫn tài liệu (bảng giá), G = giả định.

| hồ sơ | dùng cho | μ (năng lực một instance) |
|---|---|---|
| `fw_cnf_quarter` | kịch bản A, chính | 3.250 gói/s (13.000 × 1/4 vCPU) |
| `fw_t2micro` | kiểm tra phụ trên 7 cơ quan lớn | 13.000 gói/s |
| `ids_snort_t2micro`, `nat_t2micro`, `nat_t2xlarge` | dự phòng, mở rộng | 13.000 / 9.000 / 26.000 gói/s |
| `upf_oai_1core` | kịch bản B (5G UPF) | 665 phiên (1 lõi bận 100 %); 500 phiên ở mức bận 75 % |

`provenance` in bảng "tham số, giá trị, lấy từ đâu, loại" của kịch bản và ghi bản Markdown vào
`results\provenance\A_fw_cesnet.md` để dán vào chương phương pháp. Hàng `c_min, c_max` chỉ có khoảng
giá trị thật khi đã `prepare cesnet_ts24`.

**Đạt khi:** bảng có đủ các hàng tải, năng lực, dao động trong bước, ngưỡng SLA, trễ cơ bản, khởi động, giá,
c_min/c_max; hàng nào cũng có nguồn và loại.

Một số đáng chú ý trong bảng: `ρ_SLA` là mức bận tối đa mỗi instance mà vẫn giữ SLA (CT5):

    ρ_SLA = 1 − ln(20) ÷ (μ × (D − trễ cơ bản))

- μ: năng lực một instance (gói/giây); D: ngưỡng trễ p95 (giây); trễ cơ bản: phần trễ cố định (giây); ln(20) ≈ 3,0.
- Ví dụ `fw_cnf_quarter`: μ = 3.250, D = 6 ms, trễ cơ bản 0,05 ms → 1 − 3,0 ÷ (3.250 × 0,00595) = 1 − 3,0 ÷ 19,3 = 0,845.
  Nghĩa là mỗi instance được bận tối đa 84,5 %.
- Vì sao D = 6 ms mà không phải 1,5 ms: instance chỉ có 1/4 vCPU nên xử lý mỗi gói chậm gấp 4. Giữ D = 1,5 ms thì
  ρ_SLA chỉ còn 0,38 (phải chạy instance gần như rảnh). Giữ tích μ × D = 19,5 như bản t2.micro thì hai hồ sơ có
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

`check-sim` chạy bốn phần (mất khoảng 10-30 giây) và ghi chi tiết vào `results\check_sim\<kịch bản>\`:

1. **Ví dụ số trong kế hoạch**: code phải ra đúng các con số ở mục 5 (9 instance, mức bận 0,769, p95 1,0 ms,
   ρ_SLA 0,846, mất gói 13,3 %, c hiệu dụng 8,8, 216 instance-giờ). Mỗi dòng phải là `OK`.
2. **Mô phỏng từng gói, mức bận cố định**: cho gói đến ngẫu nhiên vào một instance và đo trễ của từng gói,
   rồi so p95 đo được với công thức CT4. Cột "lệch" phải dưới 10 %. Cột cuối là p95 nếu mỗi gói tốn đúng chừng ấy
   thời gian xử lý (M/D/1): thấp hơn khoảng một nửa, tức công thức M/M/1 ta dùng là cách tính thận trọng (trễ thật
   có lẽ còn thấp hơn).
3. **Bước 10 phút thật**: lấy 20 bước ngẫu nhiên của các cơ quan trong kịch bản, đặt số instance theo CT2 với ρ_SLA,
   cho tải lên xuống từng phút theo CESNET-AGG23, mô phỏng từng gói rồi so p95 từng phút với công thức.
   Cần ít nhất 95 % số phút lệch dưới 10 %.
4. **Simulator**: tải đến = tải phục vụ + tải bỏ; cùng seed thì cùng kết quả; trễ tăng khi tải tăng; số instance
   luôn trong [c_min, c_max]. Mỗi dòng phải là `OK`.

**Đạt khi:** `pytest -q` qua hết và `check-sim` in `KẾT LUẬN: ĐẠT`. Nếu chưa `prepare cesnet_agg23`, check-sim
in dòng `CHÚ Ý` và chạy không có dao động trong bước (vẫn đạt, nhưng phần 3 dễ hơn thực tế).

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

`evaluate` chạy 4 chính sách trên 21 cơ quan × 28 ngày của tập val (bỏ ngày có hơn 20 % ô thiếu), với 5 seed,
tức khoảng 11.700 lượt chạy một ngày, mất khoảng 3-5 phút. Muốn thử nhanh: thêm `--seeds 1 --max-days 3`.
Cùng một (seed, cơ quan, ngày), mọi chính sách gặp đúng cùng tải, cùng dao động trong 10 phút và cùng thời gian
khởi động, nên khác biệt chỉ do cách quyết định.

Bốn chính sách:

| tên | quyết định thế nào |
|---|---|
| `static` | luôn giữ số instance cần ở mức tải P99 của tập train |
| `threshold` | mức bận > 0,8 hai bước liền thì +1; < 0,4 hai bước liền thì −1; nghỉ 2 bước sau mỗi lần đổi |
| `hpa` | Kubernetes HPA (CT11): c mới = trần(c × ρ ÷ 0,6), giữ nguyên nếu lệch mục tiêu dưới 10 % |
| `oracle` | biết trước tải thật (cả từng phút) của bước này và bước sau, cấp vừa đủ với ρ_SLA. Là trần có thể đạt |

Đổi tham số bằng dấu hai chấm, ví dụ `hpa:0.7` hoặc `threshold:0.85,0.3`.

`compare` in bảng (trung bình ± độ lệch chuẩn qua các seed), kiểm định Welch so với `hpa`, hình
`pareto.png`, và tự kiểm tra thứ tự. Cách đọc các cột:

| cột | nghĩa |
|---|---|
| vi phạm V̄ | % thời gian vi phạm SLA (CT14). 1 % ≈ 14 phút mỗi ngày |
| mất gói | % gói bị bỏ vì quá tải |
| instance-giờ/ngày | chi phí trung bình một cơ quan một ngày (CT9). Nhân với 0,003 USD ra tiền |
| lần scale/ngày | số bước có thêm hoặc bớt instance. Nhiều quá là "giật" |
| cấp thừa O, cấp thiếu U | so với số instance thật sự cần ở mỗi bước (CT15) |
| đắt hơn oracle | (chi phí − chi phí oracle) ÷ chi phí oracle |

**Đạt khi** `compare` in `KẾT LUẬN: ĐẠT`, tức: oracle vi phạm dưới 1 % và không chính sách nào vừa rẻ hơn vừa
ít vi phạm hơn nó; static vi phạm dưới 1 % và đắt nhất; hpa, threshold rẻ hơn static nhưng vi phạm nhiều hơn oracle.
Một chính sách được phép rẻ hơn oracle nếu nó cấp thiếu (ví dụ threshold rẻ hơn 4 % nhưng vi phạm gấp 30 lần):
đó là đánh đổi, không phải lỗi.

Phần "So từng ngày với hpa" so hai chính sách trên cùng cơ quan, cùng ngày: "tốt hơn ở 90 % số ngày" nghĩa là
trong 100 ngày thì 90 ngày chính sách đó vi phạm ít hơn (hoặc rẻ hơn) hpa. Không dùng kiểm định Welch qua seed ở
đây vì với baseline các seed gần như trùng nhau; Welch dành cho PPO ở bước 6.

`plot-day` vẽ một ngày (mặc định cơ quan tải lớn nhất ngày đó, đổi bằng `--series inst_0002`) vào
`results\A_fw_cesnet\val\plots\`: vùng xám là tải quy ra instance, đường đứt đen là số instance thật sự cần,
mỗi màu là số instance một chính sách cấp; ô dưới là % vi phạm của từng bước.

Môi trường Gym dùng trong code (bước 6 sẽ train PPO trên nó):

```python
from nfvscale.env import NFVScaleEnv
env = NFVScaleEnv("A_fw_cesnet", split="train", forecast=None)   # forecast="tft_q" (bước 5) hoặc "perfect"
obs, info = env.reset(seed=0)
obs, reward, done, truncated, info = env.step(3)   # hành động 0..4 = thêm -2, -1, 0, +1, +2 instance
```

Khi `mode="train"` (mặc định) mỗi episode bốc ngẫu nhiên một cơ quan, một ngày, nhân μ với một số trong 0,85-1,15
và nhân thời gian khởi động với một số trong 0,25-4 (domain randomization). `mode="eval"` tắt phần nhiễu này.

## Bước 5: bộ dự báo (TFT, LSTM phân vị và bốn bộ đơn giản)

Bước này cần thêm thư viện pytorch-forecasting (kéo theo torch và lightning, khoảng 1 GB). Cài một lần:

```powershell
pip install -e ".[dev,forecast]"
pytest -q
```

Các bước chạy, theo thứ tự:

```powershell
# 1. Train thử thật nhanh để biết máy chạy được (vài chục giây mỗi mô hình)
python -m nfvscale forecast-train --scenario A_fw_cesnet --model tft_q --quick
# 2. Train bản đầy đủ (mỗi mô hình khoảng 30-60 phút trên CPU, ghi đè bản thử)
python -m nfvscale forecast-train --scenario A_fw_cesnet --model tft_q
python -m nfvscale forecast-train --scenario A_fw_cesnet --model lstm_q
# 3. Dự báo trên tập val, lưu bộ đệm dự báo, chấm điểm 6 mô hình
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models naive season_day season_week holt_winters lstm_q tft_q
# 4. TFT dựa vào biến nào, nhìn lại bao xa
python -m nfvscale forecast-explain --scenario A_fw_cesnet --model tft_q
# 5. Dùng dự báo để co giãn, so với hpa và oracle trên tập val
python -m nfvscale evaluate --scenario A_fw_cesnet --policies hpa fcast:season_week fcast:tft_q oracle --split val --out results\A_fw_cesnet\val_fcast
python -m nfvscale compare results\A_fw_cesnet\val_fcast
# 6. (cho bước 6) bộ đệm dự báo của tập train và test, để PPO đọc
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q season_week --split train
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q season_week --split test
```

Từng lệnh làm gì và ghi ra đâu:

| lệnh | làm gì | ghi ra |
|---|---|---|
| `pip install -e ".[dev,forecast]"` | cài thêm pytorch-forecasting, torch, lightning | thư viện trong môi trường Python đang dùng |
| `forecast-train --model tft_q --quick` | train thử trên 20 cơ quan, 2 vòng × 20 lô, chỉ để biết mọi thứ chạy | `runs\forecast\A_fw_cesnet\tft_q\` (bị bản đầy đủ ghi đè) |
| `forecast-train --model tft_q` | đọc 224 cơ quan đủ dữ liệu (bỏ 5 cơ quan unseen), train TFT tối đa 30 vòng × 300 lô × 128 cửa sổ; tự dừng khi sai số trên val không giảm 4 vòng liền | `runs\forecast\A_fw_cesnet\tft_q\best.ckpt` (mô hình tốt nhất), `train_info.json` (thời gian, số vòng, val_loss), `scales.json` (trung vị dùng để chuẩn hóa), `log\` (sai số từng vòng) |
| `forecast-train --model lstm_q` | như trên cho LSTM phân vị | `runs\forecast\A_fw_cesnet\lstm_q\` |
| `forecast-bench` | dự báo P10, P50, P90 cho 6 bước tới tại mọi bước 10 phút của tập val, cho cả 26 cơ quan; so với tải thật rồi tính điểm | màn hình: bảng điểm và điều kiện đạt; `results\forecast\A_fw_cesnet\bench_val.csv`; bộ đệm `results\forecast\A_fw_cesnet\<mô hình>\pred_val.parquet` |
| `forecast-explain` | lấy 4.000 cửa sổ val ngẫu nhiên, đọc trọng số chọn biến và attention bên trong TFT | `results\forecast\A_fw_cesnet\tft_q\explain.png`, `explain.json`, `explain_variables.csv` |
| `evaluate --policies ... fcast:tft_q ...` | như bước 4, thêm chính sách co giãn theo P90 của bộ dự báo (đọc bộ đệm của lệnh bench) | `results\A_fw_cesnet\val_fcast\` |
| `compare results\A_fw_cesnet\val_fcast` | bảng so sánh, so từng ngày với hpa, hình Pareto | màn hình và `results\A_fw_cesnet\val_fcast\` |
| `forecast-bench --split train` / `--split test` | tạo bộ đệm dự báo cho tập train (PPO học) và test (đánh giá cuối) | `results\forecast\A_fw_cesnet\<mô hình>\pred_train.parquet`, `pred_test.parquet` |

Sáu mô hình:

| tên | dự báo thế nào |
|---|---|
| `naive` | mọi bước tới = tải bước vừa rồi |
| `season_day` | tải cùng giờ hôm qua |
| `season_week` | tải cùng giờ tuần trước |
| `holt_winters` | làm trơn hàm mũ có chu kỳ ngày: giữ một "mức" và một "dáng ngày", cập nhật dần sau mỗi bước |
| `lstm_q` | mạng LSTM đọc 144 bước quá khứ (1 ngày) cùng biến lịch, ra P10, P50, P90 cho 6 bước tới |
| `tft_q` | Temporal Fusion Transformer, cùng đầu vào và cùng đầu ra với lstm_q |

Hai mô hình mạng nơ-ron cùng đọc: tải quá khứ (chia trung vị tải train của cơ quan, rồi lấy log(1 + x) để vài đỉnh
gấp 40 lần không lấn át), số luồng, giờ trong ngày, thứ trong tuần (theo giờ Praha), cờ ngày lễ Séc, cờ kỳ nghỉ
đại học (ước lượng: 23/12-1/1 và tháng 7-8), mã cơ quan và cỡ cơ quan (nhỏ, vừa, lớn). Bốn bộ đơn giản lấy P10, P90
từ sai số của chính nó trên 4 tuần cuối tập train.

Cách đọc bảng của `forecast-bench` (MAE, pinball90, width tính theo số instance: sai 2.746 pps là sai 1 instance):

| cột | nghĩa | tốt khi |
|---|---|---|
| MAE | trung bình \|P50 − tải thật\|. MAE_h1, MAE_h6: chỉ dự báo 10 phút tới, 60 phút tới | nhỏ |
| MAE_rel | sai số so với tải điển hình của cơ quan (0,40 = sai 40 %), trung vị qua các cơ quan | nhỏ |
| pinball90 | điểm của P90 (CT12): đoán thấp bị phạt gấp 9 lần đoán cao | nhỏ |
| cov90 | % số lần tải thật ≤ P90 | gần 90 % |
| cov10 | % số lần tải thật < P10 | gần 10 % |
| width | P90 − P10 trung bình | hẹp, miễn cov90 và cov10 vẫn đúng |

Dòng `series = unseen` là 5 cơ quan mô hình chưa từng thấy lúc train: cho biết mô hình có dùng được cho cơ quan mới.

**Đạt khi** `forecast-bench` in `KẾT LUẬN: ĐẠT`, tức MAE của tft_q thấp hơn season_week và tải thật ≤ P90 ở
85-95 % số lần; và `forecast-explain` in `OK biến lịch có trọng số khác 0`. TFT thắng hay thua LSTM đều được ghi
lại (dòng "Ghi nhận"), không phải điều kiện đạt.

Chính sách `fcast:<mô hình>` đặt c = trần(max P90 của bước này và các bước đến khi instance mới kịp khởi động
× b ÷ (μ × ρ_SLA)), với b là đỉnh phút điển hình so với trung bình 10 phút (lấy từ AGG23, khoảng 1,1-1,2).
Ví dụ P90 = 20.000 pps, b = 1,15: 20.000 × 1,15 ÷ 2.746 = 8,4, cấp 9 instance. Nó giống oracle nhưng thay tải thật
bằng dự báo, nên khoảng cách tới oracle chính là cái giá của sai số dự báo. `fcast:tft_q:p50` dùng P50 thay P90.

Môi trường Gym đọc cùng bộ đệm: `NFVScaleEnv("A_fw_cesnet", forecast="tft_q", horizon=6)` thêm P50, P90 của 6 bước
tới vào quan sát. Cần đã chạy `forecast-bench` cho tập tương ứng; thiếu thì báo lỗi kèm lệnh cần chạy.

Máy cần khoảng 4-6 GB RAM trống khi train bản đầy đủ (224 cơ quan × 40 tuần). Nếu thiếu, thêm `--max-series 80`.

## Thêm một bộ dữ liệu mới

Viết một lớp con của `DatasetAdapter` (xem `nfvscale/data/cesnet_agg23.py`, khoảng 50 dòng), trả về bảng có
ba cột `series_id`, `t`, `load`, rồi thêm một dòng vào hàm `_registry()` trong `nfvscale/data/__init__.py`.
Các lệnh `prepare`, `validate`, `explore` tự dùng được ngay.
