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

**Đạt khi:** `pytest -q` báo `55 passed` (con số này tăng dần qua các bước); `python -m nfvscale info` in ra đường dẫn dữ liệu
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

## Thêm một bộ dữ liệu mới

Viết một lớp con của `DatasetAdapter` (xem `nfvscale/data/cesnet_agg23.py`, khoảng 50 dòng), trả về bảng có
ba cột `series_id`, `t`, `load`, rồi thêm một dòng vào hàm `_registry()` trong `nfvscale/data/__init__.py`.
Các lệnh `prepare`, `validate`, `explore` tự dùng được ngay.
