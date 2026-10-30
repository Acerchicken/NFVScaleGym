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
│  ├─ profiles/           hồ sơ VNF (năng lực, giá, thời gian khởi động); fw_t2micro.yaml
│  └─ data/
│     ├─ base.py          bảng chuẩn chung cho mọi bộ dữ liệu
│     ├─ tszoo.py         lớp mỏng bọc thư viện cesnet-tszoo
│     ├─ cesnet_ts24.py   CESNET-TimeSeries24 (kịch bản A, chính)
│     ├─ cesnet_agg23.py  CESNET-AGG23 (kịch bản C, bước 1 phút)
│     ├─ vigo_kpi.py      Vigo Network Operator KPIs (kịch bản B, 5G UPF)
│     ├─ validate.py      kiểm tra chất lượng dữ liệu
│     └─ explore.py       mỗi chuỗi cần bao nhiêu máy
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

**Đạt khi:** `pytest -q` báo `22 passed`; `python -m nfvscale info` in ra đường dẫn dữ liệu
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

Gửi lại cho Claude: phần in ra màn hình của `validate cesnet_ts24` và `explore cesnet_ts24`
(hoặc file `summary.csv`) để chốt danh sách chuỗi cho bước 2.

## Thêm một bộ dữ liệu mới

Viết một lớp con của `DatasetAdapter` (xem `nfvscale/data/cesnet_agg23.py`, khoảng 50 dòng), trả về bảng có
ba cột `series_id`, `t`, `load`, rồi thêm một dòng vào hàm `_registry()` trong `nfvscale/data/__init__.py`.
Các lệnh `prepare`, `validate`, `explore` tự dùng được ngay.
