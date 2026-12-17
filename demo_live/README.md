# `demo_live`: Demo Co giãn VNF Firewall Thật trên Docker

Module độc lập nối trực tiếp dữ liệu CESNET (tập `test` / `unseen`), mô hình dự báo **TFT** (`LiveForecaster`) và các policy của `NFVScaleGym` (`HPA`, `Forecast-P90`, `PPO-Margin`, `PPO-Lag-Margin`, ...) với **cụm container Firewall chạy thật** trên Docker.

## Kiến trúc

```text
[Dataset CESNET (test split)] + [Nút bấm bơm tải đột biến (1x..4x)]
                 │  λ(t) × multiplier
                 ▼
     ┌───────────────────────┐      Gọi TFT / Policy của NFVScaleGym
     │  Demo Orchestrator    │ ────────────────────────────────────┐
     │  (demo_live/session)  │                                     ▼
     └───────────┬───────────┘                         [Autoscaler Controller]
                 │ tốc độ bơm tải bước t                (HPA / Forecast / PPO)
                 ▼                                                 │ Docker CLI (0.25 vCPU)
     [Traffic Generator thật] ──► [Load Balancer] ──► [N × Firewall Container] ──► [Backend]
                 │                                                 │
                 └────────── Đo thật: p95 latency, drop, CPU ──────┘
                                             │
                                             ▼
                           [Dashboard web :8055 + docker ps]
```

Hỗ trợ **cả 2 chế độ Firewall** để so sánh trực tiếp trên cùng giao diện:
- **Phương án B (`--mode l4`, mặc định):** Firewall L3/L4 — nạp luật kernel **`nftables` / `iptables`** thật (`--cap-add=NET_ADMIN`) + bộ lọc gói L4 Stateful ACL (`FW_RULES=1200`), bơm gói tin UDP thật (`pps`), đo RTT p95 & rớt gói thật.
- **Phương án A (`--mode l7`):** Firewall WAF L7 — nạp luật kernel `nftables`/`iptables` + **NGINX WAF thật** với bộ luật OWASP regex chặn SQLi/XSS/Path Traversal/Scanner (`403 Forbidden`), bơm HTTP request thật (`rps`).

Mỗi container Firewall (`nfv-fw-1`, `nfv-fw-2`, ...) bị giới hạn cứng **0.25 vCPU** (`--cpu-period=10000 --cpu-quota=2500`, khớp profile `fw_cnf_quarter.yaml`) và **128 MB RAM**.

## Cách chạy nhanh (PowerShell)

Kích hoạt môi trường ảo `.venv` ở thư mục gốc repo:

```powershell
.\.venv\Scripts\Activate.ps1

# 1. Build các Docker image (chỉ cần chạy lần đầu)
python -m demo_live build

# 2. Hiệu chuẩn tự động 1 container Firewall 0.25 vCPU trên máy của bạn (cả L4 và L7)
python -m demo_live calibrate --mode both

# 3. Chạy Demo Web Dashboard (mặc định giống bản hàng đợi: inst_0048, ngày 2024-07-05, 06:00 UTC, 2 cụm HPA vs PPO-Lag-Margin)
python -m demo_live run
```

## Kịch bản trình diễn trước thầy (3–5 phút)

1. Mở 2 cửa sổ cạnh nhau:
   - **Bên trái:** Trình duyệt `http://127.0.0.1:8055`.
   - **Bên phải:** PowerShell theo dõi container firewall thật sinh ra / tắt đi:
     ```powershell
     while ($true) { cls; docker ps --filter label=nfvscale.live=true --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}"; Start-Sleep 1 }
     ```
2. **Kiểm chứng Firewall thật:**
   - Bấm nút **Thử tấn công** trên web (hoặc chạy `docker exec nfv-fw-1 nft list ruleset` để thầy xem bộ luật kernel và bộ đếm gói đang tăng trực tiếp).
3. **So sánh song song 2 cụm Firewall thật trên tập `test` (`inst_0048`, ngày `2024-07-05`, 06:00 UTC — hoặc đổi sang `unseen` như `inst_0068` ngay trên web):**
   - Có thể chọn trực tiếp **Institution** (gom theo cỡ `Lớn`/`Vừa`/`Nhỏ`) và **Ngày** (tập test, kèm thứ trong tuần) ngay trên thanh trên cùng.
   - Chạy **song song tối đa 2 cụm Firewall Docker thật** (Làn 1 `nfv-fw-l0-*` dùng **HPA**, Làn 2 `nfv-fw-l1-*` dùng **PPO-Lag-Margin** hoặc **Forecast-P90 + Look-ahead**; có nút **`+ Thêm phương pháp`** / **`×`** để thêm hoặc bỏ làn thứ 2).
   - Mỗi bước 10 phút dữ liệu được bơm qua **10 lát đo thật**, đồng hồ chạy mượt từng phút (`06:00 → 06:01 → ... → 06:09`), kèm thanh 10 phút xanh/đỏ bấm vào từng phút và nút **‹ Lùi / Tiến ›** + thanh **Tốc độ** giống bản mô phỏng.
   - Đổi phương pháp trên dropdown sẽ **tự lưu lượt cũ** để vẽ chồng thêm lên 3 đồ thị và bảng so sánh.
4. **Thử bơm tải đột biến:** Kéo thanh tải hoặc bấm **Bơm đột biến x2** để xem cụm container thật tự bật thêm ngay lập tức.
5. **So sánh L4 vs L7:** Đổi dropdown **Chế độ** sang **L7 WAF (NGINX)** (tự áp dụng).

## Dọn dẹp sau khi demo

```powershell
python -m demo_live down
```
