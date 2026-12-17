# Bàn giao: sửa `demo_live` (2026-12-17)

## Yêu cầu của Duong
- Đã duyệt: (1) sửa prefetch và đọc CPU từ cgroup; (2) tách lõi CPU, kéo dài lát đo; (3) chỉnh trần container, thời gian khởi động, hiệu chuẩn.
- Mới nhất: dữ liệu CESNET không có nội dung gói, vậy có nên chỉ dùng L4 không; nghiên cứu một kịch bản demo khả thi và đơn giản nhất. Đã trả lời: chỉ dùng L4.
- Đã đề xuất, chưa được duyệt: đổi nút "Thử tấn công" ở L4 sang quét cổng bị cấm và IP nguồn trong danh sách đen do `nftables` chặn, hiện bộ đếm từng luật.

## Đã sửa trong code
- `index.html`: nhả cờ `busy` trước `show()` để prefetch chạy; nhịp phát theo thời gian chạy thật của 3 bước gần nhất; không poll container khi đang phát.
- `docker_ctrl.py`, `fw_l4/main.go`: CPU/RAM đọc từ cgroup qua `/healthz`, bỏ `docker stats`. `docker run`/`docker rm` xong trước khi bơm tải; container mới vào LB sau startup time đúng tỉ lệ (30 s / 600 s x thời gian bước). Lỗi bật container được báo ra thay vì bị nuốt. `_pin_cpus`: 1/4 lõi mỗi làn, 1/2 cho hạ tầng.
- `backend/main.go`: 4 goroutine đọc UDP (1 goroutine bị nghẽn ở khoảng 32.000 pps tổng).
- `session.py`: bước thật 6 s; policy dùng rho = tải đo được / (c x mu_real), không trộn CPU.
- `calibrate.py`: mu_real = tải lớn nhất đạt SLA / 0,845.

## Đã đo (cụm thử riêng, Docker Desktop 16 CPU, cgroup v1)
- Bản cũ: chu kỳ khoảng 9,5 s cho 3 s bơm tải. Bản mới: phần thừa của một lượt bơm còn khoảng 0,33 s (chưa gồm TFT và lệnh scale).
- 8+8 container, 1.000 pps/container: không tách lõi 31 và 27/50 lát vi phạm; có tách lõi 3 và 2/50. Khi làn 1 co giãn 5<->8: 3 và 2/60.
- 16+16 container ở 1.000 pps/container (16.000 pps/làn) vẫn vi phạm gần hết các lát.
- 1 container, 1.200 luật: CPU khoảng 96 % ở 1.200 pps, bắt đầu vượt SLA quanh 1.800 đến 2.000 pps.

## Cập nhật 20:15 cùng ngày, trên máy của Duong
- Đã build lại image. Hiệu chuẩn theo ngưỡng SLA: 2.040 pps/container với 1.200 luật, 1.293 pps với 20.000 luật. Chọn 20.000 luật (K = 0,4708).
- Kịch bản `inst_0068`, 2024-05-20, 16:00 đến 18:40 trên container thật (160 phút): HPA 43 phút vi phạm, PPO-Lag-Margin 3 (simulator: 35 và 0). Số container của HPA khớp simulator ở cả 16 bước. Với 1.200 luật: 54 và 8.
- Trang web: 10 lần chuyển bước liên tiếp không còn khoảng chờ ở tốc độ 1x; chỉ chờ khoảng 8 s cho bước đầu tiên.

## Còn lại
1. Nút "Thử tấn công" ở L4: đã đề xuất, chờ Duong quyết.
2. Chế độ L7 vẫn dùng hiệu chuẩn theo cách cũ, không dùng trong kịch bản.

## Kịch bản L4
Dữ liệu đã xử lý chỉ có số gói, số flow và số byte mỗi khoảng thời gian, không có địa chỉ, cổng hay payload. Tốc độ gói là thật; nội dung gói ở cả L4 và L7 đều do bộ bơm tải tạo ra. L4 khớp mô hình luận văn vì năng lực tính bằng pps.

Quét bằng simulator 63 ngày test của 12 institution (`demo_live/dev/`). Cửa sổ 2 giờ, số phút vi phạm HPA / PPO-Lag-Margin:
- `inst_0053`, 2024-05-30, 13:40: 44 / 0; HPA 1 đến 2 container, PPO 3.
- `inst_0003`, 2024-05-20, 16:10: 38 / 0; HPA 3 đến 11, PPO 9 đến 11; cần 3 đến 8.
- `inst_0068` (unseen), 2024-05-20, 16:30: 35 / 0; HPA 3 đến 7, PPO 7 đến 8; cần 2 đến 5.

Trung bình cả 63 ngày: SARate 94,0 % so với 99,6 %; instance-giờ 75,2 so với 136,6. Các cửa sổ trên được chọn để minh họa, nên khi trình bày phải nói rõ và kèm số trung bình, gồm cả chi phí cao hơn của PPO.

## Giới hạn trên cloud
`Data/` và `runs/` (dữ liệu và model đã train) không có trong git, nên cloud không chạy được demo với TFT/PPO thật. Số đo độ trễ và hiệu chuẩn phải làm trên máy của Duong. Sửa code, unit test và tài liệu thì làm được.
