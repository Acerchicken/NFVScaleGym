# Kết quả cải thiện bước 2 (Scaling): tăng SARate và giảm dao động

Ngày chạy: 2026-12-04. Chạy trên máy cloud của Claude (không phải máy của Duong), test set của kịch bản A
(21 institution, 1.155 ngày, 5 seed). Cấu hình để chạy lại trên máy Duong: `configs/experiments/tn7_stability.yaml`.

## 1. Kết luận chính

1. **Mục tiêu tối ưu** được viết lại thành: *tối thiểu chi phí sao cho SARate ≥ 98 %; trong các phương án đạt thì chọn
   phương án ít dao động hơn* (mục 2).
2. **Phương án rẻ nhất đạt SARate ≥ 98 %** là policy dự báo không dùng RL:
   `fcast:tft_q:p99+b90` (SARate 98,09 %, 83,1 instance-giờ/ngày). Nó rẻ ngang PPO tốt nhất (84,8, chênh lệch không có
   ý nghĩa thống kê, p = 0,48) nhưng dao động ít hơn 33 %.
3. **Nếu ưu tiên ít dao động**: thêm bộ lọc `o1` (`fcast:tft_q:p99+b90+o1`) giảm dao động 46 % mà chỉ tốn thêm 1,5 %
   (98,14 %, 84,4 instance-giờ, 3,8 lần dao động/ngày). Bộ lọc `db` giảm dao động mạnh nhất (−83 %, còn 1,2 lần/ngày)
   nhưng tốn thêm 4,2 %.
4. **Phương pháp dùng dự báo vốn đã ít dao động**: không cần sửa gì, `fcast:tft_q` dao động 5,1 lần/ngày, trong khi HPA
   24,0 lần và oracle 14,5 lần. Nó còn hơi *chậm* (đổi số instance ít hơn nhu cầu thật 25 lần/ngày).
5. **Những gì không giúp được**: hiệu chỉnh quantile online (aci), làm mượt scale-in (sm) và train lại PPO có "trí nhớ"
   (PPO@margin_mem_o1) đều không đạt tiêu chí. Không giải pháp nào tăng SARate được ≥ 1 điểm với chi phí ≤ +10 % ngoài
   việc đơn giản là nâng quantile.

## 2. Mục tiêu tối ưu của bước 2

> **Tối thiểu chi phí C sao cho SARate ≥ 98 %.**
> Nếu hai phương án gần bằng chi phí (chênh < 2 %), chọn phương án có N_osc nhỏ hơn.

Ký hiệu:

- **SARate** (Service Accessed Rate): phần trăm số phút trong ngày mà dịch vụ đạt SLA (độ trễ p95 ≤ 6 ms và không mất
  gói). SARate = 1 − V, trong đó V là tỉ lệ phút vi phạm SLA.
  Ví dụ một ngày có 1.440 phút, 20 phút vi phạm: V = 20 / 1.440 = 1,4 %, SARate = 98,6 %, đạt mục tiêu.
- **C** (chi phí): tổng số instance-giờ trong ngày. Ví dụ 3 instance chạy suốt 24 giờ là 72 instance-giờ.
- **N_osc** (số lần dao động): số lần trong ngày policy vừa thêm instance rồi lại bớt (hoặc ngược lại) trong vòng
  30 phút (3 bước). Ví dụ 4 → 6 → 6 → 4: thêm 2 lúc 10:00, bớt 2 lúc 10:20, tính là 1 lần dao động.

Vì sao 98 %: oracle (biết trước tải thật) chỉ đạt tối đa 99,32 % do trần c_max (mục 6), HPA đạt 94,1 %,
fcast:tft_q đạt 96,4 %. 98 % là mức khó nhưng đạt được.

## 3. Bảng giải thích các cột

| Cột trong bảng | Ký hiệu | Nghĩa | Tốt khi |
|---|---|---|---|
| SARate (%) | SARate | % số phút đạt SLA | cao |
| Chi phí (instance-giờ/ngày) | C | tổng giờ chạy của mọi instance trong ngày | thấp |
| Số lần dao động/ngày | N_osc | thêm rồi bớt (hoặc bớt rồi thêm) trong vòng 30 phút | thấp |
| Đổi nhiều hơn nhu cầu (lần/ngày) | jitter | (số bước policy đổi số instance) − (số bước nhu cầu thật đổi). Dương: dao động thừa. Âm: phản ứng chậm hơn nhu cầu | gần 0 |
| % thời gian thiếu instance | τ_U (time Under) | % số bước có ít instance hơn mức cần thật | thấp |
| % thời gian thừa instance | τ_O (time Over) | % số bước có nhiều instance hơn mức cần thật | thấp |

"Mức cần thật" là số instance oracle chọn khi biết trước tải từng phút.
Ví dụ jitter = −25: trong ngày nhu cầu đổi 40 lần mà policy chỉ đổi 15 lần, nên policy chậm hơn nhu cầu.
Ví dụ τ_O = 33 %: 1/3 số bước trong ngày đang chạy nhiều instance hơn cần.

Trong code, các cột này nằm trong `results/.../episodes.csv` (`sarate, inst_hours, n_osc, jitter, tau_under, tau_over`);
lệnh `compare` in ra tên cột dễ đọc như cột đầu của bảng trên.

## 4. Bảng kết quả chính (test set, trung bình 5 seed)

Nhóm 1: phương pháp tham chiếu

| Policy | SARate (%) | Chi phí | Số lần dao động/ngày (N_osc) | Đổi nhiều hơn nhu cầu (jitter) | % thời gian thiếu (τ_U) | % thời gian thừa (τ_O) |
|---|---|---|---|---|---|---|
| oracle (biết trước tải) | 99,32 | 56,2 | 14,5 | −11,5 | 0,0 | 12,8 |
| static (luôn đủ cho P99) | 98,60 | 177,1 | 0,0 | −35,6 | 1,5 | 94,7 |
| threshold | 91,61 | 53,4 | 0,8 | −31,1 | 9,7 | 16,0 |
| hpa | 94,10 | 60,0 | 24,0 | −0,5 | 6,5 | 23,9 |
| fcast:tft_q (P90) | 96,39 | 63,4 | 5,1 | −24,8 | 3,8 | 33,3 |
| fcast:tft_q:p95 | 97,10 | 68,6 | 5,7 | −23,5 | 2,9 | 39,1 |
| fcast:tft_q:p99 | 97,88 | 78,7 | 6,7 | −21,2 | 1,9 | 48,2 |
| ppo:fcast:tft_q@margin | 97,93 | 82,8 | 8,5 | −18,4 | 1,8 | 49,2 |

Nhóm 2: các phương án đạt SARate ≥ 98 % (xếp theo chi phí)

| Policy | SARate (%) | Chi phí | N_osc | jitter | τ_U (%) | τ_O (%) |
|---|---|---|---|---|---|---|
| **fcast:tft_q:p99+b90** | 98,09 | **83,1** | 7,0 | −20,3 | 1,6 | 51,3 |
| **fcast:tft_q:p99+b90+o1** | 98,14 | 84,4 | **3,8** | −24,1 | 1,5 | 52,3 |
| ppo:fcast:tft_q@margin_mem_o1 (train lại) | 98,03 | 84,8 | 10,4 | −15,6 | 1,6 | 49,0 |
| fcast:tft_q:p99+db | 98,29 | 86,6 | **1,2** | −30,2 | 1,4 | 64,4 |
| ppo:fcast:tft_q@margin+db | 98,31 | 90,6 | 2,0 | −28,7 | 1,3 | 64,7 |
| static | 98,60 | 177,1 | 0,0 | −35,6 | 1,5 | 94,7 |

Đọc bảng: muốn SARate ≥ 98 % thì phải trả khoảng 83 instance-giờ/ngày, gấp 1,5 lần oracle (56). Phần chênh này là
"giá của sai số dự báo".

Ý nghĩa các hậu tố: `:p99` dùng mức dự báo P99 thay cho P90; `+b90` hệ số đỉnh trong bước lấy quantile 90 % thay cho
trung vị; `+o1` chỉ bớt instance khi dự báo 1 giờ tới cho phép; `+db` chỉ bớt khi thừa ít nhất 2 instance
(chi tiết trong `nfvscale/policies/tuned.py`).

## 5. Đánh giá theo tiêu chí của kế hoạch (mục 5 và 7)

Kiểm định: Wilcoxon cặp theo ngày (1.155 cặp), ngưỡng p < 0,05.

| Giải pháp | So với | Kết quả | Đạt tiêu chí? |
|---|---|---|---|
| S1 aci (hiệu chỉnh quantile online) | fcast:tft_q | SARate +0,07 điểm, chi phí +1,1 % | Không (cần +1 điểm) |
| S3 b90 (hệ số đỉnh cao hơn) | p95 | SARate −0,2 điểm, rẻ hơn 2,9 % | Không (ngang việc nâng quantile) |
| S4 react (dự phòng phản ứng) | fcast:tft_q | SARate +0,24 điểm, N_osc tăng gấp đôi | Không |
| O1 (ổn định theo dự báo 1 giờ) | fcast:tft_q | N_osc −40 %, SARate +0,1 điểm, chi phí +1,0 % | **Đạt** |
| cd (cooldown) | fcast:tft_q | N_osc −28 % | Không (sát ngưỡng −30 %) |
| db (vùng chết) | fcast:tft_q:p95 (cùng SARate) | N_osc −87 %, chi phí +2,0 % | **Đạt** |
| sm (làm mượt scale-in) | fcast:tft_q | không đổi (hầu hết lần bớt chỉ bớt 1) | Không |
| PPO + lọc db | PPO@margin | SARate +0,4 điểm, N_osc −77 %, chi phí +9,4 % | Không (chi phí > +5 %) |
| PPO train lại có trí nhớ + o1 | PPO@margin | SARate +0,1 điểm, N_osc **+21 %** | Không |
| p99+b90 (mục tiêu 98 %) | PPO train lại | SARate +0,06 điểm, chi phí −2,0 % (p = 0,48), N_osc −33 % | Đạt mục tiêu 98 %, rẻ ngang PPO |

## 6. Vì sao vẫn vi phạm (chẩn đoán nguyên nhân)

V được tách thành 5 phần cộng lại đúng bằng V. Với `fcast:tft_q` (V = 3,61 %):

| Nguyên nhân | Phần của V | Nghĩa |
|---|---|---|
| Dự báo thấp hơn thực tế | 2,31 điểm (64 %) | tải trung bình của bước cao hơn mức dự báo đã dùng |
| Chạm trần c_max | 0,59 điểm (16 %) | đã chạy tối đa mà vẫn thiếu, không policy nào sửa được |
| Vừa bớt instance | 0,52 điểm (14 %) | thiếu ngay sau khi scale-in |
| Đỉnh 1-2 phút trong bước | 0,18 điểm (5 %) | tải trung bình vừa nhưng vọt lên vài phút |
| Instance mới chưa khởi động xong | 0,01 điểm | gần như không có (startup 30-60 s, bước 10 phút) |

Phần "chạm trần" 0,59 điểm có ở mọi policy, nên SARate tối đa là 99,4 %.

## 7. Câu hỏi cho Duong

c_max hiện bằng 1,5 × số instance cần cho tải P99 của tập train. Có nên nâng lên 2 × không? Khi đó trần SARate tăng
khỏi 99,4 % và mục tiêu 98 % dễ đạt hơn. Việc này đổi kết quả mọi TN nên chưa làm.

## 8. Chạy lại trên máy Duong

```
python -m pytest -q tests
python -m nfvscale run-exp tn7_stability --jobs 8
```

- Lệnh 1 chạy toàn bộ test (khoảng 1 phút), kể cả 5 test mới cho chỉ số dao động trong `tests/test_step2_improve.py`.
- Lệnh 2 train PPO có trí nhớ (5 seed, khoảng 40 phút) rồi đánh giá 21 policy trên test set (khoảng 1,5-2 giờ).
  Kết quả ghi vào `results/experiments/tn7_stability/` (bảng `summary`, file `episodes.csv` có các cột mới).
  Cần model của TN2 (`ppo:fcast:tft_q@margin`, `ppo_lag:fcast:tft_q@margin`) đã train sẵn.
