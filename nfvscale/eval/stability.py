"""Chỉ số độ ổn định và chẩn đoán vi phạm (giai đoạn A của kế hoạch cải thiện bước 2).

Mọi chỉ số tính trên một ngày (một episode). Ký hiệu:
  prov[t]   số instance đã lệnh ở bước t (đang chạy + đang khởi động), c0 là số instance trước bước 0
  need[t]   số instance thật sự cần (c_star của oracle, CT15), cắt về [c_min, c_max]

Dao động (oscillation), theo định nghĩa của Qu, Calheiros, Buyya (ACM Computing Surveys 2018): auto-scaler
"thường xuyên làm hai hành động ngược chiều trong thời gian ngắn".
  n_osc     số cặp lần scale LIÊN TIẾP ngược chiều (một lần thêm, một lần bớt) cách nhau ≤ K bước.
            Ví dụ K = 3: 4 -> 6 -> 6 -> 4 có +2 ở bước 1 và -2 ở bước 3, cách 2 bước, nên n_osc = 1.
  jitter    (số bước prov đổi) - (số bước need đổi), mỗi ngày (SPEC Research Group, Herbst và cs. 2016).
            Dương: đổi nhiều hơn nhu cầu (dao động). Âm: đổi ít hơn nhu cầu (chậm chạp). 0 là lý tưởng.
  tau_under % số bước đang cấp thiếu (prov < need), tau_over % số bước đang cấp thừa (prov > need)
            (timeshare của SPEC, Bauer và cs. ICDCS 2019).

Nguyên nhân vi phạm: tách V (tỉ lệ phút vi phạm) thành 5 phần cộng lại bằng V:
  v_forecast  cấp thiếu so với tải trung bình của bước, không phải do vừa scale-in hay chạm trần
              (với policy dùng dự báo: dự báo thấp hơn thực tế)
  v_burst     tải trung bình vừa, nhưng 1-2 phút trong bước vọt lên
  v_startup   instance mới lệnh ở bước này hoặc bước trước chưa khởi động xong
  v_scalein   cấp thiếu ngay sau khi vừa bớt instance (bước này hoặc bước trước có scale-in)
  v_cap       đã cấp tối đa c_max mà vẫn thiếu (giới hạn của thiết kế, không sửa được bằng policy)
"""
from __future__ import annotations

import numpy as np

OSC_WINDOW = 3   # K: hai lần scale ngược chiều cách nhau ≤ 3 bước (30 phút) thì tính là một lần dao động


def changes(prov: np.ndarray, c0: int) -> np.ndarray:
    """Thay đổi số instance ở mỗi bước: prov[t] - prov[t-1] (prov[-1] = c0)."""
    prov = np.asarray(prov, dtype=int)
    return np.diff(np.concatenate([[int(c0)], prov]))


def n_osc(prov: np.ndarray, c0: int, K: int = OSC_WINDOW) -> int:
    d = changes(prov, c0)
    idx = np.flatnonzero(d)
    if len(idx) < 2:
        return 0
    sign = np.sign(d[idx])
    return int(np.sum((sign[1:] != sign[:-1]) & (np.diff(idx) <= K)))


def jitter(prov: np.ndarray, need: np.ndarray, c0: int) -> int:
    """Số lần đổi của prov trừ số lần đổi của need trong ngày (need[-1] coi như need[0], không tính bước 0)."""
    n_prov = int(np.count_nonzero(changes(prov, c0)))
    need = np.asarray(need, dtype=int)
    n_need = int(np.count_nonzero(np.diff(need)))
    return n_prov - n_need


def timeshare(prov: np.ndarray, need: np.ndarray) -> tuple[float, float]:
    prov, need = np.asarray(prov), np.asarray(need)
    return float(np.mean(prov < need)), float(np.mean(prov > need))


def causes(results, c0: int, c_max: int) -> dict:
    """Tách V của cả ngày theo nguyên nhân (trung bình trên các bước, cùng đơn vị với violation_rate)."""
    prov = np.array([r.target for r in results], dtype=int)
    d = changes(prov, c0)
    scaled_in = d < 0
    recent_in = scaled_in | np.concatenate([[False], scaled_in[:-1]])
    at_cap = prov >= c_max
    under = np.array([r.vm_under for r in results])
    burst = np.array([r.vm_burst for r in results])
    start = np.array([r.vm_startup for r in results])
    cap = np.where(at_cap, under + burst, 0.0)
    v_scalein = np.where(~at_cap & recent_in, under, 0.0)
    v_forecast = np.where(~at_cap & ~recent_in, under, 0.0)
    v_burst = np.where(at_cap, 0.0, burst)
    return {"v_forecast": float(v_forecast.mean()), "v_burst": float(v_burst.mean()),
            "v_startup": float(start.mean()), "v_scalein": float(v_scalein.mean()), "v_cap": float(cap.mean())}


def episode_stability(run) -> dict:
    res = run.results
    prov = np.array([r.target for r in res], dtype=int)
    s = run.data.series
    need = np.clip(run.c_star(), s.c_min, s.c_max)
    tu, to = timeshare(prov, need)
    return {"sarate": 1.0 - float(np.mean([r.V for r in res])),
            "n_osc": n_osc(prov, run.c_initial), "jitter": jitter(prov, need, run.c_initial),
            "tau_under": tu, "tau_over": to, **causes(res, run.c_initial, s.c_max)}
