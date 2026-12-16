# Báo cáo bước 6 và 7 (07/11/2026)

## 1. Tóm tắt

- **Bước 6 (RL) xong và đạt** trên dữ liệu thật CESNET (tôi chạy trên máy 4 CPU):
  - `ppo:base`: 5/5 seed hội tụ.
  - `ppo:fcast:tft_q`: 4/5 seed hội tụ.
  - Reward trên val khoảng −85, tốt hơn threshold (−186) và hpa (−142).
- **Bước 7 xong phần code**:
  - Lệnh `run-exp` chạy các thí nghiệm TN1–TN6 theo file cấu hình.
  - Lệnh `report` ra bảng CSV, Markdown và hình PNG.
  - Tôi đã chạy thử trên dữ liệu thật với ít ngày, chạy được hết.
  - Bản đầy đủ của TN1–TN6 anh chạy trên máy anh (mục 6).
- **Một phát hiện cần anh quyết**: PPO học được cách vi phạm rất ít (khoảng 1,4 %), nhưng tốn hơn oracle khoảng 80 %. Nguyên nhân nằm ở cách reward tính chi phí (mục 5).
- **Code**: 83 test đều qua. Đã commit lên `dev` trên máy anh thành 4 commit (chưa push):

| commit | nội dung |
|---|---|
| `83333a5` | phần còn lại của bước 5: TimesFM, đổi thuật ngữ sang tiếng Anh, file ôn tập |
| `fbf3467` | bước 6: RL |
| `051c216` | bước 7: run-exp, report, ghi đè tham số |
| `4336882` | sửa nhỏ cho report, phát hiện khi chạy thử trên dữ liệu thật |

  Anh tự `git push` (máy ảo của tôi trên máy anh không có mạng).

## 2. Bước 6: thêm gì

### File mới

**`nfvscale/env/observation.py`**: quan sát và reward ở một chỗ. Môi trường Gym (lúc train) và policy RL (lúc evaluate) dùng chung, nên agent lúc đánh giá thấy đúng thứ nó thấy lúc train.

| hàm / lớp | làm gì |
|---|---|
| `ObsConfig(calendar, forecast, horizon)` | agent nhìn thấy gì; `.size` là độ dài vector quan sát |
| `RewardWeights(w_v, w_c, w_s)` | weight của reward, mặc định 10; 1; 0,05 |
| `observe(run, cfg, forecaster)` | dựng vector quan sát ở đầu bước (trước đây là `NFVScaleEnv._obs`) |
| `step_reward(r, prev_total, c_max, step_s, w)` | reward một bước (CT13) |
| `episode_reward(run, w)` | tổng reward một ngày đã chạy, dùng để chấm checkpoint trên val |

**`nfvscale/rl/spec.py`**: tên cấu hình RL.

| hàm / lớp | làm gì |
|---|---|
| `RLSpec.parse("ppo:fcast:tft_q@wv20")` | tách thành thuật toán, quan sát, nhãn |
| `.forecast`, `.lagrangian`, `.sb3_algo` | tên forecaster; có phải ppo_lag không; lớp nào của Stable-Baselines3 |
| `.run_dir(scn)`, `.seed_dir(scn, k)`, `.trained_seeds(scn)` | thư mục model, các seed đã train xong |
| `is_rl(spec)` | tên này có phải policy RL không (dùng trong `make_policy`) |

**`nfvscale/rl/`**: lệnh `train`. `HYPER`, `TrainConfig`, `algo_class` ở `config.py`; phần chấm val và hội tụ ở `validation.py`; hai callback ở `callbacks.py`; phần còn lại ở `train.py`.

| hàm / lớp | làm gì |
|---|---|
| `HYPER` | tham số của PPO, A2C, DQN |
| `algo_class(name)` | lớp PPO, DQN hay A2C của Stable-Baselines3 |
| `TrainConfig` và `TrainConfig.make(quick, ...)` | số bước, số môi trường, chấm val mỗi bao nhiêu bước, weight của reward, V_max và η của ppo_lag |
| `val_days(data, per_series)` | chọn cố định 3 ngày val cho mỗi institution (63 ngày) để chấm checkpoint |
| `score_policy(...)` → `ValResult` | chạy một policy trên các ngày đó, ra V̄, instance-hours, reward |
| `ValResult.score(lagrangian, v_max)` | điểm để chọn checkpoint. Thường là reward. ppo_lag: checkpoint rẻ nhất trong các checkpoint có V̄ ≤ 1 % |
| `converged(rewards)` | kiểm tra hội tụ: reward tăng rồi đi ngang |
| `ValCallback` | chấm val định kỳ, ghi TensorBoard và `val_curve.csv`, lưu `model_best.zip` |
| `LagrangeCallback` | ppo_lag: β ← max(0, β + η(V̄ − V_max)) sau mỗi rollout |
| `train_one(scn, spec, seed, cfg)` | train một seed |
| `train(scn, spec, seeds, cfg, jobs)` | train nhiều seed, song song `jobs` tiến trình |
| `write_reference(...)` | điểm của threshold và hpa trên cùng 63 ngày val, để so |
| `summarize(scn, spec)` | bảng các seed và điều kiện đạt (≥ 80 % seed hội tụ, reward không kém threshold) |

**`nfvscale/policies/rl.py`**

| hàm / lớp | làm gì |
|---|---|
| `ModelPolicy` | bọc một model Stable-Baselines3 đang có trong bộ nhớ thành policy |
| `RLPolicy(spec)` | nạp `model_best.zip` theo seed: evaluate seed k dùng model train seed k |

**`nfvscale/stamp.py`**: `git_info()`, `versions()`, `stamp()`. Ghi commit git, phiên bản thư viện và thời điểm vào mọi kết quả.

**`tests/test_phase6_rl.py`**: 6 test.

### File sửa

| file | sửa gì |
|---|---|
| `env/gym_env.py` | dùng `observe` và `step_reward`; thêm `set_violation_weight` cho ppo_lag |
| `env/episode.py` | ghi `c_initial` (số instance lúc đầu ngày, để tính reward) |
| `env/__init__.py` | xuất `ObsConfig`, `RewardWeights`, `observe` |
| `policies/__init__.py` | `make_policy` nhận thêm `ppo:...`, `dqn`, `a2c`, `ppo_lag` |
| `paths.py` | thêm `runs_root()` và `rl_root()` |
| `forecast/neural_common.py` | dùng `runs_root()` |
| `cli/rl.py` | lệnh `train` và hàm `print_train_summary` |
| `pyproject.toml` | extra `rl` (stable-baselines3, tensorboard) |
| `tests/test_phase4_env.py` | test cũ coi `ppo` là tên sai; giờ `ppo` là policy hợp lệ nên đổi sang `khong_co` |

## 3. Bước 7: thêm gì

### File mới

**`nfvscale/exp/runner.py`**: lệnh `run-exp`.

| hàm | làm gì |
|---|---|
| `load_experiment(tên)`, `experiment_names()` | đọc và kiểm tra file `configs/experiments/*.yaml` |
| `step_forecast_train` | bước train forecaster |
| `step_forecast_bench` | bước forecast-bench |
| `step_forecast_explain` | bước forecast-explain |
| `step_train` | bước train RL |
| `step_evaluate` | bước evaluate |
| `variants_of(step)` | biến `sweep` / `variants` thành danh sách các lần ghi đè tham số |
| `run_experiment(...)` | chạy cả thí nghiệm |

  - Bước nào đã xong thì bỏ qua (chạy lại sau khi bị ngắt là chạy tiếp).
  - `--quick` ghi kết quả ra chỗ riêng.
  - `manifest.json` ghi commit git, cấu hình và thời gian từng bước.

**`nfvscale/exp/reports/`**: lệnh `report`. Mỗi kiểu báo cáo một file, đều có hàm `report(exp_dir, out, name)`; hàm phụ dùng chung ở `common.py`.

| file / hàm | làm gì |
|---|---|
| `forecast.py` | báo cáo TN1 |
| `main.py` | báo cáo TN2 |
| `sweep.py` | báo cáo TN3 |
| `pareto.py` | báo cáo TN4 |
| `generalization.py` | báo cáo TN5 |
| `sensitivity.py` | báo cáo TN6 |
| `report(...)` trong `__init__.py` | ghi `reports/thesis/<tên>.md, .csv, .png` và mục lục `README.md` kèm commit |
| `step_record`, `step_dir`, `variant_runs`, `load_summary`, `policy_table`, `family`, `md_table` | hàm phụ dùng chung |

**`configs/experiments/`**: 6 file, từ `tn1_forecast.yaml` đến `tn6_sensitivity.yaml`.

**`tests/test_phase7_exp.py`**: 4 test, chạy mọi loại bước và mọi kiểu báo cáo trên dữ liệu giả.

### File sửa

**`scenario.py`**: thêm `with_overrides(scn, startup_s=, sla_ms=, amplify=, mu_scale=)` và bảng `OVERRIDES`. Thêm hai trường cho `Scenario`:
  - `mu_scale`: năng lực thật của instance khác profile, policy không biết.
  - `overrides`: các tham số đã ghi đè.

**`cli/`**:
  - `evaluate --set tên=giá_trị`, cùng hàm `parse_overrides`.
  - Lệnh `run-exp` và `report`.
  - `forecast-train` nhận `tft_q_nocal`.

**`policies/forecast.py`**: `fcast:<model>:pXX` nhận mọi mức từ p50 đến p99, qua hàm `quantile_weight`. Mức khác P50, P90 được suy ra, coi sai số dự báo phân phối chuẩn:
  - Công thức: P_q = P50 + z_q ÷ z_0,9 × (P90 − P50).
  - z_q là quantile của phân phối chuẩn chuẩn tắc: z_0,7 = 0,524, z_0,9 = 1,282, z_0,95 = 1,645.
  - Ví dụ P50 = 100, P90 = 130:
    - P70 = 100 + 0,409 × 30 = 112.
    - P95 = 100 + 1,283 × 30 = 138.

**`forecast/neural_common.py`, `registry.py`**:
  - Thêm model `tft_q_nocal`: TFT không có calendar feature, cho TN1.
  - Thêm hàm `is_tft` và `known_reals`.
  - Dự báo in tiến độ mỗi 10 %.

**`forecast/bench.py`, `explain.py`**: hỗ trợ `tft_q_nocal`, thêm dòng "calendar feature giúp TFT bao nhiêu".

**`env/episode.py`**: dùng `scn.mu_scale`.

**`eval/run.py`**: `meta.json` ghi thêm các tham số đã ghi đè và commit git.

**File YAML trong `configs/scenarios` và `profiles`**: đổi "cơ quan", "kịch bản", "hồ sơ" sang institution, scenario, VNF profile.

## 4. Kết quả trên dữ liệu thật

### Train (val set, 63 ngày cố định)

| cấu hình | seed hội tụ | V̄ của checkpoint tốt nhất | instance-hours/ngày | reward |
|---|---|---|---|---|
| ppo:base | 5/5 | 1,10–1,48 % | 127–138 | −84,7 đến −87,2 |
| ppo:fcast:tft_q | 4/5 | 1,26–1,68 % | 120–138 | −83,7 đến −86,1 |
| threshold (mốc) | | 10,15 % | 75,7 | −186,4 |
| hpa (mốc) | | 6,34 % | 86,2 | −142,4 |

- Thời gian:
  - 500.000 bước mất khoảng 7 phút mỗi seed.
  - 5 seed chạy 2–3 seed song song mất khoảng 20 phút.
- Lỗi đã sửa: để torch tự dùng nhiều luồng thì chỉ được 90 bước/giây, đặt 1 luồng thì được 1.900 bước/giây. Code đã tự đặt 1 luồng.

### Evaluate trên val (588 ngày × 5 seed)

| policy | V̄ | instance-hours/ngày | đắt hơn oracle |
|---|---|---|---|
| threshold | 10,23 % | 74,7 | +1 % |
| hpa | 6,66 % | 85,0 | +15 % |
| fcast:tft_q | 4,43 % | 86,9 | +17 % |
| ppo:base | 1,42 ± 0,14 % | 133,2 ± 5,0 | +80 % |
| oracle | 0,34 % | 74,1 | 0 |

### Chạy thử bước 7 trên test set

Mỗi institution 2 ngày, 1–2 seed: chỉ để kiểm code, chưa phải số cho luận văn.

- **Startup time** (bản thử của TN3): khi startup tăng từ 0 lên 10 phút, hpa vi phạm tăng từ 6,9 % lên 8,7 %, còn fcast:tft_q gần như giữ nguyên (5,6–5,9 %). Lợi ích của dự báo so với hpa tăng từ 1,3 lên 2,8 điểm %. Đúng hướng giả thuyết.
- **Năng lực thật thấp hơn profile 20 %** (bản thử của TN6):
  - oracle vi phạm 30 %, vì nó tin vào μ của profile.
  - fcast:tft_q vi phạm 13,7 %.
  - hpa chỉ 9,2 %, vì nó đo utilization thật.
  - PPO 3,5 %.
- **5 institution unseen** (bản thử của TN5): không policy nào kém đi. PPO vi phạm 0,8 % ở nhóm unseen, so với 2,3 % ở nhóm train.

## 5. Phát hiện: PPO "an toàn nhưng đắt"

Reward (CT13) tính chi phí là số instance chia c_max của **chính institution đó**. Hệ quả ở institution lớn:

- Lấy c_max = 40. Thêm 1 instance trong một bước chỉ làm reward giảm 1 ÷ 40 = 0,025.
- Một phút vi phạm trong bước (V = 0,1) làm reward giảm 10 × 0,1 = 1.
- Vậy với agent, 1 phút vi phạm "đắt" bằng 40 instance thừa trong 10 phút.
- Agent chọn cấp thừa. Bảng instance-hours lại cộng tuyệt đối nên institution lớn chiếm phần lớn, vì vậy PPO trông đắt.

Ở institution nhỏ (c_max = 5), 1 instance thừa tốn 0,2, nên PPO tiết kiệm hơn ở đó.

Đây không phải lỗi code mà là lựa chọn trong reward. TN4 sẽ cho thấy toàn bộ đường đánh đổi: nó train PPO với w_v = 2, 5, 20, 50, so với hpa và fcast ở nhiều mức. Nếu anh muốn PPO cạnh tranh về chi phí, có hai cách:

1. Dùng w_v nhỏ hơn (TN4 sẽ chỉ ra mức nào nằm trên đường Pareto).
2. Đổi phần chi phí thành c ÷ c_ref chung cho mọi institution.

Cách 2 đổi CT13 nên tôi chưa làm; anh quyết.

## 6. Anh chạy gì tiếp (máy anh)

Chi tiết từng lệnh và output nằm trong README, mục "Bước 6" và "Bước 7".

```powershell
pip install -e ".[dev,forecast,rl]"
pytest -q
# cache dự báo cho train và test set (train mất khoảng 1-1,5 giờ trên máy anh)
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q lstm_q --split train
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q lstm_q --split test
# bước 6
python -m nfvscale train --scenario A_fw_cesnet --algo ppo --obs base --seeds 0 1 2 3 4 --jobs 2
python -m nfvscale train --scenario A_fw_cesnet --algo ppo --obs fcast:tft_q --seeds 0 1 2 3 4 --jobs 2
# bước 7, theo thứ tự: TN2 train các model RL mà TN3-TN6 dùng lại
python -m nfvscale run-exp tn1_forecast
python -m nfvscale run-exp tn2_main --jobs 2
python -m nfvscale run-exp tn3_startup tn4_pareto tn5_generalize tn6_sensitivity --jobs 2
python -m nfvscale report
```

- Nên `git push` trước khi chạy để commit trong `manifest.json` khớp với GitHub.
- TN2 train 7 cấu hình × 5 seed. Ước tính khoảng 2 giờ trên máy tôi với `--jobs 2` (chưa chạy trọn); máy anh có thể gấp 2–3 lần.

## 7. Chưa làm được

- Scenario B (UPF trên Vigo KPI) và C (AGG23, bước 1 phút): chưa có dữ liệu và cấu hình, nên không có trong TN1–TN6.
- Telecom Italia và CESNET-TS26: không tải được.
- Phần "reward weights" của TN6 được TN4 (quét w_v) bao. Chưa quét w_c.
- `amplify` (TN6) chỉ có tác dụng khi đã `prepare cesnet_agg23`. Máy tôi không có AGG23 nên chưa thử được với dao động thật.
