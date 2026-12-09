# Báo cáo phần train TFT (dàn ý để làm slide)

Ngày 14/11/2026. Mọi số và hình dưới đây lấy từ **model TFT anh đã train trên máy anh ngày 03/11** (`runs\forecast\A_fw_cesnet\tft_q`), chấm trên **val set** (22/04 đến 20/05/2024, 26 institution). Riêng mục 10 và 11 lấy từ báo cáo chạy kế hoạch 08/11 (model train trên máy ảo của tôi), có ghi rõ ở đó.

Hình nằm trong `docs\img\bao-cao-tft\` của repo (và trong `results\forecast\A_fw_cesnet\report_tft\`). Mỗi mục dưới đây là một slide: **trình bày gì**, **số liệu**, **kết luận rút ra**.

---

## Slide 1. TFT dùng để làm gì trong đề tài

**Trình bày**: một câu bài toán và một sơ đồ nhỏ.

- Firewall CNF cần thời gian khởi động (khoảng 30–60 giây, có khi vài phút). Nếu chỉ phản ứng khi tải đã tăng (như HPA của Kubernetes) thì sẽ thiếu instance trong lúc chờ.
- TFT (Temporal Fusion Transformer) **đoán tải của 6 bước tới** (mỗi bước 10 phút, tức 10 đến 60 phút tới), cho mỗi institution của mạng CESNET.
- Nó không đoán một con số mà đoán **ba con số**: P10, P50, P90.
  - P50 là "mức giữa": tải thật có khoảng 50 % khả năng thấp hơn.
  - P90 là "mức cao hợp lý": tải thật chỉ vượt nó khoảng 10 % số lần.
  - Ví dụ: TFT nói 10 phút tới P10 = 2,1 / P50 = 3,0 / P90 = 4,2 instance. Luật co giãn cấp theo P90, tức bật 5 instance (làm tròn lên) cho chắc.
- Sơ đồ: `tải quá khứ 24 giờ + lịch (giờ, thứ, ngày lễ) → TFT → P10/P50/P90 của 60 phút tới → luật co giãn hoặc agent PPO`.

**Kết luận**: forecaster là đầu vào của bộ co giãn. Thứ quan trọng nhất cho co giãn là **P90 có đáng tin không**, không chỉ P50 đúng hay sai.

---

## Slide 2. Dữ liệu và cách chia

**Trình bày**: bảng nhỏ.

| mục | giá trị |
|---|---|
| Dữ liệu | CESNET-TS24: lưu lượng thật của mạng nghiên cứu Séc, mỗi bước 10 phút |
| Tải | số gói mỗi giây (pps) của từng institution |
| Train TFT | 219 institution (224 chuỗi đủ dữ liệu, thiếu ≤ 5 %, trừ 5 chuỗi giữ lại làm unseen) |
| Train / val / test | 09/10/2023–22/04/2024 (28 tuần) / 22/04–20/05/2024 (4 tuần) / 20/05–15/07/2024 (8 tuần) |
| Chấm điểm | 26 institution của scenario A: 21 đã thấy khi train + 5 **unseen** (TFT chưa từng thấy) |

**Đầu vào của TFT** (mỗi lần đoán, gọi là một *window*):
- **Nhìn lại 144 bước** (24 giờ): tải đã chuẩn hóa `ly` và số flow `flows`.
- **Biết trước cho 6 bước tới**: giờ trong ngày, thứ trong tuần (dạng sin/cos), ngày lễ Séc, kỳ nghỉ học.
- **Thông tin cố định**: mã institution (`series_id`) và cỡ institution (`size_class`: nhỏ, vừa, lớn).

**Chuẩn hóa tải**: `ly = log(1 + tải / trung vị tải của institution đó trên train)`.
- `tải`: số gói/giây ở bước đó; `trung vị`: mức tải "thường ngày" của institution; `log(1 + ...)`: nén các đỉnh lớn lại.
- Ví dụ: institution có trung vị 1.000 pps. Lúc tải 1.000 pps thì ly = log(2) = 0,69; lúc đỉnh 9.000 pps thì ly = log(10) = 2,30. Đỉnh gấp 9 lần nhưng ly chỉ gấp 3,3 lần.
- Lý do: các institution chênh nhau hàng nghìn lần (có chuỗi trung vị 4 pps, đỉnh 17.000 pps). Không chuẩn hóa thì model chỉ học institution lớn.

**Kết luận**: một model chung cho mọi institution; tách riêng 5 institution unseen để kiểm tra model có tổng quát hóa không.

---

## Slide 3. Cấu hình train và loss function

**Trình bày**: bảng siêu tham số + công thức pinball loss có ví dụ.

| siêu tham số | giá trị | ý nghĩa |
|---|---|---|
| hidden size | 32 | độ "rộng" của mạng; nhỏ để train được trên CPU |
| attention heads | 2 | số "góc nhìn" khi TFT chọn bước quá khứ nào để nhìn |
| dropout | 0,1 | lúc train tắt ngẫu nhiên 10 % nơ-ron, chống học thuộc |
| learning rate | 0,003, giảm khi val không tốt lên 3 epoch | bước cập nhật trọng số |
| batch | 128 window; 300 batch mỗi epoch | mỗi epoch xem 38.400 window lấy ngẫu nhiên |
| early stopping | dừng nếu val loss không giảm 4 epoch; giữ model có val loss thấp nhất | chống overfitting |
| gradient clipping | 0,1 | chặn bước cập nhật quá lớn |
| máy | CPU máy anh, 51 phút | |

**Loss function: pinball loss (quantile loss)**. Với một quantile q (0,1; 0,5; 0,9):

```
nếu tải thật y lớn hơn dự báo ŷ:   loss = q × (y − ŷ)
nếu tải thật y nhỏ hơn dự báo ŷ:   loss = (1 − q) × (ŷ − y)
```

- `y`: tải thật; `ŷ`: số model đoán; `q`: quantile đang đoán.
- Ví dụ với P90 (q = 0,9), tải thật y = 5:
  - đoán ŷ = 4 (thấp hơn 1): loss = 0,9 × 1 = **0,9**;
  - đoán ŷ = 6 (cao hơn 1): loss = 0,1 × 1 = **0,1**.
  - Đoán thấp bị phạt nặng gấp 9 lần đoán cao, nên model tự đẩy P90 lên cao tới mức chỉ khoảng 10 % số lần bị vượt.
- Loss cuối cùng là trung bình của ba quantile, trên mọi bước và mọi window.

**Kết luận**: model được dạy trực tiếp để cho ra khoảng dự báo (P10–P90), không cần giả định nhiễu có dạng chuẩn.

---

## Slide 4. Quá trình train: loss theo epoch

![loss curve](img/bao-cao-tft/fig1_loss_curve.png)

**Số liệu**: 24 epoch; val loss từ 0,269 (epoch 1) xuống **0,2216 ở epoch 20** (tốt nhất); 4 epoch sau không tốt hơn nên dừng. Train loss lúc đó 0,2136.

**Kết luận**:
- **Model hội tụ**: phần lớn cải thiện nằm ở 6 epoch đầu, sau đó loss gần như phẳng.
- **Không overfitting rõ**: val loss chỉ cao hơn train loss khoảng 4 % và không đi lên khi train loss tiếp tục giảm. Early stopping dừng đúng lúc.
- Val loss dao động nhẹ (± 0,002) giữa các epoch vì mỗi epoch lấy ngẫu nhiên 300 batch.
- Lưu ý khi trình bày: loss tính trên thang `ly` (log), không đọc trực tiếp ra số gói/giây. Phần đánh giá dưới đây dùng đơn vị dễ hiểu hơn.

---

## Slide 5. Cách đo độ chính xác

**Trình bày**: bốn chỉ số, mỗi cái một dòng và một ví dụ.

Mọi sai số được quy ra **số instance**: chia cho năng lực dùng được của một instance, μ × ρ_SLA = 3.250 × 0,845 ≈ **2.746 gói/giây**.
- μ = 3.250 pps: một instance firewall xử lý tối đa bao nhiêu gói/giây; ρ_SLA = 0,845: chỉ nên chạy tới 84,5 % công suất để giữ độ trễ dưới 6 ms.
- Ví dụ: đoán lệch 1.373 pps = lệch **0,5 instance**. Đơn vị này cho biết ngay sai số có làm thiếu máy hay không, và không bị một institution lớn chi phối.

| chỉ số | định nghĩa | tốt khi |
|---|---|---|
| **MAE** | trung bình \|P50 − tải thật\| (instance) | càng nhỏ càng tốt |
| **pinball90** | pinball loss của P90 (slide 3), đơn vị instance | càng nhỏ càng tốt |
| **cov90** | tỉ lệ số lần tải thật ≤ P90 | gần 90 % (chấp nhận 85–95 %) |
| **width** | trung bình P90 − P10 (instance) | hẹp, nhưng cov90 vẫn đạt |

Ví dụ cov90: 100 lần đoán, tải thật vượt P90 ở 13 lần → cov90 = 87 %. Nếu chỉ vượt 1 lần thì cov90 = 99 %: an toàn nhưng P90 đang quá cao, tốn máy.

---

## Slide 6. So sánh TFT với các model khác

![so sánh model](img/bao-cao-tft/fig2_models.png)

| model | MAE | pinball90 | cov90 | width |
|---|---|---|---|---|
| season_week (lặp lại tuần trước) | 0,974 | 0,311 | 90,6 % | 2,93 |
| season_day (lặp lại hôm qua) | 0,998 | 0,317 | 90,1 % | 2,83 |
| naive (lặp lại bước vừa rồi) | 0,783 | 0,237 | 89,7 % | 2,09 |
| Holt-Winters | 0,709 | 0,225 | 90,2 % | 2,10 |
| LSTM quantile (cùng đầu vào, cùng loss) | **0,616** | 0,247 | 92,7 % | 2,53 |
| **TFT** | 0,620 | **0,214** | 87,1 % | **1,62** |

**Kết luận**:
- Hai model học sâu tốt hơn rõ các cách đơn giản: MAE thấp hơn naive 21 %, thấp hơn Holt-Winters 13 %.
- **Về P50, TFT và LSTM ngang nhau** (0,620 so với 0,616). Nên nói thẳng điều này với thầy.
- **Về P90, TFT tốt hơn**: pinball90 thấp hơn LSTM 13 %, khoảng P10–P90 hẹp hơn 36 % (1,62 so với 2,53 instance). Vì luật co giãn cấp theo P90, đây là chỗ quyết định: khoảng hẹp hơn nghĩa là ít instance dư hơn.
- season_day và season_week thua cả naive: tải CESNET ít lặp lại y hệt theo ngày hay tuần.

---

## Slide 7. Sai số theo khoảng đoán trước

![theo horizon](img/bao-cao-tft/fig3_horizon.png)

| đoán trước | 10 phút | 30 phút | 60 phút |
|---|---|---|---|
| MAE TFT | 0,590 | 0,615 | 0,651 |
| MAE LSTM | 0,583 | 0,615 | 0,649 |
| MAE naive | 0,711 | 0,778 | 0,837 |
| cov90 TFT | 87,1 % | 87,2 % | 86,8 % |

**Kết luận**:
- Sai số của TFT tăng chậm khi đoán xa hơn (+10 % từ 10 lên 60 phút), naive tăng +18 %. Đoán càng xa thì model càng có lợi so với cách đơn giản. Đây đúng là vùng cần cho co giãn, vì instance mới cần vài phút để sẵn sàng.
- cov90 của TFT ổn định ở mọi khoảng đoán trước, tức P90 không "kém tin" hơn khi đoán xa.

---

## Slide 8. Dự báo so với tải thật (hình minh họa)

![dự báo so với thật](img/bao-cao-tft/fig4_forecast_vs_actual.png)

Đường đen là tải thật, đường xanh là P50, vùng xanh nhạt là P10–P90, chấm đỏ là lúc tải thật vượt P90. Dự báo ở đây là **đoán trước 60 phút**. Trên: institution lớn nhất có trong train (inst_0061). Dưới: institution unseen lớn nhất (inst_0001).

**Kết luận**:
- TFT bắt đúng chu kỳ ngày đêm, mức tải ban ngày, và cả ngày cuối tuần thấp hơn.
- Vùng P10–P90 tự rộng ra ban ngày (tải dao động mạnh) và hẹp lại ban đêm. Model "biết lúc nào mình không chắc".
- Phần lớn chấm đỏ là **đỉnh ngắn đột ngột** (một hai bước 10 phút). Những đỉnh này không có dấu hiệu báo trước trong dữ liệu 10 phút, nên không model nào đoán được trước 60 phút. Đây là giới hạn của dự báo, và là lý do vẫn cần một lớp phản ứng (luật co giãn theo tải đo được, hoặc agent RL).

---

## Slide 9. P90 có đúng 90 % ở từng institution không

![cov90 theo institution](img/bao-cao-tft/fig5_cov90_per_institution.png)

**Số liệu**: 22/26 institution có cov90 trong khoảng 85–95 %. Tổng chung 87,1 %. Thấp nhất: inst_0052 (79 %) và inst_0023 (80 %).

**Kết luận**:
- P90 của TFT **hơi lạc quan**: tải thật vượt P90 khoảng 13 % số lần thay vì 10 %, và lệch theo cùng một hướng ở hầu hết institution.
- Chưa sai đến mức hỏng (vẫn trong 85–95 %), nhưng cho thấy luật co giãn **nên cộng thêm một biên an toàn** trên P90. Đề tài đã làm việc này ở bước sau (action "hệ số an toàn" của agent, `ppo:fcast:tft_q@margin`). Một cách khác chưa làm: hiệu chỉnh P90 online bằng conformal prediction (dùng sai số gần đây của chính institution đó để nới P90).

---

## Slide 10. Institution chưa thấy (unseen)

**Trình bày**: bảng tách hai nhóm (từ `bench_val.csv`).

| model | MAE đã thấy | MAE unseen | cov90 unseen | width unseen |
|---|---|---|---|---|
| LSTM | 0,614 | 0,627 | 98,9 % | **5,10** |
| **TFT** | 0,631 | **0,575** | 88,6 % | **1,86** |

**Kết luận**:
- TFT **không kém đi** trên 5 institution chưa từng thấy (MAE còn thấp hơn), và khoảng P10–P90 vẫn hợp lý.
- LSTM thì "bỏ cuộc": khoảng P10–P90 rộng gấp 2,7 lần TFT để chắc chắn phủ (cov90 99 %). Nguyên nhân khả dĩ (chưa kiểm chứng riêng): với institution lạ, vector đặc trưng (embedding) của mã institution chưa được học. LSTM của mình dựa vào vector này nhiều, còn TFT có lớp chọn biến nên có thể dựa vào `size_class` (cỡ institution, slide 11: chiếm 35 % phần thông tin cố định) và tải quá khứ nhiều hơn.
- Đây là lý do chính chọn TFT làm forecaster chính, dù P50 ngang LSTM.
- Hạn chế nên nói trước: chỉ có 5 institution unseen, và 5 cái này có vẻ "dễ" hơn nhóm train.

---

## Slide 11. TFT dựa vào thông tin gì (khả năng giải thích)

![explain](img/bao-cao-tft/fig6_explain_tft.png)

(Ở hình cuối, trục ngang ghi "Latency" là nhãn sai, đúng ra là **lag**: số bước 10 phút tính ngược từ thời điểm dự báo.)

**Số liệu** (trung bình trên 4.000 window của val):
- Phần nhìn lại 24 giờ: tải quá khứ `ly` 51 %, số flow 22 %, các biến lịch cộng lại **27 %**.
- Phần 6 bước tới: chỉ có biến lịch; thứ trong tuần và giờ trong ngày nặng nhất, rồi đến kỳ nghỉ học (18 %) và ngày lễ (14 %).
- Attention cao nhất ở **lag 139 bước ≈ 23 giờ 10 phút**, tức TFT nhìn "khoảng cùng giờ hôm qua".

**Giải thích các khái niệm**:
- *Weight chọn biến (variable selection)*: TFT có một lớp nhỏ tự cho điểm mỗi biến đầu vào, tổng bằng 100 %. Điểm cao là biến được dùng nhiều.
- *Attention*: khi đoán, TFT chia "sự chú ý" cho 144 bước quá khứ, tổng bằng 1. Đỉnh ở lag 139 nghĩa là bước cách đây khoảng 23 giờ được nhìn nhiều nhất.

**Kết luận**:
- Model học được một điều hợp lý về mặt vật lý: lưu lượng mạng đi theo chu kỳ ngày, nên "cùng giờ hôm qua" có ích. Nó học được điều này từ dữ liệu, không ai bảo nó.
- Thêm từ thí nghiệm TN1 (báo cáo 08/11, test set, model train trên máy ảo của tôi): bỏ hết biến lịch thì MAE tăng 6 % (0,394 lên 0,418) nhưng **pinball90 gần như không đổi** (0,144 so với 0,143). Tức lịch giúp đoán mức thường ngày, không giúp đoán đỉnh. Ý đáng nói: weight cao trong phần giải thích không có nghĩa là có ích cho quyết định cuối cùng.

---

## Slide 12 (dự phòng, nếu thầy hỏi "dự báo giúp gì cho co giãn")

Từ báo cáo chạy kế hoạch 08/11 (val set; model TFT train trên máy ảo của tôi, cùng code và dữ liệu):

| policy | tỉ lệ vi phạm SLA | instance-hours/ngày | lần scale/ngày |
|---|---|---|---|
| hpa (kiểu Kubernetes, phản ứng theo tải đo được) | 6,77 % | 85,0 | 47,0 |
| **fcast:tft_q** (cấp theo P90 của TFT) | **3,85 %** | 90,5 | **17,7** |
| oracle (biết trước tải thật, mốc lý tưởng) | 0,33 % | 78,2 | 33,5 |

**Kết luận**: chỉ cần thay "phản ứng" bằng "cấp theo P90 dự báo" là vi phạm giảm 43 %, chi phí tăng 6,5 %, số lần scale giảm gần 3 lần. Khoảng cách còn lại tới oracle là chỗ dành cho agent RL.

---

## Slide 13. Hạn chế và việc tiếp theo

| hạn chế | cách xử lý |
|---|---|
| P90 hơi thấp (cov90 87 %) | biên an toàn (đã làm ở bước RL), hoặc conformal prediction |
| Chỉ một lần train, một seed | đã có lần train thứ hai trên máy ảo (MAE 0,604, cov90 89,7 %): kết luận như nhau, sai khác giữa hai lần khoảng 3 % MAE |
| Số test set trên máy anh chưa có | chạy lệnh B dưới đây |
| Chưa so với foundation model (TimesFM) | chạy lệnh C dưới đây |
| Không đoán được đỉnh ngắn đột ngột | ngoài khả năng dữ liệu 10 phút; để lớp phản ứng hoặc RL xử lý |
| P10 hơi thấp (tải < P10 ở 8,6 % số lần, lý tưởng 10 %) | không ảnh hưởng co giãn (chỉ dùng P50, P90); ghi lại là đủ |

---

## Phụ lục: lệnh chạy trên máy anh

Mọi lệnh chạy trong PowerShell, ở thư mục `D:\Git_repo\NFVScaleGym`, sau khi bật môi trường Python như mọi lần (`.\.venv\Scripts\Activate.ps1`).

### A. Vẽ lại các hình trên (khoảng 1 phút, không train gì)

```
python scripts\tft_report_figs.py
```

- **Làm gì**: đọc log train (`runs\forecast\A_fw_cesnet\tft_q\log\version_*\metrics.csv`), bảng điểm `results\forecast\A_fw_cesnet\bench_val.csv`, cache dự báo `results\forecast\A_fw_cesnet\<model>\pred_val.parquet` và tải thật trong `Data\processed\cesnet_ts24`, rồi vẽ hình.
- **Output**: thư mục `results\forecast\A_fw_cesnet\report_tft\`, gồm `fig1_loss_curve.png` … `fig5_cov90_per_institution.png`, `horizon_table.csv` (MAE và cov90 theo khoảng đoán trước), `per_institution.csv` (MAE và cov90 từng institution). Màn hình in ra các bảng số dùng ở slide 4, 7, 9.
- Tôi đã chạy sẵn script này trên đúng các file của máy anh, nên hình trong `docs\img\bao-cao-tft\` chính là output của nó. Chỉ cần chạy lại nếu anh train lại model.

### B. Số liệu trên test set + thí nghiệm bỏ biến lịch (khoảng 1,5–2 giờ)

```
python -m nfvscale run-exp tn1_forecast
```

- **Làm gì**: bỏ qua tft_q, lstm_q (đã train); train thêm `tft_q_nocal` (TFT không có biến lịch; trên máy anh tft_q mất 51 phút nên cái này cũng cỡ đó hoặc hơn); rồi dự báo và chấm 7 model trên test set; rồi chạy explain cho tft_q và tft_q_nocal.
- **Output**: `results\experiments\tn1_forecast\bench_test.csv` (bảng điểm), cache `results\forecast\A_fw_cesnet\<model>\pred_test.parquet`, model mới ở `runs\forecast\A_fw_cesnet\tft_q_nocal\`.

Sau đó vẽ các hình cho test set:

```
python scripts\tft_report_figs.py --split test --models tft_q lstm_q naive tft_q_nocal
```

- **Output**: ghi đè vào `results\forecast\A_fw_cesnet\report_tft\` (đổi tên thư mục cũ trước nếu muốn giữ hình val). Hình loss không đổi; các hình còn lại tính trên test set.
- Dùng khi thầy hỏi "kết quả có giữ trên dữ liệu chưa thấy về thời gian không". Lưu ý test là mùa hè, tải thấp hơn, nên sai số tính bằng instance nhỏ hơn val; chỉ so các model trong cùng một tập.

### C. (Tùy chọn) So với TimesFM

```
pip install -e ".[foundation]"
python -m nfvscale forecast-bench --scenario A_fw_cesnet --models tft_q timesfm --every 6 --use-cache
```

- Dòng 1 cài thư viện TimesFM (một lần). Dòng 2 tải weight TimesFM từ Hugging Face (lần đầu, cần internet), dự báo mỗi giờ một lần trên val set, và dùng lại cache của tft_q.
- **Output**: `results\forecast\A_fw_cesnet\bench_val.csv` (bị ghi đè chỉ còn hai model này; chép file cũ ra trước nếu cần giữ) và cache `results\forecast\A_fw_cesnet\timesfm\pred_val.parquet`.
