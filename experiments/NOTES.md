# NOTES

Sổ ghi kết quả và kết luận. Mọi điểm là `|mean reward per step|`, thấp hơn là tốt hơn.
Số đo ở episode ngắn (600/2016 bước) chỉ để chẩn đoán, không so được với điểm 8640 bước.

## v5 (2026-12-14): sau điểm Kaggle của v4 và v4c

### Điểm Kaggle và hiệu chỉnh
Train 30 và TUNE 10 đo ở 1 tuần (2016 bước), cùng tập kịch bản như mục v4.

| bản | Kaggle public | Kaggle so với v2 | train 30 | train so với v2 | TUNE 10 | TUNE so với v2 |
|---|---|---|---|---|---|---|
| v2 | 0.01650 | | 0.01310 | | 0.02415 | |
| v3a | 0.01505 | −8,8% | 0.01005 | −23,3% | 0.02421 | +0,3% |
| v3b | 0.01446 | −12,4% | 0.01085 | −17,2% | 0.02314 | −4,2% |
| v3c | 0.01616 | −2,1% | 0.01285 | −1,9% | 0.02396 | −0,8% |
| v4 | 0.01303 | −21,0% | 0.00878 | −33,0% | 0.02305 | −4,5% |
| v4c | **0.01256** | **−23,9%** | 0.00849 | −35,2% | 0.02289 | −5,2% |

Viết thay đổi trên Kaggle là w × train + (1 − w) × TUNE:

| thay đổi | Kaggle | train | TUNE | w |
|---|---|---|---|---|
| v3a so với v2 (vòng zone ổn định) | −8,8% | −23,3% | +0,3% | 0,39 |
| v3b so với v2 (đích làm mát) | −12,4% | −17,2% | −4,2% | 0,63 |
| v4 so với v2 | −21,0% | −33,0% | −4,5% | 0,58 |
| v3c so với v2 (nước nóng) | −2,1% | −1,9% | −0,8% | 1,12 |
| v4c so với v4 (nước nóng) | −3,6% | −3,3% | −0,7% | 1,12 |

- Ước lượng cho v4 (0.0128–0.0139) đúng: điểm thật 0.01303, ứng với w = 0,58.
- **Hai loại thay đổi cho hai mức w khác nhau.**
  - Thay đổi về comfort/dao động: Kaggle lấy khoảng nửa mức train (w 0,4–0,6).
  - Thay đổi tiết kiệm năng lượng sưởi: Kaggle lấy ít nhất bằng mức train (w ≈ 1,1, hai lần
    như nhau).
  - TUNE đánh giá thấp loại thứ hai. Kịch bản lạnh của TUNE (building_2000/fairbanks_1) là
    tòa nhà thiếu công suất, nơi phạt comfort chiếm phần lớn và chiếm cả trung bình TUNE.
- Vì vậy thay đổi năng lượng ở v5 được chọn chủ yếu theo train, với TUNE chỉ để chặn rủi ro.

### Điểm nằm ở đâu
- **v4, train 1 tuần:** comfort 2%, năng lượng 51%, carbon 46%. 6 kịch bản Fairbanks chiếm 46%
  trung bình train, Phoenix 18%, Singapore 15%, Denver 11%, Atlanta 10%.
- **Theo khoản** (trace v2 train, chia theo hệ số giá và carbon từng bước):
  - gas 44%, điện làm mát 28%, comfort 20%, quạt 5%, bơm 3%;
  - một kW gas bị phạt khoảng 0,5 lần một kW điện.
- **Gas lúc không có người** (đêm, cuối tuần, sưởi trước): 48–63% tổng gas ở Fairbanks.
- **Lãng phí 1: giữ setback.**
  - Khi setback, AHU chạy 80–90% thời gian để giữ mép dưới eco.
  - AHU đang chạy thì mọi zone của nó nhận ít nhất 10% damper khí trộn (30% gió ngoài).
  - Gió ngoài đi qua các zone không sưởi lúc không có người tốn 5–11% tổng gas ở các kịch
    bản Fairbanks. Ví dụ bt2/fairbanks_2 (V3AB): cuối tuần, gió ngoài chiếm 68 trên 115 kW gas.
- **Lãng phí 2: vừa làm lạnh vừa sưởi lại.**
  - Ở thời tiết ôn hòa, AHU hạ nhiệt độ gió cấp, hoặc mở economizer, cho một zone cần mát,
    trong khi các zone khác cùng AHU reheat.
  - Trần lợi ích: 1,9% trung bình train v2; 10–24% ở atlanta_2, denver_7, phoenix_1,
    fairbanks_5, denver_6.

### Trace v4c (1 tuần) và hai hướng
Trace `V4_V3C`: 18 kịch bản train Fairbanks/Denver/Atlanta (`experiments/traces/v5_v4c_train`)
và 10 kịch bản TUNE (`v5_v4c_tune`).

- **Cấp nhiệt đã hiệu quả.**
  - 80–96% nhiệt vào zone đi qua van mở hết và damper trên sàn, với gió ra ở trần 35 °C. Nước
    ở 76,8 °C (v3c).
  - Vì vậy gas chỉ còn phụ thuộc nhiệt độ zone và gió thải.
  - Ở trần 35 °C, gió thải trên mỗi kWh nhiệt vào zone là 0,3 (T_zone − OAT) / (35 − T_zone),
    không phụ thuộc lưu lượng. Con số này khoảng 1 ở bt1/fairbanks_1 (OAT trung bình −26 °C).
- **Gió ngoài qua zone không sưởi lúc không có người:** 7,3% gas train (trọng số theo gas),
  2,1% TUNE. Vượt ngưỡng 3%, nên thử A.
- **Vừa làm lạnh vừa sưởi**, kể cả economizer: 1,0% trung bình train, 0 ở TUNE. Đúng ngưỡng;
  B rẻ nên vẫn sàng lọc.
- **Khí hậu nóng** (trace v2): 65–93% điện làm mát và quạt tiêu thụ lúc có người. Đòn bẩy
  chính phía làm mát là đích làm mát, không phải setback.

**A (`NIGHT_CYCLE_K` 1, sưởi theo chu kỳ khi setback) không đạt.** So sánh trace bt8/fairbanks_8
1 tuần (`v5_nc1_train`) với v4c:
- Lúc setback, không tính sưởi trước:
  - AHU chạy còn khoảng một nửa thời gian (0,63 → 0,34), nhưng lưu lượng khi chạy gấp đôi (0,79 →
    1,52 m³/s).
  - Gió qua zone không sưởi chỉ giảm 27% (42,9 → 31,4 m³/s·h). Gió qua zone đang nạp tăng 21%
    (66,8 → 81,1).
  - Nhiệt vào zone tăng 18%, gió thải tăng 12%, nhiệt độ zone trung bình tăng 0,83 K.
- **Mỗi lần nạp một zone dài khoảng 2 bước.**
  - Khí trong zone tăng 4,5 K (trung vị), rồi rơi 1,9 K trong 4 bước sau khi đóng van.
  - Khí zone có nhiệt dung nhỏ, nên sưởi hết cỡ làm khí zone, gió hồi và gió thải nóng vọt.
- **Kết quả:** gas +3,2%, return xấu hơn 0,4%. Comfort tốt hơn 1,05, gần hết từ một zone trong
  một ngày.
- **Vật lý:** chu kỳ chỉ cắt được gió sàn qua zone không sưởi. Ở kịch bản này, phần đó tối đa
  khoảng 6% gas nếu bỏ được hết, và phần nóng vọt khi nạp ăn mất nó.
- NC1 vẫn chạy trên 12 kịch bản lạnh (Fairbanks, Denver) để có số tổng hợp (mục sàng lọc).

**Lưu ý đo:** chạy lặp nhiều lần trong một process với `env.reset()` không cho lại đúng kết quả
của một env mới (bt8/fairbanks_8, NC1: −46,33 so với −46,42). Chỉ so các lần chạy trên env mới
(`run_parallel`, `trace_policy`).

### Sàng lọc vòng 1 (1 tuần, so với `V4_V3C`)
Kết quả ở `experiments/results/v5_{train,tune}_1wk.csv`; dòng v4c lấy từ `v4_{train,tune}_1wk.csv`.
Mọi thay đổi tính theo phần trăm điểm trung bình của v4c: train 0,008489, TUNE 0,022885. Thời gian
chạy với 8 worker: 150 lượt train mất 68 phút, 50 lượt TUNE mất 34 phút.

| biến thể | đổi gì | train 30 | thắng / thua | tệ nhất train | TUNE 10 | tệ nhất TUNE | kết luận |
|---|---|---|---|---|---|---|---|
| V5_RF | `RECOVER_FRAC` 0.75, `ECO_FLOAT_HEAT_K` 5 | **−2,57%** | 18 / 0 | +0,03% | +0,22% | +1,03% (2000/fairbanks_1) | đạt |
| V5_H10 | `BAND_AIM_HEAT` 0.10 | −0,54% | 15 / 3 | +0,26% | −0,14% | +0,06% | đạt |
| V5_SAT35 | `SAT_MIXED_START` 0.35 | −0,45% | 11 / 2 | +2,26% (bt5/fairbanks_5) | −0,01% | +0,03% | đạt |
| V5_C10 | `BAND_AIM_COOL` 0.10 | −0,65% | 22 / 7 | +1,33% | +1,40% | +10,5% (2000/singapore_1) | loại (TUNE) |
| V5_SAT70 | `SAT_MIXED_START` 0.7 | +4,74% | 4 / 11 | +81,9% (bt2/phoenix_6) | 0,00% | +0,03% | loại |
| V5_NC1 | `NIGHT_CYCLE_K` 1 | +2,65% (12 kịch bản lạnh) | 6 / 6 | +7,2% (bt2/fairbanks_2) | | | loại |

- **RF (setback sâu hơn khi tòa nhà trống)**:
  - Lợi nhiều nhất ở khí hậu ôn hòa và lạnh: bt8/atlanta_1 −11%, bt2/denver_8 −8,4%,
    bt4/denver_2 −5,6%, bt8/fairbanks_8 −5,2%, bt1/fairbanks_1 −4,1%.
  - Phoenix cũng −0,9%, vì `RECOVER_FRAC` nới cả cận của float làm mát.
  - Comfort chỉ tăng 0,12% điểm.
  - Thua duy nhất ở tòa nhà thiếu công suất TUNE (2000/fairbanks_1 +1,03%, phần lớn là comfort).
  - Đây là thay đổi năng lượng sưởi, nên theo hiệu chỉnh, Kaggle lấy khoảng 1,1 lần mức train.
- **SAT35**:
  - Lợi ở khí hậu ôn hòa, nơi AHU làm lạnh trong khi zone khác reheat: bt5/phoenix_1 −9,2%,
    bt1/denver_7 −6,6%, bt7/atlanta_8 −3,3%.
  - Thua ở bt5/fairbanks_5 +2,3%.
- **SAT70**: giữ gió cấp tới khi nhu cầu làm mát vượt 0,7 thì zone nóng không được làm mát
  (comfort +3,2% điểm train).
- **C10**: tốt trên train nhưng mất comfort ở TUNE (Singapore +10,5%, Atlanta và Denver
  +2%). Giống bài học v3b: đích làm mát đã sát mép trên.
- **NC1**: khớp phân tích trace. Thua nhiều nhất ở kịch bản lạnh nhất (bt2/fairbanks_2 +7,2%,
  bt7/fairbanks_7 +4,0%, bt1/fairbanks_1 +3,4%), lợi 1–2% ở các kịch bản ôn hòa.

### Sàng lọc vòng 2 và 3 (1 tuần, so với `V4_V3C`)
Cùng hai CSV như vòng 1. Lượt train của vòng 2 bị dừng ở 60/120 (15/30 kịch bản), nên RFK,
RF2 và ALL chỉ có 15 kịch bản train. Chúng đã bị loại nên không chạy nốt. Vòng 3 chạy nốt RFC
và thêm RFCS.

| biến thể | đổi gì (trên v4c) | train | thắng / thua | tệ nhất train | TUNE 10 | kết luận |
|---|---|---|---|---|---|---|
| **V5_RFC** | RF + `ECO_FLOAT_COOL_K` 5 | **−3,35%** (30) | **29 / 0** | −0,05% | +0,01% (tệ nhất +1,03%, 2000/fairbanks_1) | **đạt: v5** |
| V5_RF | `RECOVER_FRAC` 0.75, `ECO_FLOAT_HEAT_K` 5 | −2,57% (30) | 18 / 0 | +0,03% | +0,22% | đạt: v5a |
| V5_RFCS | RFC + SAT35 | −3,09% (30) | 28 / 2 | +7,4% (bt1/phoenix_5) | 0,00% | loại |
| V5_ALL | RF + H10 + SAT35 | −3,22% (15) | 10 / 1 | +1,0% | +0,59% (2000/fairbanks_1 +2,3%) | loại (TUNE) |
| V5_RF2 | `RECOVER_FRAC` 1.0, `ECO_FLOAT_HEAT_K` 7 | −2,81% (15) | 7 / 0 | 0,0% | +1,17% (2000/fairbanks_1 +3,2%) | loại (TUNE) |
| V5_RFK | chỉ `ECO_FLOAT_HEAT_K` 5 | −0,68% (15) | 2 / 0 | +0,05% | 0,00% (không đổi gì) | loại |

- **Phần lợi của RF đến từ `RECOVER_FRAC`.**
  - RFK không đổi gì ở TUNE. Trên cùng 15 kịch bản train, RFK được −0,7% còn RF được −2,0%,
    tức RFK chỉ đạt khoảng một phần ba.
  - Ở trời lạnh, cận theo tốc độ hồi phục đã học mới là cận đang chặn, không phải
    `ECO_FLOAT_HEAT_K`.
- **Float làm mát (RFC so với RF, cùng kịch bản):**
  - train −0,8%, thắng 21, thua 0 (Phoenix −2,6%, Singapore −1,3%, Denver −0,5%, Atlanta
    −0,4%);
  - TUNE −0,2% (Atlanta −1,9%, Singapore −2,1%, Phoenix +1,3%).
- **Phần thua ở TUNE của mọi biến thể RF** là tòa nhà thiếu công suất 2000/fairbanks_1 (+1,0%).
  - Setback sâu hơn thì kết cấu lạnh hơn, mà tòa nhà không đủ công suất để kéo về kịp.
  - Thêm H10 (đích sưởi thấp hơn) làm tệ hơn: +2,3%. RF2 cũng vậy: +3,2%.
- **SAT35 và float làm mát xung đột ở bt1/phoenix_5** (RFCS so với RFC: +12%), nên bỏ SAT35.
- **Chọn:** v5 = RFC, v5a = RF (v5 bỏ float làm mát), theo quy tắc trong kế hoạch.
  - Đây là thay đổi tiết kiệm năng lượng sưởi và làm mát, w khoảng 1,1. Kỳ vọng Kaggle vào khoảng
    −3% so với v4c.
  - Đây là ước lượng, chưa đo trên Kaggle.

### v5 chọn (mặc định trong `transfer_policy.py`, đóng băng `transfer_policy_v5.py`)
v5 = v4c + `RECOVER_FRAC` 0.75 + `ECO_FLOAT_HEAT_K` 5 + `ECO_FLOAT_COOL_K` 5. Như vậy v3c
(`HW_T_MIN` 350, `HW_DP_COIL` 1.25) cũng bật từ v5.
- Ba công tắc mới (`NIGHT_CYCLE_K`, `NIGHT_CYCLE_COOL`, `SAT_MIXED_START`) vẫn ở trong mã và
  mặc định tắt.
- `variants.py`:
  - `_V2` ghim thêm `RECOVER_FRAC` 0.5, `ECO_FLOAT_HEAT_K` 3, `ECO_FLOAT_COOL_K` 3, nên mọi biến
    thể cũ giữ nguyên nghĩa;
  - `V5` = mặc định, `V5A` = v5 với `ECO_FLOAT_COOL_K` 3 (= V5_RF);
  - `NOTEBOOKS = {"v5a": V5A}`.
- **Notebook:**
  - `submission.ipynb` = v5, `submission_v5a.ipynb` = v5a;
  - `submission_v4.ipynb` = v4, đúng bản đã nộp (0.01303);
  - `submission_v4c.ipynb` (0.01256) và `submission_v3ab.ipynb` giữ nguyên như lúc sinh.

### Đủ 8640 bước (v5 = `V5_RFC`, v5a = `V5_RF`, so với `V4_V3C`)
File `results/v5_8640.csv`, `v5_8640_v4c.csv` (v4c trên bt2/fairbanks_2) và
`v5_8640_tune.csv`. Dòng v4c còn lại lấy từ `v4_8640*.csv`.

| kịch bản | v4c | v5 | v5a |
|---|---|---|---|
| bt5/phoenix_1 | 0,00336 | −3,8% | −3,7% |
| bt2/fairbanks_2 (85 zone) | 0,01538 | −3,6% | −3,6% |
| bt8/denver_6 | 0,00371 | −2,4% | −0,2% |
| bt1/fairbanks_1 | 0,05504 | −1,0% | −1,0% |
| TUNE building_2000/fairbanks_1 (thiếu công suất) | 0,08494 | +0,3% | +0,3% |

- **Đạt cả hai tiêu chí:** tổng thấp hơn v4c, không kịch bản nào xấu hơn +3%.
  - Trung bình đều theo kịch bản: v5 −2,1%, v5a −1,6%.
  - Trung bình điểm của 5 kịch bản: −0,65%, vì bị hai kịch bản Fairbanks lớn chi phối.
- **Tòa nhà thiếu công suất** chỉ +0,3% qua 30 ngày, nhỏ hơn mức +1,0% của tuần đầu.
- **bt1/fairbanks_1** chỉ còn −1,0% qua 30 ngày, so với −4,1% trong tuần đầu. Đây là kịch bản
  rất lạnh: cận theo tốc độ hồi phục giữ setback nông.
- **Float làm mát** (v5 so với v5a) lợi rõ ở bt8/denver_6 (−2,2%). Ở các kịch bản khác gần như
  không đổi.

### Điểm Kaggle của v5 (15/12/2026)
| bản | Kaggle public | so với v4c | so với v2 |
|---|---|---|---|
| v4c | 0.01256 | | −23,9% |
| v5 | 0.01242 | −1,1% | −24,7% |
| v5a | **0.01239** | **−1,35%** | **−24,9%** |

- **v5a là bản final** cho báo cáo và thuyết trình.
- Setback sưởi sâu hơn (v5a so với v4c): Kaggle −1,35%, train 1 tuần −2,57%, TUNE +0,22%.
  Ứng với w ≈ 0,5, thấp hơn mức 1,1 của thay đổi nước nóng.
- Float làm mát (v5 so với v5a): Kaggle +0,24%, trong khi train −0,8% và TUNE −0,2%. Lợi ở
  train đến từ các kịch bản nóng; tập ẩn không hưởng được.

### Kiểm tra đóng gói
- **pytest `transfer_policy_test.py`: 49 test qua.** Gồm:
  - audit tĩnh;
  - mặc định khớp từng action với `transfer_policy_v5.py`;
  - `V4` khớp từng action với `transfer_policy_v4.py` (400 bước bt8/fairbanks_8, qua một đêm vào
    giờ comfort), `V2` khớp `transfer_policy_v2.py`;
  - `V5` bằng đúng mặc định;
  - notebook khớp policy.
- **Cấu hình hiệu dụng** (mặc định mới + override):
  - `V4` bằng đúng `DEFAULT_CONFIG` của v4 đóng băng (cộng ba công tắc mới = 0);
  - `V4_V3C` bằng đúng v4 + 2 key v3c;
  - v5 khác v4c đúng 3 key.
- **Đồng nhất v4c trên mã đã đóng gói:** `V4_V3C`, 1 tuần, file
  `results/v5_identity_check.csv`. `total_reward` trùng từng chữ số với dòng cũ trong
  `v4_train_1wk.csv`: bt8/fairbanks_8 −46,22750477070804, bt5/phoenix_1 −4,912057077526697.
- **`build_notebook.py --check` và `--variant all --check`:** up to date.
- **Gateway thật** (`run_local.py`, 288 bước, building_train_1/atlanta_2): cả `submission.ipynb`
  và `submission_v5a.ipynb` đều chạy được, reward −0,00082. Guard, bad obs, fallback đều 0;
  1,39 và 1,34 ms/bước.

## v4 (2026-12-14): sau điểm Kaggle của v3

Điểm public Kaggle (thấp hơn là tốt hơn): **v2 0.01650**, v3a 0.01505, v3b 0.01446, v3c
0.01616. Mọi số local dưới đây đo ở 1 tuần (2016 bước), trừ mục 8640 bước.
TUNE = building_2000 + building_2003 × 5 trạm (10 kịch bản, như mục v3).

### Đối chiếu local với Kaggle
| | train 30 kịch bản, so với v2 | TUNE 10 kịch bản, so với v2 | Kaggle public | Kaggle so với v2 |
|---|---|---|---|---|
| v2 | | | 0.01650 | |
| v3a | −23,3% (thắng 19, không thua) | +0,3% | 0.01505 | −8,8% |
| v3b | −17,2% (thắng 30) | −4,2% | **0.01446** | **−12,4%** |
| v3c | −1,9% (thắng 16, thua 5) | −0,8% | 0.01616 | −2,1% |
| v3a + v3b (`V3AB`) | **−28,0%** (thắng 30) | −3,8% | chưa nộp | |

- Train xếp v3a trên v3b, Kaggle thì ngược lại. Lý do: các tòa nhà train có nhiều zone
  dao động hơn tập ẩn, mà dao động là thứ v3a sửa.
- TUNE xếp đúng v3b trên v3a nhưng đánh giá thấp v3a. Kaggle nằm giữa hai tập.
- Vì vậy v4 được chọn trên cả hai tập: chỉ nhận thay đổi không làm xấu kịch bản nào đáng kể.
- **Hiệu chỉnh** (thêm vào sau khi có điểm v2): viết thay đổi trên Kaggle là
  w × train + (1 − w) × TUNE.
  - v3a cho w ≈ 0,39, v3b cho w ≈ 0,63. v3c thì cả ba nơi đều nhỏ và cùng chiều.
  - Train phóng đại các thay đổi sửa dao động: trên Kaggle v3a chỉ được 0,38 lần mức train.
    Ngược lại, TUNE đánh giá thấp chúng.
  - Ước lượng thô với w = 0,39–0,63: v3a + v3b khoảng 0.0134–0.0143, v4 khoảng
    0.0128–0.0139. Ở w = 0,5 là 0.0139 và 0.0134. Đây chỉ là ước lượng: public chỉ dùng
    khoảng 33% kịch bản ẩn.
- v3c tốt hơn v2 trên Kaggle (−2,1%), khớp với train và TUNE. Trước đây v3c bị loại khỏi v4
  chỉ vì là bản v3 kém nhất, nên được thử lại trên nền v4 (mục "v4 + v3c" bên dưới).
- `V3AB` tốt hơn cả v3a lẫn v3b ở mọi kịch bản train.
- File: `results/v4_train_1wk.csv`, `results/v4_tune_1wk.csv`.

### Chẩn đoán từ trace v2 (train, 1 tuần)
- **Năng lượng đêm ngày làm việc** (19–6 giờ) chiếm 27% năng lượng: Fairbanks 33%, Denver 36%,
  Atlanta 30%, Phoenix 17%, Singapore 11%.
- **Ví dụ bt2/fairbanks_2.**
  - Sưởi trước bắt đầu khoảng 22:00–00:00; từ 2 giờ sáng tòa nhà đã ở khoảng 21,9 °C.
  - Gas ban đêm 306–434 kW, cao hơn ban ngày (165–291 kW).
  - Nguyên nhân: tốc độ hồi phục học ở mức cả tòa nhà chỉ khoảng 2,7–3,7 K/h, trong khi
    từng zone hồi phục khoảng 10 K/h (trung vị). Thời gian sưởi trước bị kéo tới trần
    `LEAD_MAX_H` 8 giờ.
- **Sáng thứ Hai, sau cuối tuần, zone hồi phục chậm hơn** (sưởi hết cỡ, dưới 20 °C).
  - Fairbanks: trung vị 8,3 so với 11,7 K/h; p25 1,7 so với 4,8 K/h.
  - Atlanta/Denver: như nhau.
  - Kết luận: kết cấu có quán tính nhiệt.
- **`num_occupants` là số người thô cả khi chạy local lẫn trên Kaggle.**
  - Gateway cố ý giữ lỗi đánh máy `_occupancy_normalization_constant`. Observation đọc
    `occupancy_normalization_constant`, và giá trị này vẫn là 0.
  - Ghi chú cuối mục v3 ("local 125, Kaggle 0") là **sai**.

### Ứng viên (công tắc trong `DEFAULT_CONFIG`, biến thể trong `variants.py`)
TUNE, 10 kịch bản, so với `V3AB`:

| biến thể | thay đổi trên V3AB | TB | thắng/thua | tệ nhất |
|---|---|---|---|---|
| C05 | `BAND_AIM_COOL` 0.05 | +5,3% | 3/6 | singapore_1 +36% |
| F6 | `ECO_FLOAT_*_K` 6 | −0,2% | 6/1 | +0,1% |
| H15 | `BAND_AIM_HEAT` 0.15 | −0,5% | 4/1 | fairbanks_1 +1,2% |
| PRE | `PRE_RATE_ALPHA` 0.5 | +0,8% | 7/3 | fairbanks_1 +3,0% |
| PH | H15 + PRE | +2,6% | 7/3 | fairbanks_1 +9,0% |
| PHH | PH + `HOLIDAY_WAIT_H` 1 | −0,4% | 8/2 | fairbanks_1 +3,6% |

- **H15 thắng lớn ở mùa sưởi ôn hòa:** building_2000 phoenix_1 −28%, atlanta_1 −12%,
  denver_2 −9%.
- **PRE:** denver_2 −8%.
- **C05:** phạt comfort tăng ở mọi khí hậu nóng, nên loại.
- **F6:** gần như không đổi, nên bỏ.

### Tòa nhà thiếu công suất giữa mùa đông (TUNE building_2000/fairbanks_1, điểm ~0,10)
Kịch bản này nặng gấp khoảng 10 lần một kịch bản thường, nên quyết định phần lớn trung
bình TUNE. Trace ở `traces/v4_tune_fb1/<biến thể>`.
- **Thiếu sưởi cả ngày.**
  - Cả 14 zone đều có lúc sưởi hết cỡ mà vẫn dưới dải.
  - Phạt comfort rải đều từ 6 đến 18 giờ.
  - Phần phạt thêm của PRE và H15 nằm hoàn toàn ở các zone thiếu sưởi.
- **Cơ chế:** sưởi trước dài và sớm (tốc độ chung của tòa nhà) cũng sưởi ấm kết cấu, và
  zone sống nhờ phần nhiệt đó suốt ngày. Sưởi muộn hơn (PRE) hoặc đích thấp hơn (H15) làm
  kết cấu lạnh hơn.
- **Chốt zone thiếu sưởi** (`SHORT_HOLD_H`):
  - Zone sưởi hết cỡ mà vẫn dưới dải thì giữ đích 0,35 và tốc độ chung trong 26 giờ comfort.
  - **Chỉ tính từ 4 giờ sau đầu giờ comfort** (`SHORT_AFTER_H`).
  - Bản đầu tính cả buổi sáng, nên bật nhầm ở building_2000 atlanta_1 và denver_2. Ở đó
    zone chỉ thiếu sưởi sáng thứ Hai từ 6 đến 9 giờ, vì hồi phục chậm sau cuối tuần.
  - Bản sửa bật ở 10/14 zone fairbanks_1, 1/85 zone bt2/fairbanks_2, và 0 zone ở các kịch
    bản ôn hòa.
- **Chốt theo zone chưa đủ** (H15 + chốt: +0,6%): các zone không bị chốt lấy nhiệt của zone
  thiếu sưởi qua tường chung. Thêm `SHORT_FRAC` 0.25: khi ít nhất 25% số zone thiếu sưởi
  thì chốt cả tòa nhà. Khi đó H15 + chốt cho 0.1041, đúng bằng V3AB.
- **Ngày lễ** (thứ Hai đầu tiên là ngày lễ), với H15:

  | | không ngày lễ | có ngày lễ |
  |---|---|---|
  | không chốt | 0.1054 | 0.1078 |
  | có chốt | 0.1047 | 0.1075 |

  Nghỉ cả ngày thứ Hai giữa mùa đông làm kết cấu nguội thêm một ngày, nên phạt comfort
  thứ Ba tăng từ 1,4 lên 3,75 (×1e-3).
- **Ngày lễ trong cả gói** (`V4_G` so với `V4_GNH`, 9 kịch bản có ngày lễ): có lợi ở 9/9,
  từ −0,7% đến −11%, trung bình −5%. Kể cả fairbanks_1 (−2,3%), vì ngày lễ cũng tắt PRE ở
  tuần đầu. Vậy giữ ngày lễ.

### Gói v4 có chốt, sàng lọc (`V4_G`: V3AB + H15 + PRE + ngày lễ + chốt theo zone)
| | train 30 so với V3AB | thắng/thua | TUNE 10 so với V3AB |
|---|---|---|---|
| `V4_G` | **−7,1%** | 20/0 (10 kịch bản mùa hè không đổi) | −0,3% (fairbanks_1 +3,3%) |
| `V4_GNP` (không PRE) | −5,6% | 20/0 | 0,0% |
| `V4_GC` (PRE cả làm mát) | 12 kịch bản nóng: −0,2% (7/4) | | −0,5% |

- Train theo trạm (so với V3AB): Atlanta −12%, Denver −18%, Fairbanks −6,6%, Phoenix −2,6%,
  Singapore −0,9%.
- PRE ở bt2/fairbanks_2: năng lượng −1,1% nhưng comfort tăng tương đương, nên hòa.

### v4 chọn (mặc định trong `transfer_policy.py`, đóng băng `transfer_policy_v4.py`)
`HEAT_I_RESET` 1, `HEAT_BOOST_RATE` 0.1, `BAND_AIM_COOL` 0.15 (v3a + v3b), `BAND_AIM_HEAT`
0.15, `PRE_RATE_ALPHA` 0.5 (`PRE_SHORT_H` 16, `PRE_COOL` 1), `SHORT_HOLD_H` 26,
`SHORT_AFTER_H` 4, `SHORT_FRAC` 0.25, `HOLIDAY_WAIT_H` 1. v3c vẫn tắt.

### Đo bản v4 cuối (`transfer_v4`, đóng băng)
**1 tuần:**

| | train 30 | so với v2 | so với V3AB | thắng/thua so với V3AB | TUNE 10 | so với v2 | so với V3AB |
|---|---|---|---|---|---|---|---|
| v2 | 0.01310 | | | | 0.02415 | | |
| V3AB (v3a + v3b) | 0.00943 | −28,0% | | | 0.02322 | −3,8% | |
| **v4** | **0.00878** | **−33,0%** | **−6,9%** | 27/2, tệ nhất +0,6% (bt1/phoenix_5) | **0.02305** | **−4,5%** | −0,7% (8/2) |

- **Train theo trạm** (v4 so với V3AB): Atlanta −12%, Denver −18%, Fairbanks −6%,
  Phoenix −3%, Singapore −1%.
- **TUNE theo kịch bản:**
  - building_2000: phoenix_1 −28%, denver_2 −16%, atlanta_1 −12%;
  - singapore_6 −4%, fairbanks_5 −4%;
  - thua: fairbanks_1 +2,8% (tòa nhà thiếu công suất) và atlanta_5 +0,4%.

**Episode đủ 8640 bước** (`results/v4_8640*.csv`):

| kịch bản | V3AB | v4 | đổi |
|---|---|---|---|
| bt1/fairbanks_1 | 0.06109 | 0.05758 | −5,7% |
| bt5/phoenix_1 | 0.00447 | 0.00367 | −17,8% |
| bt8/denver_6 | 0.00395 | 0.00371 | −6,1% |
| TUNE building_2000/fairbanks_1 | 0.08514 | 0.08612 | +1,1% |

- **Chốt theo ngày qua cả tháng** (`guard_probe`):
  - building_2000/fairbanks_1: chốt toàn tòa nhà 22/30 ngày; các ngày 19–29 chỉ còn
    14–35% zone thiếu sưởi.
  - bt1/fairbanks_1: chốt toàn tòa nhà 7/30 ngày, mà tháng đó vẫn −5,7%.
- **Rủi ro đã biết:** chốt lâu hơn hoặc chốt vĩnh viễn sẽ bảo vệ tòa nhà thiếu công suất,
  nhưng lấy mất phần lợi ở bt1/fairbanks_1 (−0,0035 tuyệt đối, so với +0,0010). Vì vậy
  giữ nguyên như hiện tại.

### Kiểm tra
- **pytest** `transfer_policy_test.py`: 46/46 qua.
  - `test_defaults_act_exactly_like_frozen_v4` và `test_v2_variant_acts_exactly_like_frozen_v2`
    chạy 400 bước trên bt8/fairbanks_8: một đêm và sáng thứ Hai trong giờ comfort.
- **Chạy thật** (`results/v4_identity_check.csv`, 2 kịch bản × 1 tuần):
  - biến thể `V2` trên code v4 cho `total_reward` trùng từng chữ số với `transfer_v2`;
  - `V3AB` trùng số đo ở đợt đối chiếu.
- **Tái cấu trúc `variants.py`:** mọi biến thể ghim công tắc v3/v4 qua gốc `_V2`. Đã kiểm
  tra: 34 biến thể cũ giữ nguyên cấu hình hiệu lực sau khi đổi mặc định.
- **Gateway thật** (`run_local.py`, 288 bước atlanta_2):
  - v4 −0.2712 (trung bình −0.000942);
  - `submission_v3ab.ipynb` −0.4467;
  - guard / bad obs / fallback đều 0, 0,86 ms/bước.
- **Notebook:**
  - `submission.ipynb` = v4;
  - `submission_v3ab.ipynb` = v3a + v3b, khác v4 đúng 5 key;
  - `submission_v3{a,b,c}.ipynb` giữ nguyên như đã nộp.

### v4 + v3c (sau khi có điểm Kaggle của v2)
v3c (nước nóng: `HW_T_MIN` 350, `HW_DP_COIL` 1.25) trên Kaggle tốt hơn v2 2,1%, nên được thử
lại trên nền v4 (biến thể `V4_V3C`, notebook `submission_v4c.ipynb`). So với `transfer_v4`:

| | 1 tuần, train 30 | 1 tuần, TUNE 10 | 8640 bước, 4 kịch bản |
|---|---|---|---|
| v4 + v3c | **−3,3%**, thắng 15 / thua 2, tệ nhất +2,1% (bt8/atlanta_1) | −0,7%, thắng 4 / thua 1 (+0,2%) | **−2,6%** |

- **Kaggle public:** v4c 0.01256, v4 0.01303, tức −3,6% (mục v5).

- **8640 bước:**
  - bt5/phoenix_1 −8,5%;
  - bt1/fairbanks_1 −4,4%;
  - TUNE building_2000/fairbanks_1 −1,4%, giờ còn tốt hơn cả V3AB (−0,2%), nên rủi ro đã
    biết của v4 không còn;
  - bt8/denver_6 +0,1%.
- **Train theo trạm:** Denver −5,7%, Fairbanks −5,2%, Atlanta −1,9%, Phoenix −0,4%,
  Singapore 0.
- **Nguồn lợi:** phạt comfort gần như không đổi; phần lợi đến từ gas và điện bơm.
- **Vì sao trên nền v4 lợi hơn trên nền v2** (−3,3% so với −1,9% trên train): hai kịch bản mà
  v3c từng thua nặng trên v2 (bt4/fairbanks_4 +21%, bt8/atlanta_1 +11%) là các kịch bản dao
  động. Trên v4 (đã có v3a), bt4/fairbanks_4 còn −5,3%, bt8/atlanta_1 chỉ +2,1%.
- **Gateway thật** (288 bước atlanta_2): −0.2362, so với v4 −0.2712. Guard / bad obs /
  fallback đều 0.
- **Notebook:** `submission_v4c.ipynb` khác `submission.ipynb` đúng 2 key. Đo local cho thấy
  đây là bản tốt nhất. `submission.ipynb` vẫn là v4 (không đổi), để Kaggle phân xử.

## v3 (2026-12-13): so sánh v1/v2, ba hướng thử trên Kaggle

Mọi số dưới đây đo ở 1 tuần (2016 bước), chỉ để chẩn đoán, không phải điểm 8640 bước.

### v1 → v2 (trace 1 tuần, 30 kịch bản train; `experiments/traces/v{1,2}_train_1wk`)

| | Atlanta | Denver | Fairbanks | Phoenix | Singapore | TB trạm |
|---|---|---|---|---|---|---|
| v1 | 0.00630 | 0.00685 | 0.02464 | 0.01303 | 0.01020 | 0.01221 |
| v2 | 0.00692 | 0.00976 | 0.03155 | 0.01025 | 0.00705 | 0.01310 |
| đổi | +10% | +42% | +28% | −21% | −31% | +7% |

- **Theo khoản:** quạt −54%, làm mát −19%, bơm −20%, năng lượng lúc không có người −15%.
  Ngược lại phạt comfort ×3,4 (0.00078 → 0.00262) và gas +16%. v2 thắng 16/30 kịch bản.
- **Dao động ở mùa sưởi.**
  - Tỉ lệ bước có người mà zone nhảy hơn 2 K trong 5 phút:
    - Fairbanks 1,9% → 10,8%;
    - Denver 0,5% → 3,5%;
    - Atlanta 0,06% → 1,3%.
  - Phạt *quá nóng* xuất hiện giữa mùa sưởi; ở v1 gần như bằng 0.
  - Chỉ vài zone dao động, ví dụ `building_train_4` VAV_36: chu kỳ 5 bước, 17 → 28 °C.
  - Cơ chế (replay từng bước trạng thái PI của zone đó):
    - zone phản ứng trễ 1 bước;
    - một bước sưởi hết cỡ ở trần 1.0 của v2 (0,63 m³/s, 35 °C) làm zone +8 K;
    - tích phân sưởi bị anti-windup đóng băng ở khoảng 0,5 khi đầu ra kẹp ở 0;
    - tích phân làm mát xả chậm, nên zone bị làm mát quá xuống 17 °C, rồi sưởi hết cỡ
      trở lại.
- **Leave-one-out trên TUNE** (`results/ablation_v3_tune_1wk.csv`; 10 kịch bản
  building_2000 + building_2003; so với v2):
  - **bỏ C** (gió cấp lạnh): +38%, kém hơn ở 9/10 kịch bản. Đây là phần thắng lớn nhất của v2.
  - **bỏ B** (trần sưởi theo áp suất): +69%. building_2000 thiếu công suất sưởi, riêng
    fairbanks_1 +155%. Ở building_2003, nơi chỉ làm mát, không đổi.
  - **bỏ A** (thả trôi khi trống): +5–7% trên 2 kịch bản (atlanta_5, denver_6).
  - Kết luận: B có lợi ở tòa nhà thiếu công suất sưởi nhưng gây dao động ở các zone phản ứng
    nhanh. C và A là phần v2 thắng v1.

### Ba hướng v3 (công tắc trong `DEFAULT_CONFIG`, mặc định tắt = v2)
Notebook: `submission_v3{a,b,c}.ipynb`; biến thể và ghi chú trong `variants.py`
(`NOTEBOOKS`).

| | thay đổi | TUNE 10 kịch bản | 4 kịch bản train dao động |
|---|---|---|---|
| v3a | `HEAT_I_RESET` 1 + `HEAT_BOOST_RATE` 0.1 | +0,3% (−1,9% … +4,7%) | **−61%** (−52% … −70%) |
| v3b | `BAND_AIM_COOL` 0.15 | **−4,2%**, thắng 9/10 (0 … −18%) | chưa đo |
| v3c | `HW_T_MIN` 350 + `HW_DP_COIL` 1.25 | −0,8%, thắng 4/10, không thua | chưa đo |

- **Tách v3a** (4 kịch bản train dao động: `results/osc_check_train_1wk.csv`):
  - chỉ reset: −50%;
  - chỉ boost: −58%;
  - cả hai: −61%;
  - thêm `COOL_I_RESET`: −61%, nhưng +3% ở atlanta_5 nóng, nên đã loại.
- **Chi phí của v3a ở building_2000** (atlanta_1 +4,7%) đến từ boost (+4,5%); riêng reset là
  +0,2%.
- **Notebook đi qua gateway thật** (`run_local.py`, 288 bước atlanta_2):
  - guard / bad obs / fallback đều 0, khoảng 0,5 ms/bước;
  - v2 −0.4575, v3a −0.4467, v3b −0.4552, v3c −0.3947.
- **Mặc định = v2:** `test_defaults_act_exactly_like_frozen_v2` so action từng bước với
  `transfer_policy_v2.py`. Thêm vào đó, 2 kịch bản × 576 bước cho `total_reward` trùng nhau.
- ~~Lưu ý khi đo local: `run_parallel`/`trace_policy` đặt hằng số chuẩn hóa occupancy là
  125, còn gateway Kaggle là 0.~~ **Sai** (xem mục v4): cả hai đều là số người thô.

## v2 (2026-12-13): chẩn đoán và ablation

`transfer_v1` = bản v1 đóng băng (`baselines/transfer_policy_v1.py`). Các biến thể
trong `experiments/variants.py` chỉ đổi key trong `DEFAULT_CONFIG`; ở giá trị mặc định,
policy mới cho `total_reward` trùng v1 đến từng chữ số (288 bước, 2 kịch bản).

### Chẩn đoán v1
- **Cơ cấu năng lượng (trace 1 tuần, train):**

  | | gas | làm mát | quạt |
  |---|---|---|---|
  | Fairbanks | 93% kWh | | |
  | Denver | 82% kWh | | |
  | Singapore | | 80% | 20% |
  | Phoenix | | 69% | 19% |

- **Phần năng lượng + carbon tiêu lúc không có người:** Fairbanks 61%, Denver 48%,
  Atlanta 33%, Phoenix 28%, Singapore 21%.
  - Comfort chỉ bị chấm khi có người; người chỉ có mặt ngày làm việc, 6–19 giờ.
  - v1 vẫn giữ mép dải eco suốt đêm, nên AHU chạy 57–90% thời gian lúc không có người.
  - Observation có `num_occupants` (số thô, cả tòa nhà) để kiểm tra có người hay không.
- **Thiếu công suất sưởi, đã xác nhận trên `building_1000`** (denver_1, fairbanks_3).
  Ở các zone tệ nhất, lúc lạnh mà có người:
  - van 1.00, damper 0.50;
  - lưu lượng 0.32 so với setpoint 2.0;
  - gió ra 35 °C (chạm trần), áp suất 200 Pa (sàn).

  Coil chưa phải giới hạn, lượng gió mới là giới hạn. Nguyên nhân: yêu cầu tăng áp suất
  chỉ tính damper ≥ 0.9, mà damper sưởi bị kẹp ở 0.5.
- **Singapore, `building_1000`:**
  - gió cấp median 19 °C, áp suất 425 Pa;
  - lưu lượng mỗi zone gấp 2–3 lần, quạt gấp 6–10 lần so với tòa nhà train.

  Gió cấp ấm buộc phải đẩy nhiều gió. Simulator có COP không đổi và quạt ∝ lưu lượng ×
  áp suất, nên gió lạnh hơn rẻ hơn.

### Ablation (TUNE, building_2000–2007 × 5 trạm = 40 kịch bản × 8640 bước)
Các cấu hình:

| tên | thay đổi |
|---|---|
| B1 | `SP_REQUEST_HEAT` 0.95 |
| B2 | B1 + `HEAT_DAMPER_MAX` 1.0 |
| A3 / A6 | `ECO_FLOAT_*_K` 3 / 6 |
| C | `SAT_COOL_WARM` 291, `COOL_SAT_START` 0 |
| A3B2, A3B2C | tổ hợp |

**Đã dừng khi chưa có lượt nào xong** (13/12): bạn chọn nộp thẳng v2 và tự chấm trên
Kaggle. Ước lượng thời gian của đợt này là 12–16 giờ, không phải 7 giờ: mỗi lượt khoảng
18 phút với 8 worker, và tòa nhà TUNE lớn hơn train khoảng 30%.

### v2 đã áp dụng (chưa đo ở 8640 bước)
- **Trần damper sưởi theo áp suất, `HEAT_FLOW_FRAC` 0.5.**
  - Coil giữ 35 °C tới khoảng 1.0 m³/s (C_w ≈ 561 W/K).
  - Trần = 1.0 ở 200 Pa, 0.91 ở 600 Pa, 0.5 ở 2000 Pa.
- **Áp suất chỉ theo damper làm mát.** `B`/`BP` trong `variants.py` lần lượt là cách v2
  làm và cách tăng áp suất khi sưởi (đã loại).
- **Thả trôi khi trống, `ECO_FLOAT_*_K` 3 với `RECOVER_FRAC` 0.5.**
  - Độ trôi chặn ở mức phục hồi được trong 0.5 × (8 − 0.5) giờ với tốc độ net đã học.
  - Ở Fairbanks gần như không trôi.
- **Gió cấp khi làm mát:** `SAT_COOL_WARM` 291, `COOL_SAT_START` 0.
- **Kiểm tra code:** tắt hết các thay đổi trên thì `total_reward` trùng `transfer_v1`
  (288 bước, 2 kịch bản); pytest 35/35; `submission/run_local.py` qua gateway OK.
- **Quan sát 1 ngày (288 bước, không phải đo điểm):**
  - phoenix_4: 0.0091 → 0.0060;
  - fairbanks_1: 0.0149 → 0.0172. Ngày đó là Chủ nhật, không có người; v2 sưởi trước
    mạnh hơn cho sáng thứ Hai, nên trong khung 1 ngày chỉ thấy chi phí mà chưa thấy
    lợi ích comfort.
- Muốn đo: chạy `run_parallel.py` với `transfer_v1 experiments.variants:V2` (hoặc từng
  thay đổi `B`, `A3`, `C`) rồi dùng `ablation_report.py --ref transfer_v1`.

## Trạng thái (2026-12-12)

- Baseline train 8640 bước: 16/120 lần chạy xong (`baselines/train_baselines_8640.csv`).
  Đã tạm dừng để nhường CPU/RAM; chạy lại cùng lệnh để tiếp tục.
- Validation v1 so với pid_water (60 kịch bản × 8640 bước): đang chạy.
- Trace v1 trên train (1 tuần/kịch bản): đang chạy.
- Phân tích đầy đủ pid_water (biểu đồ 3 kịch bản tệ nhất): chưa làm, chờ CPU.

## Những gì đã đo được

### pid_water (trace 2 ngày, building_train_8/fairbanks_8, sơ bộ)
- Khoảng 50% phạt comfort rơi vào giờ 6–7 sáng: không sưởi trước giờ comfort,
  zone tụt xuống 10–12 °C ban đêm, và khi dải comfort bật lúc 6:00 thì thiếu 4–8 K.
- Phạt comfort phía lạnh: 48% xảy ra khi AHU tắt. Vòng AHU dùng nhiệt độ
  trung bình các zone, nên tắt khi trung bình đã vào dải dù vẫn còn zone lạnh;
  AHU tắt thì không có gió và không có reheat. 23% xảy ra khi boiler chậm hơn
  setpoint quá 3 K.
- Lưu ý về observation: `supply_air_temperature_sensor` chỉ báo lại setpoint,
  không phải nhiệt độ gió cấp thật (AHU không sưởi được, nên gió thật bằng
  `min(mixed, setpoint)`).

### TransferPolicy v1
- Bản đầu với Kp = 0.6/K tự dao động 16↔29 °C sau mỗi bước. Zone gần như cân
  bằng trong một bước 5 phút ở damper mở hết, nên vòng zone phải thiên về khâu I.
- Sau khi sửa (600 bước, train), v1 thắng pid_water ở 7/7 kịch bản đã thử, ví dụ
  building_train_2: fairbanks 0.144 → 0.036, phoenix 0.069 → 0.015.
- Cơ cấu phạt của v1 (2 trace 2 ngày): Fairbanks comfort 7% / energy 29% /
  carbon 64%; Phoenix 0% / 81% / 19%. Phần còn lại chủ yếu là năng lượng.
  Hai ứng viên từ biểu đồ: sưởi trước quá sớm (bắt đầu khoảng 5 giờ trước khi
  vào giờ comfort) và nước nóng ở mức max suốt ngày chỉ vì một zone.

## Độ bền (2026-12-12)

### Đã xong
- **Audit code.** Mọi hằng số ngoài `DEFAULT_CONFIG` đều thuộc một trong bốn loại:
  - sàn của simulator chung cho mọi tòa nhà (damper 10%, recirc 70%, 200 Pa);
  - giá trị mặc định khi metadata thiếu field;
  - giới hạn vật lý để phát hiện cảm biến hỏng;
  - giới hạn cho tốc độ học online.
  Không có bảng tra theo tên tòa nhà/trạm, không đọc file, không dùng seed hay
  occupancy (policy không đọc `num_occupants`). `transfer_policy_test.py` có audit
  tĩnh; kiểm tra ngược cho thấy nó bắt được tên trạm, `import os`, 17321 và
  `open()` khi cố ý cài vào.
- **NaN và giá trị biên.** `get_action` không bao giờ raise. Đã thử 24 kiểu lỗi:
  - NaN, ±inf, ±1e30, nhiễu 1e3;
  - nhiệt độ zone, setpoint, OAT, đồng hồ, cờ comfort bị hỏng;
  - observation ngắn, dài, rỗng, hoặc sai dtype.
  Mỗi kiểu thử ở bước đầu và sau 3 bước tốt, trên 3 tòa nhà. Tất cả cho action
  hợp lệ mà không cần fallback; trạng thái PI luôn hữu hạn; policy hồi phục sau
  lỗi xen kẽ trong rollout thật. Với observation sạch, return y hệt v1.
- **Tốc độ policy:** khoảng 1 ms/bước (dưới 1% thời gian mô phỏng).

### Phát hiện về kích thước tòa nhà
- `DEFAULT_RANGES` của generator là width 400–700 × height 300–500, lớn hơn cả 6
  tòa nhà shipped (318–430 × 188–301). Nếu tòa nhà held-out sinh từ dải mặc
  định, chúng sẽ lớn hơn, nên validation (cỡ train) có thể lạc quan.
  Tập ROBUST phủ cả dải này.
- Lưới mô phỏng của tòa nhà XL lớn tới khoảng 6 lần tòa nhà train; mỗi worker
  dùng khoảng 1.2 GB RAM, so với khoảng 0.6 GB ở cỡ train.

### Đang chạy
- `transfer` trên ROBUST (30 kịch bản × 8640 bước).
- Thử seed occupancy (6 kịch bản nhỏ × seed 101/202, transfer và pid_water):
  đã tạm dừng vì thiếu RAM, sẽ chạy tiếp khi các kịch bản XL xong.

## Ngân sách tính toán (quan trọng cho tune)

- Máy: 8 nhân vật lý (16 luồng), 15 GB RAM. Mỗi worker dùng khoảng 0.56 GB, nên
  quá khoảng 20 worker là hết RAM. Chạy 16 worker trên 8 nhân thì throughput
  chỉ hơn 8 worker một chút.
- Một kịch bản 8640 bước tốn khoảng 6–15 phút CPU tùy kích thước tòa nhà và policy.
- Vì vậy một trial tune trên 100 kịch bản mất khoảng 1.5–2 giờ; 60 trial mất
  khoảng 4–5 ngày (pruning có thể giảm khoảng 30–40%).
