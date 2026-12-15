# CLAUDE.md

Hướng dẫn cho Claude khi làm việc trong repo này (starter kit cuộc thi
NeurIPS 2026 Smart Buildings trên Kaggle).

## Mục tiêu

Viết **một** policy điều khiển HVAC duy nhất, **tổng quát hóa sang tòa nhà và
thời tiết chưa thấy**. Bảng xếp hạng chính thức chấm trên các tòa nhà held-out
(cùng generator, cùng dải tham số với 6 tòa nhà shipped) và các dải thời tiết
không có trong repo. Học thuộc 30 kịch bản training là vô dụng.

- Policy nằm ở `smart_buildings/baselines/transfer_policy.py` (class
  `TransferPolicy`, đã đăng ký trong `POLICY_MAP` với key `transfer`). Docstring
  của file này là **tài liệu chuẩn** về giao diện action/observation — đọc nó
  trước khi sửa.
- Giao diện: `__init__(building_meta_data, action_spec)` chạy một lần mỗi tòa
  nhà; `get_action(obs)` chạy 8640 lần, trả về
  `{"continuous_action": float32[3K+2+2V], "discrete_action": int32[K+1]}`
  (K = số AHU, V = số VAV/zone). Dựng bảng index trong `__init__`.

**Điểm** (`score_leaderboard.py`):

```
mean_reward_i = total_reward_i / 8640        mỗi kịch bản i
score         = mean_i |mean_reward_i|        trung bình đều trên 30 kịch bản
```

**Thấp hơn là tốt hơn.** Reward mỗi bước không bao giờ dương (comfort, chi phí
năng lượng, carbon đều là khoản phạt), nên điểm chính là độ lớn của tổn thất.
Không nhóm theo tòa nhà/thời tiết; bảng theo weather chỉ là chẩn đoán. Baseline
không tham gia vào metric, chỉ in ra làm thang tham chiếu.

Reward mỗi bước (`smart_control/reward/setpoint_energy_carbon_regret.py`):

```
r = (0.6 * productivity_regret - 0.2 * energy_cost_norm - 0.2 * carbon_norm) / 1.0
```

- `productivity_regret` ∈ (-∞, 0], chỉ tính khi có người (tổng occupancy = 0
  thì bằng 0) và trọng số theo occupancy từng zone.
- Năng lượng chuẩn hóa theo `max_*_rate = c × K` (điện 80 kW/AHU, gas 205 kW/AHU,
  `reward/energy_scale.py`). Đây là mẫu số, **không phải trần** — tiêu thụ vượt
  mức thì term > 1, r < -1.

## Các bẫy

1. **Action liên tục xen kẽ, không gom nhóm.** Thứ tự là
   `[temp_0, pressure_0, recirc_0, temp_1, ...]`, rồi 2 entry hệ nước, rồi các
   entry zone. **Luôn dùng `*_indices` trong metadata**: `temp_indices`,
   `pressure_indices`, `recirculation_indices`, `water_indices` (list theo thứ tự
   AHU) và `zone_action_indices` (dict `"VAV_N" -> {setpoint_name: index}`).
   Hardcode offset trông vẫn chạy nhưng lặng lẽ điều khiển sai actuator. Zone
   của mỗi AHU lấy từ `ahu_zone_assignments` (dạng `room_N` ↔ `VAV_N`).
   Observation cũng vậy: tra `observation_field_names`, đừng giả định offset.
2. **0 là giữa dải, không phải tắt.** Action liên tục chuẩn hóa về `[-1, 1]`;
   0 là điểm giữa (damper mở nửa, van nửa). Ghi mọi slot quan tâm, kể cả slot
   muốn để "nghỉ" (thường là -1). Tắt thiết bị là discrete = 0.
3. **AHU chỉ làm mát; mọi nhiệt sưởi đến từ reheat VAV** (cấp bởi vòng nước
   nóng / boiler). `supply_air = min(mixed_air, setpoint)` khi AHU chạy, với
   `mixed = r*return + (1-r)*outside`. Setpoint thấp nhất 285 K, `r ≤ 0.7`, nên
   khi ngoài trời < khoảng -6.8 °C thì action nhiệt độ cấp khí **vô tác dụng**
   (~31% số giờ ở Fairbanks). Trời lạnh: đòn bẩy thật là nhiệt độ nước cấp và
   van reheat. Trời nóng: nhiệt độ cấp khí là đòn bẩy mạnh. Không khí thải ra
   zone từ reheat bị chặn ở 35 °C (308.15 K).
4. **Mức sàn thông gió do simulator áp đặt.** AHU đang chạy giữ static pressure
   tối thiểu 200 Pa; recirculation tối đa 70%; damper VAV tối thiểu 10% khi AHU
   chạy. Ra lệnh dưới sàn không lỗi, chỉ bị kẹp về sàn (và observation báo lại vị
   trí thực tế, không phải lệnh). "Đóng hết" không phải chiến lược tiết kiệm.
5. **Phạt comfort tăng bậc hai khi lệch quá 5 K.** Với độ lệch `d` ra ngoài dải
   comfort: `d ≤ 5 K` → shortfall = d/5 (tuyến tính, 1 K đã mất 20%);
   `d > 5 K` → shortfall = 1 + ((d-5)/5)² (**không chặn trên**, productivity âm).
   Một zone bị bỏ mặc có thể chi phối cả episode → điều khiển theo zone tệ nhất,
   không chỉ trung bình. Dải comfort nới rộng ngoài giờ comfort (eco window).
6. **Không có nhãn thời tiết, tháng, trạm hay id tòa nhà** trong observation.
   Khí hậu phải suy ra từ `outside_air_temperature_sensor`, trạng thái tòa nhà
   và giờ trong ngày.
7. **Đừng so sánh return ở số bước khác nhau.** Episode ngắn ít âm hơn → policy
   yếu trông tốt hơn. `score_leaderboard.py` từ chối chấm nếu không phải 8640
   bước (trừ khi `--baselines self`).

## LUẬT CẤM (vi phạm = bị loại)

- **Không hardcode bất cứ thứ gì về tòa nhà, thời tiết hay seed cụ thể**: không
  bảng tra theo tên tòa nhà/trạm, không tham số tinh chỉnh riêng cho
  `building_train_*` hay `<station>_<n>`, không nhận dạng tòa nhà qua kích thước
  observation, layout hay floor plan để tra tham số đã học thuộc.
- **Không đối chiếu thời tiết với dữ liệu lịch sử để đoán ngày/trạm** (ví dụ khớp
  chuỗi nhiệt độ ngoài trời với file trong `smart_buildings/weather/` hay dữ liệu
  khí tượng 2023 để biết tương lai).
- **Không lợi dụng seed occupancy mặc định** (`RandomizedArrivalDepartureOccupancy`
  dùng `seed=17321` mặc định) hay bất kỳ seed nào khác (vd.
  `StochasticConvectionSimulator.seed`) để dự đoán chuỗi ngẫu nhiên.
- **Policy chỉ được dùng `building_meta_data` và `obs`.** Không đọc
  `config.gin`/`config.yaml`, file weather, không chọc vào `env` hay
  simulator nội bộ, không đọc file nào khác trong repo lúc chạy. Trọng số học
  offline được phép, miễn là học tổng quát (không phải tra cứu theo kịch bản).
- Đánh giá khả năng tổng quát bằng tòa nhà sinh mới (`run_floor_generator.py`
  với seed khác) và chia train/val theo trạm thời tiết, không chỉ trên 30 kịch
  bản shipped.

## Ràng buộc nộp bài

- Notebook Kaggle **không có internet**: không `pip install`, không tải model/dữ
  liệu lúc chạy. Chỉ dùng package có sẵn trong image Kaggle (các version được
  pin trong `pyproject.toml` theo `gcr.io/kaggle-images/python`). Mọi trọng số
  phải được đính kèm sẵn. Không cần torch cho repo này.
- **Tổng thời gian chạy tối đa 9 giờ** cho toàn bộ đánh giá (nhiều kịch bản ×
  8640 bước). `get_action` phải nhanh; việc nặng làm trong `__init__`. Theo dõi
  `seconds_per_step` trong `summary.json`. Lưu ý tòa nhà held-out có thể có
  nhiều AHU/zone hơn bộ shipped.
- Nộp bằng `submission.ipynb` (sinh từ `transfer_policy.py` bởi
  `submission/build_notebook.py`, **không sửa tay**; xem `submission/README.md`).
  Server là `kaggle_evaluation.smart_buildings_inference_server`: lớp con của
  `Policy`, `SmartBuildingsInferenceServer(cls).run(...)`. Gateway chạy từng kịch
  bản tuần tự, loại **cả bài nộp** nếu một action NaN/inf/ngoài
  dải; timeout 15 phút cho lượt đầu (dựng policy), 60 s mỗi lượt sau. Tập ẩn
  (tab Overview) là 6 tòa nhà × 5 trạm = 30 kịch bản; public leaderboard dùng
  khoảng 33%, xếp hạng cuối dùng 67% còn lại. Tối đa 5 lần nộp/ngày, chọn 2 bài cuối.
- Track paper: `paper/` (xem `paper/README.md`), template chính thức trong
  `paper/template/`, nộp trên OpenReview, hạn 15/1/2027.
  `kaggle_data/` = dữ liệu cuộc thi tải về (giống repo trừ CRLF; bản
  `transfer_policy.py` trong đó là stub gốc, đừng import nhầm).

## Lệnh

Môi trường: Python ≥ 3.12, venv ở `.venv/` (Windows: `.venv\Scripts\Activate.ps1`).

```bash
pip install -e .            # hoặc: pip install -e ".[dev]" để có pytest

# Xem một kịch bản: action/observation spec, metadata, rollout ngắn
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1

# Đánh giá trên một kịch bản (episode đầy đủ 30 ngày = 8640 bước)
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1

# Smoke test 1 ngày (KHÔNG so được với baseline)
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1 --steps 288

# Cả 30 kịch bản, ghi vào thư mục riêng
python -m smart_buildings.evaluate --policies transfer --results-dir results/my_run

# Baselines: bang_bang, fixed_setpoint, pid, pid_water (+ all_off tham khảo)
python -m smart_buildings.evaluate --policies pid_water bang_bang
```

Chấm điểm:

```bash
python score_leaderboard.py results/my_run --policy transfer --expect 30
python score_leaderboard.py results/my_run --policy transfer --baselines self
```

Mặc định `evaluate` ghi vào `smart_buildings/results/<building>/<weather>/<policy>/summary.json`
(+ chart, time series); truyền đúng thư mục đó cho `score_leaderboard.py`.

Sinh thêm dữ liệu:

```bash
python -m smart_buildings.run_floor_generator --start-seed 500 --count 10
python -m smart_buildings.run_scenario_generator \
    --buildings building_0500 building_0501 --weathers fairbanks_1 phoenix_6
python -m smart_buildings.run_scenario_generator            # dựng lại 30 cặp shipped
```

Thử nghiệm song song (xem `experiments/README.md`):

```bash
.venv/Scripts/python experiments/run_parallel.py --policies transfer --set train \
    --out experiments/results/transfer_train.csv
.venv/Scripts/python experiments/summarize.py \
    experiments/baselines/train_baselines_8640.csv experiments/results/transfer_train.csv --steps 8640
```

- Mốc baseline: `experiments/baselines/train_baselines_8640.csv` (chạy lại; 
  `baseline_returns.json` đã lỗi thời, issue #12).
- `--set tune` = tập TUNE (`experiments/tune/`, 20 tòa nhà × 5 trạm), là nơi
  duy nhất được tối ưu tham số: `experiments/tune.py` (Optuna, checkpoint).
  Hằng số policy nằm trong `DEFAULT_CONFIG` ở `transfer_policy.py`.
- `--set robust` = tập ROBUST (`experiments/robust/`, 30 tòa nhà đủ cỡ kể
  cả lớn hơn default của generator × thời tiết chưa dùng kể cả Minneapolis).
  Dùng để kiểm tra độ bền, không tune. `--occupancy-seeds` đổi seed occupancy.
- `--set val` = tập VALIDATION trong `experiments/validation/` (12 tòa nhà mới
  × strip chưa dùng của 5 trạm). **Không bao giờ tune trên tập này**, chỉ dùng
  để so sánh ứng viên đã hoàn chỉnh.

Kiểm tra / test:

```bash
python check_scales.py                       # mẫu số reward = c × K ở mọi kịch bản
python -m pytest smart_buildings             # các file *_test.py
python -m pytest smart_buildings/baselines/transfer_policy_test.py -q   # layout action của policy
```

Nộp bài (sau mỗi lần sửa policy):

```bash
.venv/Scripts/python submission/build_notebook.py    # sinh lại submission.ipynb
.venv/Scripts/python submission/build_notebook.py --variant all   # submission_v5a.ipynb (experiments/variants.py NOTEBOOKS)
.venv/Scripts/python submission/run_local.py         # chạy notebook qua gateway thật, 288 bước
.venv/Scripts/python submission/run_local.py --notebook submission_v5a.ipynb
.venv/Scripts/python submission/make_test_data.py --out <dir> <scenario dirs...>   # thêm kịch bản để thử
```

## Policy hiện tại (TransferPolicy v5)

Rule-based, chỉ dùng metadata + observation: PI riêng từng zone (reheat rồi
damper khi sưởi, damper khi làm mát), AHU chạy theo nhu cầu, nhiệt độ gió cấp
theo zone nóng nhất, áp suất tĩnh trim & respond, economizer, nước nóng theo
nhu cầu reheat lớn nhất, setback ngoài giờ và sưởi/làm mát trước với tốc độ học
online.

Các phiên bản. Mỗi bản đóng băng một file và có key riêng trong `POLICY_MAP`;
`transfer_policy.py` hiện chính là v5.

| bản | file / key | nội dung |
|---|---|---|
| v1 | `transfer_policy_v1.py` / `transfer_v1` | controller gốc |
| v2 | `transfer_policy_v2.py` / `transfer_v2` | xem bên dưới |
| v4 | `transfer_policy_v4.py` / `transfer_v4` | v3a + v3b + 4 thay đổi mới |
| v5 | `transfer_policy_v5.py` / `transfer_v5` | v4 + v3c + setback sâu hơn khi tòa nhà trống |

**v2** (13/12/2026), 4 thay đổi chọn từ mô hình plant và trace v1:
- trần damper sưởi theo áp suất (`HEAT_FLOW_FRAC`);
- chỉ damper làm mát mới yêu cầu tăng áp suất;
- cho tòa nhà trống trôi thêm (`ECO_FLOAT_*_K`), chặn theo tốc độ phục hồi đã học
  (`RECOVER_FRAC`) và `num_occupants`;
- gió cấp lạnh hơn khi làm mát.

**v3** (13/12/2026): ba notebook, mỗi cái là v2 cộng một hướng. Các file
`submission_v3{a,b,c}.ipynb` giữ nguyên như đã nộp. Điểm public Kaggle:

| notebook | thay đổi | Kaggle public | so với v2 |
|---|---|---|---|
| v2 | | 0.01650 | |
| v3a | `HEAT_I_RESET` + `HEAT_BOOST_RATE`: vòng zone ổn định | 0.01505 | −8,8% |
| v3b | `BAND_AIM_COOL` 0.15: đích làm mát sát mép trên | **0.01446** | **−12,4%** |
| v3c | `HW_T_MIN` + `HW_DP_COIL`: nước nóng | 0.01616 | −2,1% |
| v4 | v3a + v3b + 4 thay đổi (bên dưới) | 0.01303 | −21,0% |
| v4c | v4 + v3c | 0.01256 | −23,9% |
| v5 | v4c + setback sâu hơn (bên dưới) | 0.01242 | −24,7% |
| v5a | v5 bỏ float làm mát | **0.01239** | **−24,9%** |

**Bản final (15/12/2026): v5a** (`submission_v5a.ipynb`, 0.01239), dùng cho báo cáo và thuyết
trình. So với v4c: v5a −1,35%, v5 −1,1%. Float làm mát (v5 so với v5a) +0,24% trên Kaggle, tức
không có ích trên tập ẩn dù lợi ở train (−0,8%).

**v4** (14/12/2026) = v3a + v3b, cộng 4 thay đổi mới. v3c vẫn tắt.
- **`BAND_AIM_HEAT` 0.15**: đích sưởi sát mép dưới của dải.
- **`PRE_RATE_ALPHA` 0.5**: tốc độ sưởi/làm mát trước học riêng cho từng zone, từ lần
  hồi phục gần nhất của zone đó.
  - Trước đây dùng một tốc độ chung của tòa nhà, khoảng 3 K/h, trong khi một zone hồi
    phục khoảng 10 K/h. Vì vậy sưởi trước bắt đầu từ khoảng 22 giờ.
  - Sau cuối tuần hoặc ngày nghỉ (`PRE_SHORT_H`) vẫn dùng tốc độ chung của tòa nhà.
- **Chốt zone thiếu sưởi** (`SHORT_HOLD_H` 26, `SHORT_AFTER_H` 4, `SHORT_FRAC` 0.25).
  - Một zone thiếu sưởi khi sưởi hết cỡ mà vẫn dưới dải, từ 4 giờ sau đầu giờ comfort
    trở đi.
  - Zone đó quay lại đích 0.35 và tốc độ chung của tòa nhà trong 26 giờ comfort.
  - Khi ít nhất 25% số zone thiếu sưởi thì chốt cả tòa nhà.
- **`HOLIDAY_WAIT_H` 1**: đã vào giờ comfort 1 giờ mà chưa ai đến thì coi là ngày nghỉ và
  chạy như eco. Lịch không biết ngày lễ, nhưng ngày lễ thì không ai đến.

**v5** (14/12/2026) = v4c (v4 + v3c), cộng setback sâu hơn khi tòa nhà trống:
- **`RECOVER_FRAC` 0.75** (từ 0.5): zone được trôi tới mức tốc độ hồi phục đã học kéo về kịp
  trong 75% thời gian sưởi/làm mát trước tối đa. Phần lớn mức lợi đến từ key này: ở trời lạnh,
  cận theo tốc độ hồi phục mới là cận đang chặn.
- **`ECO_FLOAT_HEAT_K` 5 và `ECO_FLOAT_COOL_K` 5** (từ 3): trôi quá mép eco tối đa 5 K.
- 1 tuần so với v4c: train −3,35%, thắng 29 / thua 0; TUNE +0,01%. Thua duy nhất ở tòa nhà
  thiếu công suất (TUNE building_2000/fairbanks_1, +1,0%).
- Đủ 8640 bước so với v4c:
  - bt5/phoenix_1 −3,8%; bt2/fairbanks_2 −3,6%; bt8/denver_6 −2,4%; bt1/fairbanks_1 −1,0%;
  - TUNE building_2000/fairbanks_1 +0,3%.
- Đã sàng lọc và để tắt, mã vẫn giữ:
  - sưởi theo chu kỳ khi setback (`NIGHT_CYCLE_K`, `NIGHT_CYCLE_COOL`): mỗi lần nạp làm khí
    zone nóng vọt, nên tốn thêm nhiệt nhiều hơn phần gió ngoài tiết kiệm được;
  - giữ gió cấp khi có zone reheat (`SAT_MIXED_START`): lợi khi đứng riêng, nhưng xung đột với
    float làm mát ở bt1/phoenix_5 (+7%);
  - đích 0.10 sát mép dải (`BAND_AIM_HEAT`, `BAND_AIM_COOL`): mất comfort ở TUNE.
- Chi tiết: `experiments/NOTES.md`, mục v5.

`experiments/variants.py`:
- Mọi biến thể ghim tất cả công tắc v3/v4/v5 (gốc `_V2`, kể cả `RECOVER_FRAC` và
  `ECO_FLOAT_*_K` của v2), nên giữ nguyên nghĩa khi mặc định thay đổi.
- `V2` trùng v2; `V3AB` là v3a + v3b; `V4` trùng v4; `V4_V3C` là v4c; `V4_NO*` bỏ từng
  thay đổi; `V5` bằng đúng mặc định; `V5A` là v5 bỏ float làm mát. Các ứng viên đã sàng
  lọc có tên `V4_*` và `V5_*`.
- Test: `test_defaults_act_exactly_like_frozen_v5`,
  `test_v4_variant_acts_exactly_like_frozen_v4`, `test_v2_variant_acts_exactly_like_frozen_v2`,
  `test_v5_variant_is_the_defaults`.

**Notebook nộp:**
- `submission.ipynb` = v5.
- `submission_v5a.ipynb` = v5 với `ECO_FLOAT_COOL_K` 3 (khác đúng 1 key): **bản final**
  (0.01239). v5 được 0.01242.
- Các notebook đã có điểm giữ nguyên như lúc nộp:
  - `submission_v4.ipynb` = v4 (0.01303);
  - `submission_v4c.ipynb` = v4 + v3c (0.01256);
  - `submission_v3{a,b,c}.ipynb`.
- `submission_v3ab.ipynb` (đối chứng v3a + v3b, chưa nộp) cũng giữ nguyên.
- Các notebook này không còn trong `NOTEBOOKS`, nên không bị sinh lại theo mã mới.

**Đo (xem `experiments/NOTES.md`, mục v4):**

| | train 30, 1 tuần | TUNE 10, 1 tuần |
|---|---|---|
| v4 so với v2 | −33% | −4,5% |
| v4 so với v3a + v3b | −6,9%, thắng 27 / thua 2, tệ nhất +0,6% | −0,7% |

- Đủ 8640 bước, so với v3a + v3b:
  - bt1/fairbanks_1 −5,7%;
  - bt5/phoenix_1 −17,8%;
  - bt8/denver_6 −6,1%;
  - TUNE building_2000/fairbanks_1 (tòa nhà thiếu công suất) +1,1%: rủi ro đã biết; với
    v4c (v4 + v3c) thì −0,2%.
- Train xếp v3a trên v3b, ngược với Kaggle. Lý do: tòa nhà train có nhiều zone dao động
  hơn tập ẩn. Vì vậy chọn thay đổi trên cả TUNE lẫn train.
- Hiệu chỉnh theo điểm Kaggle: thay đổi trên Kaggle ≈ w × train + (1 − w) × TUNE (xem
  NOTES, mục v5).
  - Thay đổi về comfort/dao động: w ≈ 0,4–0,6 (v3a 0,39, v3b 0,63, v4 0,58).
  - Thay đổi tiết kiệm năng lượng sưởi: w ≈ 1,1 (v3c so với v2, v4c so với v4). Kaggle lấy
    ít nhất bằng mức train. TUNE đánh giá thấp, vì kịch bản lạnh của nó thiếu công suất.

Những điều đã học được về plant:

- Zone phản ứng rất nhanh (gần cân bằng trong 1 bước 5 phút ở damper mở hết):
  gain P lớn gây dao động sưởi/làm mát xen kẽ. Giữ vòng zone thiên về I.
- Phản hồi của zone đến trễ thêm một bước: lệnh ở bước t chỉ thấy rõ ở bước t+2. Vì vậy
  loop gain cao (trần sưởi 1.0 của v2 ở zone nhỏ) cho dao động chu kỳ khoảng 5 bước.
- Anti-windup của `_PI` đóng băng tích phân khi đầu ra kẹp ở 0. Tích phân sưởi bị "đỗ" lại
  khi zone quá nóng; v3a (`HEAT_I_RESET`) xóa nó.
- Observation trộn giá trị chuẩn hóa (nhiệt độ zone, damper, reheat) và thô
  (setpoint zone, mọi field AHU kể cả OAT, nhiệt độ nước). Giải mã nhiệt độ theo
  giá trị (> 100 là kelvin thô). `supply_air_temperature_sensor` chỉ báo lại
  setpoint, không phải nhiệt độ thật.
- `comfort_mode_soon` chỉ nhìn trước 60 phút; thời gian sưởi trước tính từ lịch
  trong metadata + giờ/thứ trong observation (`dow` Thứ Hai = 0).
- Coil reheat: nước mỗi box khoảng 561 W/K (Kv 0.108, 20 bar, không có header
  resistance). Gió ra giữ ở trần 35 °C tới khoảng nửa lưu lượng thiết kế, kể cả khi
  khí trộn 0 °C. Quá mức đó, thêm gió lại giảm nhiệt vào zone (ở 2000 Pa và damper 1.0
  thì gần bằng 0). Lưu lượng = damper × max × √(P/2000).
- Comfort chỉ chấm khi có người: người có mặt ngày làm việc 6–19 giờ, observation có
  `num_occupants`. Đây là số người thô cả khi chạy local lẫn trên Kaggle, vì gateway cố ý
  giữ lỗi đánh máy `_occupancy_normalization_constant`.
- Ngày lễ Mỹ: `is_work_day` loại ngày lễ nên không ai đến, nhưng lịch setpoint không biết
  ngày lễ, nên `comfort_mode_now` vẫn True.
- Kết cấu có quán tính nhiệt:
  - Sau cuối tuần, zone hồi phục chậm hơn (Fairbanks: trung vị 8,3 so với 11,7 K/h).
  - Ở tòa nhà thiếu công suất giữa mùa đông, sưởi trước dài cũng sưởi ấm kết cấu cho cả
    ngày. Khi đó sưởi muộn hoặc đích sưởi thấp làm tăng phạt comfort suốt ngày; đây là lý
    do v4 có chốt zone thiếu sưởi.
- Giá điện theo giờ gần như triệt tiêu trong reward (chuẩn hóa từng bước theo chi phí
  tối đa cùng giá), nên dịch tải theo giờ không có lợi.
- `get_action` không bao giờ raise. Field không hữu hạn được thay bằng giá trị
  tốt gần nhất. Nhiệt độ, setpoint và OAT ngoài dải vật lý bị coi là cảm biến
  hỏng. Đồng hồ hỏng được tự tăng 5 phút. Observation sai độ dài được pad
  hoặc cắt. Nếu vẫn có exception thì policy lặp lại action tốt gần nhất.
  Bộ đếm: `n_bad_obs`, `n_fallback`. Với observation sạch, hành vi y hệt.
- `transfer_policy_test.py` có audit tĩnh: chặn chuỗi hoặc tên gắn với trạm,
  tòa nhà, seed, chặn đọc file, và chỉ cho import math/re/warnings/typing/numpy.
  Thêm import mới thì phải cập nhật `ALLOWED_IMPORTS` có chủ đích.

## Cấu trúc thư mục

```
CLAUDE.md, README.md
submission.ipynb            # bài nộp Kaggle (SINH TỰ ĐỘNG, xem submission/)
submission/                 # build_notebook.py, run_local.py, make_test_data.py, README.md
paper/                      # bản nháp paper: report.tex, make_figures.py (sinh hình/bảng/số), template/
kaggle_data/                # dữ liệu cuộc thi tải về: kaggle_evaluation/ + smart_buildings/
score_leaderboard.py        # tính điểm leaderboard từ cây results
baseline_returns.json       # total_reward của 4 baseline trên 30 kịch bản, 8640 bước
check_scales.py             # kiểm tra mẫu số năng lượng của reward
pyproject.toml, uv.lock, Dockerfile, environment.yml
experiments/                # run_parallel.py, summarize.py, make_validation_set.py,
                            # baselines/ (mốc), validation/ (KHÔNG tune), results/ (gitignore)
smart_buildings/
  baselines/
    transfer_policy.py      # ← POLICY CỦA BẠN (docstring = hợp đồng giao diện); hiện là v5
    transfer_policy_v{1,2,4,5}.py  # bản đóng băng (POLICY_MAP transfer_v1/_v2/_v4/_v5), đừng sửa
    bang_bang.py, fixed_setpoint.py, pid.py, pid_plus.py (pid_water), all_off.py
  evaluate.py               # load env, tạo building_meta_data, rollout, POLICY_MAP
  run_environment.py        # xem spec/metadata một kịch bản
  run_floor_generator.py    # sinh tòa nhà mới (YAML + PDF)
  run_scenario_generator.py # tòa nhà × thời tiết → config.gin
  training_set.yaml         # định nghĩa 30 cặp kịch bản
  buildings/                # 6 tòa nhà shipped (building_train_{1,2,4,5,7,8})
  weather/                  # dải thời tiết <station>_<n>; minneapolis không dùng
  training_scenarios/<building>/<weather>/config.gin
  smart_control/
    environment/            # Environment, HybridActionEnvironment
    simulator/              # air_handler, vav, boiler, hot_water_system, occupancy, schedule...
    reward/                 # setpoint_energy_carbon_regret.py, energy_scale.py, cost điện/gas
    models/, proto/, utils/
```

## Quy ước khi làm việc

- Chỉ sửa policy (và thêm file hỗ trợ cho nó) trừ khi được yêu cầu khác; không
  sửa simulator, reward, `evaluate.py` hay `score_leaderboard.py` để "cải thiện
  điểm" — server Kaggle dùng bản gốc.
- Thêm policy mới → đăng ký trong `POLICY_MAP` ở `evaluate.py`.
- Trước khi kết luận một thay đổi tốt hơn: chạy đủ 8640 bước trên cả 30 kịch bản
  và lý tưởng là thêm các tòa nhà sinh mới; báo cả điểm và kịch bản tệ nhất.
