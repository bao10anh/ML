# experiments/

Công cụ chạy thử nghiệm song song và đo khả năng chuyển giao. Mọi lệnh chạy từ
gốc repo bằng `.venv/Scripts/python` (đường dẫn trong `config.gin` tương đối với
gốc repo).

| File | Việc |
|---|---|
| `run_parallel.py` | Chạy policy × kịch bản trên mọi CPU (multiprocessing), mỗi lần chạy một dòng CSV. Quỹ đạo giống hệt `evaluate.py` (đã kiểm: cùng total_reward). Bỏ qua các cặp đã có trong CSV, nên chạy lại để resume. |
| `summarize.py` | Bảng điểm policy × trạm thời tiết, tách comfort/energy/carbon, kịch bản và zone tệ nhất, thời gian chạy. Tách riêng train và val. |
| `make_validation_set.py` | Sinh tập VALIDATION (12 tòa nhà × 5 trạm = 60 kịch bản), và cũng sinh tập TUNE (`--name tune`) và ROBUST (`--name robust`). Từ chối seed đã có ở tập khác hoặc ở tòa nhà shipped. |
| `tune.py` | Tune `DEFAULT_CONFIG` của TransferPolicy bằng Optuna (CMA-ES/TPE) trên tập TUNE, mục tiêu `mean + λ·std`, checkpoint SQLite + cache từng lần chạy, kiểm tra validation định kỳ (chỉ ghi log). |
| `trace_policy.py` | Chạy policy và lưu log từng bước (zone, AHU, nước nóng, năng lượng, action) ra `.npz` để chẩn đoán. |
| `analyze_traces.py` | Đọc trace: comfort/energy/carbon theo trạm, zone và giờ vi phạm, giờ setback, nguyên nhân thiếu sưởi/làm mát, biểu đồ kịch bản tệ nhất. |
| `baselines/train_baselines_8640.csv` | Mốc: 4 baseline chạy lại trên 30 kịch bản train, 8640 bước (thay cho `baseline_returns.json` đã lỗi thời). |
| `tune/` | Tập TUNE: 20 tòa nhà seed 2000–2023 × 5 trạm (strip của train) = 100 kịch bản. `scenarios/` bị gitignore, dựng lại bằng `make_validation_set.py --name tune --start-seed 2000 --count 20 --strips train`. |
| `tuning/` | Kết quả tune: `<study>_runs.csv` (cache), `<study>_val_log.csv`, `<study>_best.json`; file `.db` bị gitignore. |
| `validation/` | Tòa nhà (YAML) và manifest của tập validation. Thư mục `scenarios/` (237 MB) bị gitignore: dựng lại bằng `make_validation_set.py` sau khi clone. |
| `robust/` | Tập ROBUST (kiểm tra độ bền, KHÔNG tune): 30 tòa nhà seed 5000–5035 với 4 nhóm kích thước (small < train < default của generator < xl), mỗi tòa nhà một strip chưa train nào dùng (strip held-out của 5 trạm + Minneapolis), mỗi trạm 5 kịch bản. `scenarios/` bị gitignore; dựng lại bằng lệnh trong docstring của `make_validation_set.py`. |
| `traces/` | Trace `.npz` (gitignore). |
| `results/` | Cây `summary.json` cho `score_leaderboard.py` (bị gitignore). |

## Cột CSV

`score = |total_reward| / steps` (metric leaderboard cho một kịch bản, thấp hơn
là tốt hơn) `= comfort_loss + energy_loss + carbon_loss` (đã nhân trọng số
0.6/0.2/0.2). `worst_zone` là zone gây mất comfort nhiều nhất;
`worst_zone_loss` là phần đóng góp của nó vào score, `worst_zone_max_dev_k` là
độ lệch lớn nhất ra ngoài dải khi có người, `worst_zone_occupied_hours_out` là
số giờ có người mà zone nằm ngoài dải. `wall_seconds` là thời gian của cả lần
chạy (load env + rollout) khi chạy song song với các worker khác.

Các cột chỉ có ở CSV mới (file cũ giữ nguyên header của nó):
`occupancy_seed` (rỗng = seed của kịch bản, tức mặc định 17321),
`cpu_seconds` (thời gian CPU của process, ít bị ảnh hưởng bởi tranh chấp hơn
wall time), `init_seconds` (thời gian `__init__` của policy),
`policy_seconds` (tổng thời gian `get_action`) và `policy_ms_max` (bước
`get_action` chậm nhất).

`run_parallel.py --occupancy-seeds 17321 101 202` chạy mỗi kịch bản một lần
cho mỗi seed của mô hình occupancy (`RandomizedArrivalDepartureOccupancy`).
Đây là cách kiểm tra policy có phụ thuộc vào chuỗi occupancy cụ thể hay không;
policy không bao giờ được biết seed.

## Lệnh

```bash
# Policy của bạn trên 30 kịch bản train
.venv/Scripts/python experiments/run_parallel.py --policies transfer --set train \
    --out experiments/results/transfer_train.csv --results-dir experiments/results/train

# So với mốc baseline
.venv/Scripts/python experiments/summarize.py \
    experiments/baselines/train_baselines_8640.csv experiments/results/transfer_train.csv --steps 8640

# Chỉ chọn vài kịch bản (glob 'building/weather', tên tòa nhà hoặc tên strip)
.venv/Scripts/python experiments/run_parallel.py --policies transfer \
    --scenarios "building_train_1/*" "*/fairbanks_*" --steps 288 --out /tmp/smoke.csv

# Policy chưa đăng ký trong POLICY_MAP
.venv/Scripts/python experiments/run_parallel.py --policies mypkg.mod:MyPolicy ...

# Trace + chẩn đoán + biểu đồ 3 kịch bản tệ nhất
.venv/Scripts/python experiments/trace_policy.py --policy pid_water --set train \
    --out-dir experiments/traces/pid_water
.venv/Scripts/python experiments/analyze_traces.py experiments/traces/pid_water \
    --plots experiments/plots --report experiments/plots/pid_water_analysis.txt

# Chấm bằng script chính thức (mốc lấy từ cùng cây kết quả)
python score_leaderboard.py experiments/results/train --policy transfer --baselines self
```

## Tập VALIDATION: KHÔNG BAO GIỜ TUNE TRÊN TẬP NÀY

- 12 tòa nhà mới từ generator chính thức, seed 1000–1017 (bỏ 6 seed có zone
  < 20 m²), kích thước mặt bằng thu hẹp về dải của 6 tòa nhà train (rộng
  318–430, cao 188–301); các tham số khác và vật liệu lấy y như
  `run_floor_generator`.
- Mỗi tòa nhà ghép với 1 strip của mỗi trạm (fairbanks, denver, atlanta,
  phoenix, singapore). Chỉ dùng các strip mà `training_set.yaml` không dùng
  (2 strip mỗi trạm), nên thời tiết cũng chưa thấy.
- Chỉ dùng để so sánh các ứng viên đã hoàn chỉnh. Mọi lựa chọn tham số,
  ngưỡng, gain phải làm trên train (hoặc tòa nhà sinh thêm với seed khác).
- Dựng lại: `.venv/Scripts/python experiments/make_validation_set.py`
  (deterministic). Trên Windows, script sửa các dòng đường dẫn trong
  `config.gin` thành `/`, vì generator ghi `\` và gin đọc `\v`, `\b` thành
  ký tự escape.

## Tune (Optuna)

Cài một lần (chỉ cho phát triển, policy nộp bài không cần):
`.venv/Scripts/python -m pip install optuna cmaes`

```bash
.venv/Scripts/python experiments/tune.py --study v1_cma --trials 60          # chạy
.venv/Scripts/python experiments/tune.py --study v1_cma --trials 60          # chạy tiếp sau Ctrl-C
.venv/Scripts/python experiments/tune.py --study t --smoke --trials 3 --workers 2   # thử nhanh
```

- Mục tiêu `J = mean(score) + λ·std(score)` trên tập TUNE, đúng 8640 bước
  (`--lambda-std`, mặc định 0.5). Trial 0 là `DEFAULT_CONFIG` hiện tại.
- Mỗi trial chạy theo `--chunks` đợt, đợt nào cũng trộn đủ các trạm; `MedianPruner`
  dừng sớm trial rõ ràng tệ. Các episode vẫn luôn chạy đủ 8640 bước.
- Mỗi `--val-every` trial hoàn tất: chạy config tốt nhất (chọn trên TUNE) trên
  validation, ghi `<study>_val_log.csv`. Không có gì đọc lại log này để chọn
  tham số.
- Script từ chối chạy nếu tập TUNE và validation có tòa nhà chung.
- Chi phí: mỗi trial gồm 100 kịch bản 8640 bước, tức khoảng 100 × (6–10 phút
  CPU), nên mất 1.5–2 giờ trên 8 nhân. Xem cảnh báo trong NOTES.md về ngân sách.
