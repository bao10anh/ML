# Nộp bài lên Kaggle

`submission.ipynb` (ở gốc repo) là notebook nộp bài. Nó **được sinh tự động** từ
`smart_buildings/baselines/transfer_policy.py`; đừng sửa tay.

| file | việc |
|---|---|
| `build_notebook.py` | sinh `submission.ipynb`; `--check` báo lỗi nếu notebook cũ hơn policy |
| `run_local.py` | chạy notebook trong kernel thật, như Kaggle, qua gateway + relay gRPC thật |
| `make_test_data.py` | tạo bản sao dữ liệu cuộc thi với `evaluation_scenarios` tự chọn (vd. tòa nhà ROBUST) |

Notebook gồm 4 cell code:

1. tìm dữ liệu cuộc thi (`/kaggle/input/...`, hoặc `kaggle_data/` khi chạy local) và
   import `kaggle_evaluation.smart_buildings_inference_server`;
2. toàn bộ `TransferPolicy`, chép nguyên văn (có dòng `sha256` để đối chiếu);
3. `SubmissionPolicy(sbis.Policy)`: đúng interface `__init__(building_meta_data,
   action_spec)` / `get_action(obs)`, bọc `TransferPolicy` với một lớp chặn cuối:
   ép shape và dtype (float32/int32), thay NaN/inf bằng giá trị tốt gần nhất, clip
   vào action space. Gateway loại cả bài nộp chỉ vì **một** action sai. Nếu
   `TransferPolicy` không dựng được cho một tòa nhà, lớp này giữ action mặc định
   thay vì làm hỏng bài nộp;
4. `SmartBuildingsInferenceServer(SubmissionPolicy).run(...)`: khi rerun thì serve
   các kịch bản ẩn; khi chạy thường thì chạy gateway local `LOCAL_TEST_STEPS` bước
   (mặc định 288 = 1 ngày; 0 = cả episode).

Không cần internet và không cần package ngoài image Kaggle. Policy chỉ dùng
`math/re/warnings/typing/numpy`; server dùng `kaggle_evaluation` trong dữ liệu
cuộc thi.

## Sau mỗi lần sửa policy

```bash
.venv/Scripts/python submission/build_notebook.py
.venv/Scripts/python -m pytest smart_buildings/baselines/transfer_policy_test.py -q
.venv/Scripts/python submission/run_local.py                 # 288 bước, ~1 phút
```

`test_submission_notebook_matches_policy` fail nếu quên build lại.

## Notebook biến thể

```bash
.venv/Scripts/python submission/build_notebook.py --variant all      # submission_v5a.ipynb
.venv/Scripts/python submission/run_local.py --notebook submission_v5a.ipynb
```

- **`submission.ipynb` là v5.**
  - Cell policy là `transfer_policy.py` chép nguyên văn, với `DEFAULT_CONFIG` của v5.
  - v5 = v4c (v4 + v3c nước nóng) cộng setback sâu hơn khi tòa nhà trống (`RECOVER_FRAC`
    0.75, `ECO_FLOAT_HEAT_K` 5, `ECO_FLOAT_COOL_K` 5).
  - `test_defaults_act_exactly_like_frozen_v5` so action từng bước với bản đóng băng
    `transfer_policy_v5.py`.
- **`submission_<tên>.ipynb` = cùng cell policy + một cell `variant`.**
  - Cell đó ghi đè đúng những key mà biến thể khác mặc định, trước khi policy được dựng.
  - Hai notebook chỉ khác nhau ở các key đó, nên chênh lệch điểm trên Kaggle là của
    riêng chúng.
- Hiện có một biến thể: **`submission_v5a.ipynb`** = v5 với `ECO_FLOAT_COOL_K` 3 (khác
  v5 đúng 1 key), tức v4c cộng setback sưởi sâu hơn.
  - Nộp cùng v5 để tách phần đóng góp của setback làm mát.
  - **Kaggle public: v5a 0.01239 (bản final), v5 0.01242.**
  - Đo local 1 tuần so với v4c: v5 train −3,35%, TUNE +0,01%; v5a train −2,57%, TUNE
    +0,22%.
- **Các notebook đã nộp, giữ nguyên như lúc nộp** (không còn trong `NOTEBOOKS`, nên không
  được build lại theo mã mới). Điểm public:
  - `submission_v4c.ipynb` (v4 + v3c): 0.01256;
  - `submission_v4.ipynb` (v4): 0.01303;
  - `submission_v3{a,b,c}.ipynb` (ba notebook v3, nộp ngày 13/12): 0.01505 / 0.01446 /
    0.01616 (v2: 0.01650).
- `submission_v3ab.ipynb` (đối chứng v3a + v3b, chưa nộp) cũng giữ nguyên.
- Tên biến thể, key/giá trị và ghi chú đầu notebook nằm trong `experiments/variants.py`
  (`NOTEBOOKS`, `NOTE_V5A`). Sửa ở đó rồi build lại; nếu quên,
  `test_variant_notebooks_match_policy` sẽ fail.
- Public chỉ dùng khoảng 33% của 30 kịch bản ẩn. Chênh lệch nhỏ (dưới vài phần trăm) có
  thể chỉ là nhiễu do chia tập.

Thử trên các tòa nhà khác (lớn hơn, thời tiết khác) qua đúng đường gateway:

```bash
.venv/Scripts/python submission/make_test_data.py --out C:/tmp/comp_test \
    experiments/robust/scenarios/building_5032/atlanta_4 \
    experiments/robust/scenarios/building_5000/fairbanks_3
.venv/Scripts/python submission/run_local.py --data C:/tmp/comp_test --steps 288
```

Chạy local cần thêm `grpcio==1.71.0 grpcio-tools==1.71.0 polars pyarrow
opentelemetry-api opentelemetry-sdk nbclient ipykernel` (giữ `protobuf==5.29.5`,
`numpy==2.0.2`). Image Kaggle đã có sẵn tất cả.

## Các bước trên Kaggle

1. Vào trang cuộc thi, bấm **Join Competition** và chấp nhận luật (chỉ làm một lần).
2. **Code → New Notebook** từ trang cuộc thi, để dữ liệu cuộc thi được gắn sẵn làm
   input. Trong editor chọn **File → Import Notebook**, rồi upload `submission.ipynb`.
3. Ở panel bên phải:
   - **Input**: phải có dữ liệu cuộc thi (`neurips-2026-smart-buildings`). Nếu chưa
     có thì **Add Input → Competitions** và chọn nó. Notebook tự tìm đường dẫn dưới
     `/kaggle/input/`.
   - **Session options**: *Accelerator* = None (CPU); **Internet = Off** (bắt buộc
     với bài nộp); *Environment* = mới nhất.
4. **Run All** một lần để kiểm tra. Cell cuối phải in
   `building_train_1/atlanta_2: mean reward=-0.0008 over 288 steps` và
   `guard 0, bad obs 0, fallback 0, build error None`. Kết quả local mình đo là
   −0.00082 với v5 và cả `submission_v5a.ipynb` (cũng −0.00082 với `submission_v4c.ipynb`,
   −0.000942 với `submission_v4.ipynb`).
5. **Save Version → Save & Run All (Commit)**, rồi chờ version chạy xong (Complete).
   **Không dùng Quick Save.** Quick Save không chạy notebook, nên version không có
   output và Kaggle báo *"the selected Notebook Version does not output this file"*.
   File trong phiên chạy tương tác cũng không được giữ lại. Mở version, vào tab
   **Output**: phải có `submission.parquet`. Log cuối phải in
   `submission file: /kaggle/working/submission.parquet (1 rows)`. Nếu thiếu file,
   cell cuối raise và version báo Error. File này chỉ là smoke test 288 bước.
6. Nộp bài: trên trang cuộc thi bấm **Submit Prediction**, chọn notebook và version
   vừa commit, rồi **Submit**. Cũng có thể nộp từ trang xem notebook (Output →
   Submit). Kaggle chạy lại notebook với `KAGGLE_IS_COMPETITION_RERUN`; lúc đó
   notebook chỉ serve, còn gateway chạy toàn bộ kịch bản ẩn (8640 bước mỗi kịch bản,
   mất nhiều giờ).
7. Điểm leaderboard là MAE so với 0 của mean reward từng kịch bản, tức đúng
   `mean |mean_reward|` như `score_leaderboard.py`; thấp hơn là tốt hơn. Nếu lỗi,
   Kaggle chỉ báo ngắn gọn ("Submission scoring failed"...). Tái hiện bằng
   `run_local.py`, kèm `make_test_data.py` với tòa nhà lớn.
