# paper/

Bản nháp paper cho track paper của cuộc thi (OpenReview: NeurIPS 2026 Workshop SB26 Challenge).

## Các file

Bài viết về **v5a**, bản final (Kaggle public 0.01239).

| file | là gì |
|---|---|
| `report.tex` | bài (tiếng Anh), dựng từ template chính thức |
| `neurips_2026.sty`, `references.bib` | style và bib của template (bib có thêm ASHRAE Guideline 36 và các paper RL/MPC/benchmark) |
| `template/` | template gốc, không sửa: lấy từ link Google Drive mà ban tổ chức đăng trên Kaggle (discussion 753446 và 756890) |
| `kaggle_scores.csv` | điểm public của 8 notebook đã nộp (nguồn duy nhất của điểm Kaggle trong bài) |
| `make_figures.py` | sinh **mọi** hình, bảng và con số trong bài từ kết quả thí nghiệm |
| `figures/*.pdf` | 4 hình (sinh tự động): điểm Kaggle, so với baseline, loss theo trạm, setback v4c/v5a |
| `report_overleaf.zip` | gói để upload lên Overleaf (sinh lại theo lệnh bên dưới) |
| `generated/*.tex` | `numbers.tex` (macro cho từng con số) và các bảng `tab_*.tex` (sinh tự động) |

**Không gõ số tay vào `report.tex`.** Muốn trích một số mới thì thêm macro trong
`make_figures.py`, rồi chạy lại:

```
.venv/Scripts/python paper/make_figures.py
```

Khi còn lượt chạy chưa xong, `--partial` dựng bản nháp từ những gì đã có (thiếu thì in
cảnh báo); không có `--partial` thì script dừng nếu thiếu dữ liệu.

## Biên dịch

Tên tác giả có dấu tiếng Việt, nên `report.tex` nạp thêm `\usepackage[T5,T1]{fontenc}`
và chỉ đặt tên trong mã hóa T5 (gói vntex, có sẵn trên Overleaf). Nếu Overleaf báo
thiếu font T5 thì nó tự thay font, không dừng biên dịch.

Máy này không có LaTeX, nên biên dịch trên Overleaf:

1. Đóng gói lại sau mỗi lần sửa bài hoặc chạy `make_figures.py`. File
   `report_overleaf.zip` chỉ chứa những gì cần để biên dịch: `report.tex`, `.sty`,
   `.bib`, `figures/`, `generated/`. Không chứa `template/`, vì trong đó có một
   file `\documentclass` thứ hai làm Overleaf chọn nhầm file chính.
2. Overleaf → New Project → Upload Project → chọn `paper/report_overleaf.zip`.
3. Menu → Main document = `report.tex`, Compiler = pdfLaTeX → Recompile.
4. Bấm nút tải (biểu tượng mũi tên) cạnh Recompile để lấy file PDF.

Mọi chỗ còn thiếu hiện bằng chữ đỏ `[TODO: ...]`. Gặp lỗi thì copy khung Logs
gửi lại để sửa.

Lệnh đóng gói (chạy ở thư mục gốc repo):

```
.venv/Scripts/python paper/make_figures.py
.venv/Scripts/python -c "import zipfile,pathlib as P; r=P.Path('paper'); fs=[r/'report.tex',r/'neurips_2026.sty',r/'references.bib',*sorted((r/'figures').glob('*.pdf')),*sorted((r/'generated').glob('*.tex'))]; z=zipfile.ZipFile(r/'report_overleaf.zip','w',zipfile.ZIP_DEFLATED); [z.write(f,f.relative_to(r).as_posix()) for f in fs]; z.close()"
```

## Yêu cầu của ban tổ chức (template + discussion)

- Dùng `\usepackage[main,final]{neurips_2026}` như template (đã để sẵn).
- 4–8 trang, không tính references và phụ lục; phụ lục không giới hạn, nhưng bài
  chính phải tự đứng được.
- Bắt buộc có các mục Introduction, Related works (phải cite `goldfeder2026smart` và
  `goldfeder2024smart`), Methods, Results (phải có **điểm Kaggle**), Conclusion.
- Tên tác giả và abstract phải khớp metadata trên OpenReview.
- Tiêu chí chấm: tính mới, thiết kế và giải thích thuật toán, chất lượng viết, so
  sánh với baseline. Phải có bài nộp policy trên Kaggle mới được xét.
- Hạn round 2: 15/1/2027 23:59 UTC theo Kaggle. Theo người tham gia, form
  OpenReview đóng sớm hơn (khoảng 03:00–03:30 UTC ngày 15/1), nên nộp sớm.

## Còn thiếu (các `\todo` trong bài)

| thiếu | cách lấy |
|---|---|
| Thứ hạng trên leaderboard; điểm private khi công bố | bạn điền |
| Link repo code | bạn quyết định public repo nào |
| Baseline `pid`, `bang_bang` chạy lại đủ 30 kịch bản (mới 4/30; `pid_water`, `fixed_setpoint` đủ 30) | `experiments/run_parallel.py --policies pid bang_bang --set train ...`, khoảng 4 giờ |
| Validation đủ 60 kịch bản (mới 20) và tập robust | `run_parallel.py --set val` / `--set robust`, vài giờ mỗi tập |

Sau mỗi lần có kết quả mới: chạy lại `make_figures.py`, các số trong bài tự cập nhật.
