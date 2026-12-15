"""Named TransferPolicy variants for ablations (config overrides only).

Run them by 'module:Class', e.g.

    .venv/Scripts/python experiments/run_parallel.py --set train --steps 2016 \
        --policies transfer_v2 experiments.variants:V3AB experiments.variants:V4 \
        --out experiments/results/v4_train_1wk.csv

Every variant is the live policy (baselines/transfer_policy.py) with a few
DEFAULT_CONFIG keys overridden, and every variant names all the keys that make
it what it is, so it keeps its behaviour when the defaults move on:

* V5 is the live defaults (the submission, frozen as transfer_v5); V5A is v5
  without its deeper cooling setback (submission_v5a.ipynb).
* V4 is v4 as submitted (frozen as transfer_v4) and V4_V3C is v4c, v4 plus
  v3c (submission_v4c.ipynb).
* V2 switches every v3/v4/v5 change off and acts exactly like the frozen
  transfer_v2; V1 also switches every v2 change off and reproduces transfer_v1.
  B, BP, A3, A6 and C add one v2 change at a time on top of V1.
* V3A, V3B and V3C each add one v3 candidate on top of V2 (the three notebooks
  scored on Kaggle on 2026-12-13); V3AB adds v3a and v3b together.
* V4_NO* take one v4 change back out of V4 (leave-one-out).
* V4_C05 ... V4_GNH and V5_* are the candidates screened for v4 and v5, kept
  with the exact meaning they were measured with (experiments/NOTES.md).

NOTEBOOKS maps a name to the variant behind submission_<name>.ipynb, whose
header note is the variant's ``note`` (submission/build_notebook.py --variant).
Nothing here is building- or weather-specific.
"""

from __future__ import annotations

from smart_buildings.baselines.transfer_policy import DEFAULT_CONFIG, TransferPolicy


def _variant(name: str, note: str = "", **overrides: float) -> type[TransferPolicy]:
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"{name}: unknown config keys {sorted(unknown)}")

    class Variant(TransferPolicy):
        def __init__(self, building_meta_data, action_spec, config=None):
            super().__init__(building_meta_data, action_spec,
                             config={**overrides, **(config or {})})

    Variant.__name__ = Variant.__qualname__ = name
    Variant.name = name
    Variant.overrides = dict(overrides)
    Variant.note = note
    return Variant


# Every v3 and v4 switch off: this is v2 (acts exactly like the frozen
# transfer_v2). Every variant below starts from it, so it keeps its meaning
# whatever the defaults are.
_V2 = dict(HEAT_I_RESET=0.0, HEAT_BOOST_RATE=0.0, COOL_I_RESET=0.0,
           BAND_AIM_COOL=-1.0, BAND_AIM_HEAT=-1.0, HOLIDAY_WAIT_H=0.0,
           PRE_RATE_ALPHA=0.0, PRE_COOL=1.0, SHORT_HOLD_H=0.0, SHORT_FRAC=0.0,
           HW_T_MIN=310.0, HW_DP_COIL=0.0,
           NIGHT_CYCLE_K=0.0, NIGHT_CYCLE_COOL=0.0, SAT_MIXED_START=0.0,
           # v2's setback depth: v5 moved these defaults.
           RECOVER_FRAC=0.5, ECO_FLOAT_HEAT_K=3.0, ECO_FLOAT_COOL_K=3.0)
# Every v2 change switched off as well: this is v1.
_OFF = dict(HEAT_FLOW_FRAC=0.0, ECO_FLOAT_HEAT_K=0.0, ECO_FLOAT_COOL_K=0.0,
            SAT_COOL_WARM=297.0, COOL_SAT_START=0.3)
# B: pressure-aware heating damper cap (v2), or heating raising static
# pressure with a fully open heating damper (rejected for v2: more cold
# outside air through every zone).
_B = dict(HEAT_FLOW_FRAC=0.5)
_BP = dict(SP_REQUEST_HEAT=0.95, HEAT_DAMPER_MAX=1.0)
# A: let an empty building drift past the eco band (unscored), capped by the
# learned recovery rate (RECOVER_FRAC).
_A3 = dict(ECO_FLOAT_HEAT_K=3.0, ECO_FLOAT_COOL_K=3.0)
_A6 = dict(ECO_FLOAT_HEAT_K=6.0, ECO_FLOAT_COOL_K=6.0)
# C: colder supply air as soon as there is cooling demand.
_C = dict(SAT_COOL_WARM=291.0, COOL_SAT_START=0.0)

V1 = _variant("V1", **{**_V2, **_OFF})
V2 = _variant("V2", **_V2)
B = _variant("B", **{**_V2, **_OFF, **_B})
BP = _variant("BP", **{**_V2, **_OFF, **_BP})
A3 = _variant("A3", **{**_V2, **_OFF, **_A3})
A6 = _variant("A6", **{**_V2, **_OFF, **_A6})
C = _variant("C", **{**_V2, **_OFF, **_C})

ALL = {cls.__name__: cls for cls in (V1, V2, B, BP, A3, A6, C)}

# --------------------------------------------------------------------------- #
# v3 candidates: v2 plus ONE change each, for a fair comparison on Kaggle.
# The notes are the header of each notebook (Vietnamese, for the team). Local
# numbers: experiments/NOTES.md, "v3".
# --------------------------------------------------------------------------- #
_V3A = dict(HEAT_I_RESET=1.0, HEAT_BOOST_RATE=0.1)
_V3B = dict(BAND_AIM_COOL=0.15)
_V3C = dict(HW_T_MIN=350.0, HW_DP_COIL=1.25)

NOTE_V3A = """
**Hướng thử: vòng điều khiển zone ổn định, sửa dao động sưởi ↔ làm mát của v2 khi trời mát/lạnh.**

*Vì sao.* Trace 1 tuần trên 30 kịch bản train, so v1 → v2:
- v2 tốt hơn ở khí hậu nóng (Phoenix −21%, Singapore −31%) nhưng kém hơn ở mùa sưởi
  (Atlanta +10%, Denver +42%, Fairbanks +28%).
- Phạt comfort tăng 3,4 lần, kể cả phạt *quá nóng* giữa mùa sưởi (v1 gần như 0).
- Ở một số zone, nhiệt độ dao động 17 → 28 → 17 °C, chu kỳ khoảng 25 phút. Tỉ lệ bước có
  người mà zone nhảy hơn 2 K trong 5 phút: Fairbanks 1,9% → 10,8%, Denver 0,5% → 3,5%.
- Cơ chế:
  - zone phản ứng trễ một bước;
  - một bước sưởi hết cỡ với lượng gió gấp đôi của v2 đẩy zone vượt đích làm mát;
  - trong lúc đó tích phân sưởi bị "đỗ" lại ở khoảng 0,5 (anti-windup đóng băng nó khi
    đầu ra kẹp ở 0);
  - khi vòng làm mát kéo zone xuống dưới đích sưởi, tích phân này lập tức đẩy sưởi hết cỡ
    trở lại.

*Thay đổi so với v2* (chỉ vòng zone; mọi thứ khác giữ nguyên):
1. `HEAT_I_RESET` = 1: zone vượt đích làm mát thì xóa tích phân sưởi.
2. `HEAT_BOOST_RATE` = 0.1: phần gió sưởi vượt trần 0,5 của v1 phải được "kiếm" dần.
   - Tăng 10% mỗi bước khi vòng sưởi đã bão hòa mà zone vẫn thiếu nhiệt.
   - Mất lại với cùng tốc độ khi zone đạt đích hoặc chuyển sang làm mát.
   - Zone thật sự thiếu công suất có lại đủ gió của v2 sau khoảng 50 phút.

*Đo local* (1 tuần mỗi kịch bản, so với v2):
- 4 kịch bản train dao động mạnh nhất: −52% đến −70%, trung bình −61%; phạt comfort −97%.
  - Chỉ dùng phần reset: −50%.
  - Chỉ dùng phần boost: −58%.
- 10 kịch bản TUNE (tòa nhà mới): trung bình +0,3%.
  - 5 kịch bản nóng: không đổi.
  - Tòa nhà thiếu công suất sưởi: từ −1,9% đến +4,7%, do gió sưởi đến chậm hơn.

*Rủi ro:* nếu tập ẩn không có zone nào dao động như vậy, v3a gần như hòa v2, có thể kém vài
phần trăm ở tòa nhà thiếu công suất sưởi. Bản nháp xóa thêm cả tích phân làm mát
(`COOL_I_RESET`) đã bị loại, vì làm khí hậu nóng kém đi (+3% trên một kịch bản TUNE).
"""

NOTE_V3B = """
**Hướng thử: đích làm mát sát mép trên của dải comfort.**

*Thay đổi so với v2:* `BAND_AIM_COOL` = 0.15.
- Zone có người được giữ, và được làm mát trước buổi sáng, ở 0,15 × bề rộng dải dưới mép
  trên, thay vì 0,35 như v2.
- Với dải 20,85–23,85 °C, đích làm mát tăng từ 22,8 °C lên 23,4 °C.
- Đích sưởi và mọi thứ khác giữ nguyên.

*Vì sao:*
- Làm mát và quạt là phần lớn điểm của v2 ở khí hậu nóng.
- v2 đặt đích làm mát cách mép trên 1,05 K (0,35 × dải 3 K). Vòng làm mát bám đích khá
  sát, nên có thể dời đích 0,6 K về phía mép mà phạt comfort chỉ tăng ít.
- Ấm hơn 0,6 K thì giảm tải qua vỏ nhà và tải gió tươi, và rút ngắn làm mát trước buổi sáng.

*Đo local* (10 kịch bản TUNE, 1 tuần, so với v2):
- Tốt hơn ở 9/10 kịch bản (kịch bản còn lại không đổi).
- Trung bình −4,2%, khoảng từ 0 đến −18%.
- Năng lượng −8,5%; phạt comfort tăng nhưng vẫn nhỏ.

*Rủi ro:* ở các zone v2 còn dao động (mùa sưởi, xem v3a), zone vượt mép trên nhiều hơn.
Phạt là 0,6 × 20% cho mỗi K vượt, nên mỗi lần vượt đều đắt. Giá trị 0,15 chưa được tune.
"""

NOTE_V3C = """
**Hướng thử: phía nước nóng (nhiệt độ nước cấp và áp bơm).**

*Thay đổi so với v2:*
1. `HW_T_MIN` = 350 K: khi đang sưởi, nước cấp luôn ở nhiệt độ tối đa. v2 hạ nhiệt độ nước
   khi nhu cầu sưởi vừa phải.
2. `HW_DP_COIL` = 1.25: chênh áp bơm lấy từ lượng nước mà coil cần nhiều nhất phải có để
   đưa gió ra tới trần 35 °C, nhân hệ số an toàn 1,25.
   - Mô hình coil: Kv 0,108; lưu lượng gió tính theo damper và áp suất tĩnh.
   - Thấp nhất 5% dải.
   - v2 thì đẩy chênh áp theo nhu cầu sưởi lớn nhất, lên tới 20 bar.
3. Mọi thứ khác giữ như v2.

*Vì sao:*
- Điện bơm tỉ lệ với dp^1,5.
- Nước nóng hơn không tốn thêm gas, vì bồn chỉ thất thoát khoảng 6 W/K. Nó chỉ làm coil
  cần ít nước hơn, nên áp bơm thấp hơn.

*Đo local* (10 kịch bản TUNE, 1 tuần, so với v2):
- Không kịch bản nào kém hơn.
- Tốt hơn ở 4 kịch bản có sưởi, từ −1% đến −4,7%; không đổi ở kịch bản chỉ làm mát.
- Trung bình −0,8%.

*Rủi ro:* nếu mô hình coil lệch, gió ra dưới 35 °C khi lưu lượng lớn, nên hồi phục buổi sáng
yếu hơn một chút. Ở khí hậu nóng không có tác dụng gì.
"""

V3A = _variant("V3A", note=NOTE_V3A, **{**_V2, **_V3A})
V3B = _variant("V3B", note=NOTE_V3B, **{**_V2, **_V3B})
V3C = _variant("V3C", note=NOTE_V3C, **{**_V2, **_V3C})
ALL.update({cls.__name__: cls for cls in (V3A, V3B, V3C)})

# Leave-one-out from v2 (which v2 change did what) and v3a's parts.
V2_NOA = _variant("V2_NOA", **{**_V2, "ECO_FLOAT_HEAT_K": 0.0, "ECO_FLOAT_COOL_K": 0.0})
V2_NOB = _variant("V2_NOB", **{**_V2, "HEAT_FLOW_FRAC": 0.0})
V2_NOC = _variant("V2_NOC", **{**_V2, "SAT_COOL_WARM": 297.0, "COOL_SAT_START": 0.3})
BOOST = _variant("BOOST", **{**_V2, "HEAT_BOOST_RATE": 0.1})
RESET = _variant("RESET", **{**_V2, "HEAT_I_RESET": 1.0})
# The first v3a draft: also drops the cooling integral below the heating
# target. As good on the oscillating zones, but it costs comfort in hot weather.
V3A_SYM = _variant("V3A_SYM", **{**_V2, **_V3A, "COOL_I_RESET": 1.0})
ALL.update({cls.__name__: cls for cls in (V2_NOA, V2_NOB, V2_NOC, BOOST, RESET, V3A_SYM)})


# --------------------------------------------------------------------------- #
# v4 candidates (after the Kaggle public scores of v3a/b/c, 2026-12-14), each
# screened for a week on TUNE and train: experiments/NOTES.md, "v4".
# --------------------------------------------------------------------------- #
NOTE_V3AB = """
**Notebook đối chứng: v3a + v3b, không có bốn thay đổi mới của v4.**

- Giống `submission.ipynb` (v4) nhưng tắt: đích sưởi sát mép dưới (`BAND_AIM_HEAT`), tốc độ
  sưởi trước theo từng zone (`PRE_RATE_ALPHA`), chốt zone thiếu sưởi (`SHORT_HOLD_H`,
  `SHORT_FRAC`) và chế độ ngày lễ (`HOLIDAY_WAIT_H`).
- Đây là v2 (Kaggle 0.01650) cộng hai hướng v3 có điểm Kaggle tốt nhất: v3b 0.01446 (−12,4%
  so với v2) và v3a 0.01505 (−8,8%). Đo local 1 tuần: tốt hơn v2 ở 30/30 kịch bản train
  (trung bình −28%) và −3,8% trên 10 kịch bản TUNE.
- Nộp cùng `submission.ipynb` thì chênh lệch điểm public là phần đóng góp của các thay đổi
  v4. Public chỉ dùng khoảng 33% kịch bản ẩn, nên chênh lệch vài phần trăm có thể là nhiễu.
"""

_V4 = {**_V2, **_V3A, **_V3B}  # v3a + v3b on v2: the base every v4 candidate built on
V3AB = _variant("V3AB", note=NOTE_V3AB, **_V4)
ALL.update({cls.__name__: cls for cls in (V3AB,)})
V4_C05 = _variant("V4_C05", **{**_V4, "BAND_AIM_COOL": 0.05})
V4_C10 = _variant("V4_C10", **{**_V4, "BAND_AIM_COOL": 0.10})
V4_H15 = _variant("V4_H15", **{**_V4, "BAND_AIM_HEAT": 0.15})
V4_H25 = _variant("V4_H25", **{**_V4, "BAND_AIM_HEAT": 0.25})
V4_HOL = _variant("V4_HOL", **{**_V4, "HOLIDAY_WAIT_H": 1.0})
V4_F6 = _variant("V4_F6", **{**_V4, "ECO_FLOAT_HEAT_K": 6.0, "ECO_FLOAT_COOL_K": 6.0})
ALL.update({cls.__name__: cls for cls in (V4_C05, V4_C10, V4_H15, V4_H25, V4_HOL, V4_F6)})
V4_PRE = _variant("V4_PRE", **{**_V4, "PRE_RATE_ALPHA": 0.5})
V4_PRE25 = _variant("V4_PRE25", **{**_V4, "PRE_RATE_ALPHA": 0.5, "LEAD_MARGIN_H": 0.25})
ALL.update({cls.__name__: cls for cls in (V4_PRE, V4_PRE25)})
V4_PH = _variant("V4_PH", **{**_V4, "PRE_RATE_ALPHA": 0.5, "BAND_AIM_HEAT": 0.15})
V4_PHH = _variant("V4_PHH", **{**_V4, "PRE_RATE_ALPHA": 0.5, "BAND_AIM_HEAT": 0.15, "HOLIDAY_WAIT_H": 1.0})
ALL.update({cls.__name__: cls for cls in (V4_PH, V4_PHH)})
# The v4 package with the short-zone guard (SHORT_HOLD_H): zones that cannot
# hold their band keep v3's heating aim and the building-wide pre-heat rate.
_V4G = {**_V4, "BAND_AIM_HEAT": 0.15, "PRE_RATE_ALPHA": 0.5, "HOLIDAY_WAIT_H": 1.0,
        "SHORT_HOLD_H": 26.0}
V4_G = _variant("V4_G", **{**_V4G, "PRE_COOL": 0.0})
V4_GC = _variant("V4_GC", **{**_V4G, "PRE_COOL": 1.0})
V4_GNP = _variant("V4_GNP", **{**_V4G, "PRE_RATE_ALPHA": 0.0})
ALL.update({cls.__name__: cls for cls in (V4_G, V4_GC, V4_GNP)})
# Holiday mode and the guard, each with H15 alone (2x2 on the cold TUNE scenario).
V4_HG = _variant("V4_HG", **{**_V4, "BAND_AIM_HEAT": 0.15, "SHORT_HOLD_H": 26.0})
V4_HH = _variant("V4_HH", **{**_V4, "BAND_AIM_HEAT": 0.15, "HOLIDAY_WAIT_H": 1.0})
ALL.update({cls.__name__: cls for cls in (V4_HG, V4_HH)})
V4_HGF = _variant("V4_HGF", **{**_V4, "BAND_AIM_HEAT": 0.15, "SHORT_HOLD_H": 26.0, "SHORT_FRAC": 0.25})
ALL.update({cls.__name__: cls for cls in (V4_HGF,)})
V4_GNH = _variant("V4_GNH", **{**_V4G, "PRE_COOL": 0.0, "HOLIDAY_WAIT_H": 0.0})
ALL.update({cls.__name__: cls for cls in (V4_GNH,)})

# --------------------------------------------------------------------------- #
# v4: the defaults of transfer_policy.py (frozen as transfer_policy_v4.py).
# --------------------------------------------------------------------------- #
_V4_FINAL = {**_V4, "BAND_AIM_HEAT": 0.15, "SHORT_HOLD_H": 26.0, "SHORT_AFTER_H": 4.0,
             "SHORT_FRAC": 0.25, "PRE_RATE_ALPHA": 0.5, "PRE_SHORT_H": 16.0,
             "PRE_COOL": 1.0, "HOLIDAY_WAIT_H": 1.0}
V4 = _variant("V4", **_V4_FINAL)
# Leave-one-out from v4: which v4 change does what.
V4_NOH = _variant("V4_NOH", **{**_V4_FINAL, "BAND_AIM_HEAT": -1.0})
V4_NOGUARD = _variant("V4_NOGUARD", **{**_V4_FINAL, "SHORT_HOLD_H": 0.0})
V4_NOPRE = _variant("V4_NOPRE", **{**_V4_FINAL, "PRE_RATE_ALPHA": 0.0})
V4_HOLSWAP = _variant("V4_HOLSWAP", **{**_V4_FINAL, "HOLIDAY_WAIT_H": 0.0})
ALL.update({cls.__name__: cls for cls in (V4, V4_NOH, V4_NOGUARD, V4_NOPRE, V4_HOLSWAP)})

# v4 + v3c (hot water). Left out of v4 as the weakest v3 notebook, but with
# v2's score known (0.01650) v3c is -2.1% on Kaggle, in line with train and TUNE.
NOTE_V4C = """
**Biến thể: v4 cộng v3c (nước nóng). Ứng viên tốt nhất theo đo local.**

*Thay đổi so với v4* (đúng 2 key):
- `HW_T_MIN` = 350 K: khi đang sưởi, nước cấp luôn ở nhiệt độ tối đa.
- `HW_DP_COIL` = 1.25: áp bơm lấy theo lượng nước mà coil cần nhiều nhất phải có để gió ra
  đạt 35 °C, nhân hệ số an toàn 1,25. Trước đó áp bơm theo nhu cầu sưởi lớn nhất.

*Vì sao thử lại:* v3c bị để ngoài v4 vì là bản v3 kém nhất. Nhưng khi đã có điểm v2 (0.01650),
v3c (0.01616) hóa ra tốt hơn v2 2,1% trên Kaggle, khớp với đo local (train −1,9%, TUNE
−0,8%).

*Đo local so với v4:*
- 1 tuần, train 30 kịch bản: −3,3%, thắng 15, thua 2, tệ nhất +2,1% (bt8/atlanta_1).
- 1 tuần, TUNE 10 kịch bản: −0,7%, thắng 4, thua 1 (+0,2%).
- Đủ 8640 bước: bt5/phoenix_1 −8,5%, bt1/fairbanks_1 −4,4%, TUNE building_2000/fairbanks_1
  (tòa nhà thiếu công suất) −1,4%, bt8/denver_6 +0,1%. Phạt comfort gần như không đổi;
  phần lợi đến từ gas và điện bơm.

*Nộp:* nộp cùng `submission.ipynb` (v4). Chênh lệch điểm public là phần đóng góp của v3c
trên nền v4. Public chỉ dùng khoảng 33% kịch bản ẩn, nên chênh lệch vài phần trăm có thể là
nhiễu.
"""
V4_V3C = _variant("V4_V3C", note=NOTE_V4C, **{**_V4_FINAL, **_V3C})
ALL.update({cls.__name__: cls for cls in (V4_V3C,)})

# v5 candidates (2026-12-14, after Kaggle scored v4 0.01303 and v4c 0.01256),
# each on top of v4c (experiments/NOTES.md, "v5"): setback by cycles
# (NC1/NC2, and NCC with cooling), supply air held while zones reheat
# (SAT35/SAT70), and three plain parameter moves.
_V4C = {**_V4_FINAL, **_V3C}
V5_NC1 = _variant("V5_NC1", **{**_V4C, "NIGHT_CYCLE_K": 1.0})
V5_NC2 = _variant("V5_NC2", **{**_V4C, "NIGHT_CYCLE_K": 2.0})
V5_NCC = _variant("V5_NCC", **{**_V4C, "NIGHT_CYCLE_K": 1.0, "NIGHT_CYCLE_COOL": 1.0})
V5_SAT35 = _variant("V5_SAT35", **{**_V4C, "SAT_MIXED_START": 0.35})
V5_SAT70 = _variant("V5_SAT70", **{**_V4C, "SAT_MIXED_START": 0.7})
V5_H10 = _variant("V5_H10", **{**_V4C, "BAND_AIM_HEAT": 0.10})
V5_C10 = _variant("V5_C10", **{**_V4C, "BAND_AIM_COOL": 0.10})
V5_RF = _variant("V5_RF", **{**_V4C, "RECOVER_FRAC": 0.75, "ECO_FLOAT_HEAT_K": 5.0})
ALL.update({cls.__name__: cls for cls in (V5_NC1, V5_NC2, V5_NCC, V5_SAT35, V5_SAT70,
                                          V5_H10, V5_C10, V5_RF)})

# Second round (after the 1-week screen: RF, H10 and SAT35 pass, C10 and
# SAT70 fail, NC1 fails): RF's two keys apart (RFK), RF with a deeper cooling
# float (RFC), RF pushed further (RF2), and the passing changes together.
_RF = {"RECOVER_FRAC": 0.75, "ECO_FLOAT_HEAT_K": 5.0}
V5_RFK = _variant("V5_RFK", **{**_V4C, "ECO_FLOAT_HEAT_K": 5.0})
V5_RFC = _variant("V5_RFC", **{**_V4C, **_RF, "ECO_FLOAT_COOL_K": 5.0})
V5_RF2 = _variant("V5_RF2", **{**_V4C, "RECOVER_FRAC": 1.0, "ECO_FLOAT_HEAT_K": 7.0})
V5_ALL = _variant("V5_ALL", **{**_V4C, **_RF, "BAND_AIM_HEAT": 0.10, "SAT_MIXED_START": 0.35})
ALL.update({cls.__name__: cls for cls in (V5_RFK, V5_RFC, V5_RF2, V5_ALL)})
# ALL fails TUNE (H10 with the deeper setback, in the under-capacity building),
# so the last candidate leaves H10 out: RFC with SAT35.
V5_RFCS = _variant("V5_RFCS", **{**_V4C, **_RF, "ECO_FLOAT_COOL_K": 5.0,
                                 "SAT_MIXED_START": 0.35})
ALL.update({cls.__name__: cls for cls in (V5_RFCS,)})

# --------------------------------------------------------------------------- #
# v5: the defaults of transfer_policy.py (frozen as transfer_policy_v5.py) =
# v4c with a deeper setback while the building is empty, for heating and for
# cooling (V5_RFC above). RFCS fails (SAT35 with the cooling float: +7% on
# bt1/phoenix_5), so SAT_MIXED_START stays off.
# --------------------------------------------------------------------------- #
_V5 = {**_V4C, **_RF, "ECO_FLOAT_COOL_K": 5.0}
V5 = _variant("V5", **_V5)
NOTE_V5A = """
**Biến thể: v5 bỏ phần setback làm mát sâu hơn (tức v4c + setback sưởi sâu hơn).**

*Khác `submission.ipynb` (v5) đúng 1 key:* `ECO_FLOAT_COOL_K` = 3 (v5: 5). Khi tòa nhà trống,
zone chỉ được trôi quá mép trên eco tối đa 3 K như v4c.

*So với v4c* (`submission_v4c.ipynb`, Kaggle 0.01256), cả v5 và v5a cùng đổi:
- `RECOVER_FRAC` = 0.75 (v4c: 0.5): khi tòa nhà trống, zone được trôi xa tới mức tốc độ hồi
  phục đã học kéo về kịp trong 75% thời gian sưởi trước tối đa (trước là 50%).
- `ECO_FLOAT_HEAT_K` = 5 (v4c: 3): trôi dưới mép dưới eco tối đa 5 K.

*Đo local, 1 tuần, so với v4c:*
- v5a: train 30 kịch bản −2,6% (thắng 18, thua 0); TUNE 10 kịch bản +0,2%.
- v5: train −3,4% (thắng 29, thua 0); TUNE +0,0%.
- Thua duy nhất ở tòa nhà thiếu công suất TUNE (building_2000/fairbanks_1, +1,0%).

*Đủ 8640 bước, so với v4c* (v5 / v5a):
- bt5/phoenix_1 −3,8% / −3,7%; bt2/fairbanks_2 −3,6% / −3,6%; bt8/denver_6 −2,4% / −0,2%;
  bt1/fairbanks_1 −1,0% / −1,0%.
- TUNE building_2000/fairbanks_1 +0,3% / +0,3%.

*Nộp:* nộp cùng `submission.ipynb` (v5). Chênh lệch điểm public giữa hai bản là phần đóng góp
của setback làm mát. Public chỉ dùng khoảng 33% kịch bản ẩn, nên chênh lệch dưới 1% có thể
là nhiễu.
"""
V5A = _variant("V5A", note=NOTE_V5A, **{**_V5, "ECO_FLOAT_COOL_K": 3.0})
ALL.update({cls.__name__: cls for cls in (V5, V5A)})

# Kaggle notebooks: name -> variant (submission/build_notebook.py --variant NAME).
# submission.ipynb is V5, the defaults; v5a takes its cooling float back out.
# Every notebook already scored on Kaggle (v3a/b/c on 2026-12-13, v4 as
# submission_v4.ipynb and v4c on 2026-12-14) and the unscored v3ab stay at the
# repository root exactly as they were built, with the policy source of their
# day.
NOTEBOOKS = {"v5a": V5A}
