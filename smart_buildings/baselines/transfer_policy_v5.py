"""TransferPolicy: our submission policy (see the class comment below).

The template shipped returning the zero action; v1 replaced it with a
rule-based controller (zone PI loops, AHU and hot-water resets, learned
pre-heat / pre-cool), v2 refined it, v4 kept the two v3 changes that scored
best on Kaggle and added four of its own, and v5 adds the third v3 change (hot
water) and a deeper setback while the building is empty (see the class
comment). v1, v2, v4 and v5 are kept, frozen, in transfer_policy_v1.py,
transfer_policy_v2.py, transfer_policy_v4.py and transfer_policy_v5.py. Every
change since v2 is a DEFAULT_CONFIG switch or value, so
experiments/variants.py can switch any of them off again (its V2 is exactly
v2, its V4 exactly v4). The interface contract that follows is the original
template's and is kept as the reference for the action and observation layout.

Run it with:

    python -m smart_buildings.evaluate --policies transfer \\
        --buildings building_train_1 --weathers fairbanks_1

A policy needs exactly two things: ``__init__(building_meta_data, action_spec)``
and ``get_action(obs)``. Nothing else is required, there is no base class to
subclass, and nothing needs registering unless you rename the class -- in which
case update ``POLICY_MAP`` in ``evaluate.py``.

## The action

Hybrid, and its shape depends on the building. For a building with ``K`` air
handlers and ``V`` VAV boxes (one per zone):

    discrete_action    int32,   shape (K + 1,)       on/off per AHU, plus the pump
    continuous_action  float32, shape (3K + 2 + 2V,) three setpoints per AHU, two
                                                     for the hot-water system, and
                                                     two per VAV box

Continuous values are normalised to ``[-1, 1]`` and the environment maps them to
physical units. Discrete values are ``{0, 1}``.

**The continuous layout is interleaved, not grouped.** The plant entries run
``[temp_0, pressure_0, recirculation_0, temp_1, ...]`` with the two water-system
entries appended, and the zone entries follow those. Do not assume the ordering:
read ``building_meta_data["temp_indices"]``, ``["pressure_indices"]``,
``["recirculation_indices"]``, ``["water_indices"]`` and
``["zone_action_indices"]`` and scatter into those positions. A policy that
hardcodes the layout will appear to work and quietly drive the wrong actuator.

The first four are positional lists in AHU order. ``zone_action_indices`` is not:
it maps VAV id (``"VAV_7"``) to setpoint name to index, because a zone decision is
about one particular box and there is no order to count along.
``building_meta_data["ahu_zone_assignments"]`` tells you which zones each AHU
serves, in ``room_N`` form -- the matching box is ``VAV_N``.

## What the continuous setpoints do

Per air handler:

| setpoint | effect |
|---|---|
| supply air temperature | how cold or hot the air arriving at the zones is |
| supply air static pressure | how hard the fan pushes, so how much air moves |
| recirculation | fraction of return air reused instead of drawn from outside |

Per VAV box, so per zone:

| setpoint | effect |
|---|---|
| supply air damper | this zone's share of the air the fan is moving |
| reheat valve | hot water to this zone's coil, to temper air that is too cold |

And for the hot-water system:

| setpoint | effect |
|---|---|
| supply water temperature | how hot the heating loop runs |
| differential pressure | how hard the pump pushes water round the loop |

The air side is what moves zone temperature quickly. The water side sets how much
heating capacity is available for the air side to use. The AHU picks one supply
air temperature for every zone it serves, so the dampers and reheat valves are
the only place a per-zone decision can be made at all -- that is where the
headroom over the shipped baselines mostly is.

**The air handler can only cool. All heat in this building comes from the VAV
reheat coils, fed by the hot-water loop.** The AHU mixes return air with outside
air and then cools that mixture down to your setpoint, so what actually leaves it
is::

    supply air = min(mixed air temperature, your setpoint)

Read that formula before you tune the supply air temperature action, because it
means the action goes dead whenever the mixed air is already colder than the
coldest value you are allowed to command. That is not a rare corner.

Work out when it happens. Mixing gives ``mixed = r*return + (1-r)*outside``
with ``r`` capped at 0.70, the coldest setpoint you can command is 285 K, and
return air from a building in band is about 293 K. So the setpoint is inert
whenever outside air is below **-6.8 C**, whatever you command. Over the scored
window of the shipped strips that works out as:

| station | ambient range | hours the setpoint is inert |
|---|---|---|
| singapore | 22.9 to 34.0 C | 0.0% |
| phoenix | 0.4 to 45.6 C | 0.0% |
| atlanta | -3.9 to 35.0 C | 0.0% |
| denver | -21.1 to 37.2 C | 3.8% |
| fairbanks | -42.0 to 28.9 C | 31.5% |

So in the cold the real levers are the hot-water temperature and the reheat
valves, and the supply air temperature action is mostly along for the ride. In
the heat it is one of the strongest levers you have. This is a property of the
plant, stated here so you do not have to discover it by ablation.

**Ventilation floors are enforced by the simulator, not by you.** A running AHU
holds a minimum static pressure, cannot recirculate more than 70%, and every VAV
damper is floored at 10% open. Commanding below a floor is not an error; you
simply get the floor. Occupied zones have to keep receiving outside air, so
"close everything" is not available as an energy strategy.

## The observation

One flat float vector whose length varies by building: 352 for
``building_train_1``, 271 for ``building_train_8``.
``building_meta_data["observation_field_names"]`` gives a name per element, so
build an index table once in ``__init__`` and slice with it, rather than
assuming offsets.

It contains, per zone: air temperature, current heating and cooling setpoints,
damper position, reheat valve position, airflow setpoint. Per air handler: supply
air temperature and setpoint, static pressure and setpoint, airflow and setpoint,
outside air temperature, recirculation, cooling request count, fan status. Plus
the hot-water system, building occupancy, comfort-schedule flags, and cyclically
encoded time of day and day of week.

The damper and reheat positions are what the boxes actually took, which is not
always what you asked for: a command below the ventilation floor is reported back
at the floor.

**There is no weather label, month, station name or building id.** Which climate
you are in has to be inferred from ``outside_air_temperature_sensor``, building
state and time of day. This is deliberate: hardcoding a reference to a held-out
config or weather seed is disqualifying under the competition rules.

## What you are scored on

Per step, a weighted trade-off: 0.6 occupant comfort, 0.2 energy cost, 0.2
carbon. Comfort is judged against a band that widens outside comfort hours, and
the penalty is **unbounded** -- it grows quadratically once a zone is more than
5 K outside the band, so one badly neglected zone can dominate a whole episode.

Doing nothing is not safe, and the zero action is not "nothing". Zero is the
*middle* of each normalised range, so leaving this file as shipped commands every
damper half open and every valve half shut, not off. Look at the shipped
baselines in this directory for reference points. The four that define the
score are ``bang_bang``, ``fixed_setpoint``, ``pid`` and ``pid_water``, and the
two weak ones fail in opposite climates: ``bang_bang`` is the worst of the four
in the cold, ``fixed_setpoint`` the worst of the four in the heat. So the
bottom of the scale is not one controller's bad day, and a policy that beats
the floor everywhere has to be good in both. ``all_off`` is runnable too, as a
sense of what an actually-off building costs, but it is not one of the four.
"""

# --------------------------------------------------------------------------- #
# TransferPolicy v5
#
# Rule-based, built only from the metadata and the observation. Nothing below
# names a building, a station, a weather strip or a seed; every constant is a
# property of the plant model (actuator ranges, ventilation floors) or a
# controller gain. Rates the controller needs (how fast this building heats,
# cools and loses heat) are learned online from the observation stream.
#
# Layers:
#   zone   one PI loop for heating (reheat valve, then damper) and one for
#          cooling (damper) per zone, with anti-windup, aiming inside the band
#          rather than at its edge.
#   AHU    runs only while a zone it serves has demand; supply air temperature
#          reset from its hottest zone's cooling demand; static pressure by
#          trim & respond on damper requests; recirculation at the cap unless
#          economising with cool outside air.
#   water  supply temperature reset from the largest reheat demand; pump off
#          when nothing needs heat.
#   time   setback outside comfort hours with a safety floor; per-zone
#          pre-heat / pre-cool timed from the zone's deficit, the learned
#          recovery rate, the outside temperature, the schedule in the metadata
#          and the comfort_mode_soon flag.
#
# v2 over v1 (chosen from the plant model and v1 traces):
#   * heating airflow: the heating damper cap follows static pressure, so a
#     zone gets up to HEAT_FLOW_FRAC of its design airflow. With the coils in
#     this plant the discharge air stays at its 35 C limit up to about half
#     the design flow even with 0 C mixed air, so the extra air is extra heat
#     at the same gas per unit of useful heat. v1's fixed 0.5 cap was right
#     only at the top of the pressure range; at the 200 Pa floor it left the
#     coldest zones at a third of design flow and short of their band.
#   * static pressure answers cooling dampers only: raising it for heating
#     would push more cold outside air through every zone of the AHU.
#   * empty building: zones may drift ECO_FLOAT_*_K past the eco hold
#     (comfort is only scored while someone is in), but never further than
#     the learned recovery rate can undo in RECOVER_FRAC of the maximum lead
#     time, and not at all while num_occupants reports anyone in.
#   * colder supply air as soon as there is cooling demand: the cooling COP
#     is constant and fan power scales with airflow, so colder air does the
#     same cooling with less air, less outside air to cool and less fan.
#
# v3 (three Kaggle notebooks, each v2 plus one change; public scores
# 2026-12-13: v3a 0.01505, v3b 0.01446, v3c 0.01616, lower is better).
# v3a and v3b are on since v4, v3c since v5:
#   v3a  stable zone loops. In mild and cold weather v2 limit-cycles with a
#        period of ~25 min (17 -> 28 -> 17 C in the traces). A zone answers
#        its damper and valve a step late, and one step of full heat at v2's
#        doubled heating air moves it ~8 K, past its cooling target. There
#        its heating integral stays parked (the anti-windup freezes it while
#        the heating output is clamped at zero), the cooling integral it
#        builds unwinds only slowly, so the zone is overcooled below its
#        heating target and the parked heating integral sends it straight
#        back to full heat.
#        HEAT_I_RESET: a zone past its cooling target drops its heating
#          integral: it needs no reheat there, and none on the way back.
#        COOL_I_RESET (separate switch, off): a zone below its heating
#          target drops its cooling integral. It stops the overcooling too,
#          but costs comfort in hot weather, where a zone dips below its
#          heating target for a step and then needs the cooling it had.
#        HEAT_BOOST_RATE: the heating air above HEAT_DAMPER_MAX (v2's
#          pressure-aware cap) is earned, per zone, at this fraction per step
#          while the heating loop is saturated and the zone still short, and
#          given back at the same rate once the zone reaches its heating
#          target or calls for cooling. A zone that heating at the v1 cap
#          cannot recover gets v2's air within the hour; a zone that is only
#          passing through never sees a loop gain twice v1's.
#   v3b  cooling aim (BAND_AIM_COOL): occupied zones held, and pre-cooled,
#        that fraction of the band below its upper edge instead of BAND_AIM
#        (0.15: 0.45 K below the edge of a 3 K band instead of 1.05 K). The
#        cooling loop tracks its target closely, and every kelvin warmer is
#        less envelope and outside-air load.
#   v3c  hot water (on since v5): supply water at its top temperature whenever heating
#        (HW_T_MIN = HW_T_MAX) and the pump's differential pressure from what
#        the coil with the most air needs to reach the 35 C discharge limit
#        (HW_DP_COIL > 0, a safety factor on its water flow) rather than from
#        the largest heating demand.
#
# v4 over v3a + v3b (screened a week at a time on the TUNE buildings and on
# train; experiments/NOTES.md, "v4"):
#   * heating aim (BAND_AIM_HEAT 0.15): v3b's idea for heating. Occupied
#     zones are held, and pre-heated, 0.15 of the band above its lower edge
#     instead of 0.35: less envelope loss, and less outside air to reheat.
#   * per-zone pre-heat rates (PRE_RATE_ALPHA): v2 timed every zone's pre-heat
#     from one building-wide rate learned from the mean temperature (~3 K/h)
#     while a zone heats at ~10 K/h (median), so pre-heat started near 22:00
#     and then held comfort temperatures, with fans and outside air, through
#     the coldest hours of the night. Each zone now learns its own gross rate
#     from its last overnight recovery. After a weekend or a day off (a
#     setback longer than PRE_SHORT_H) the structure has cooled and zones
#     recover more slowly (cold-climate traces: 8.3 vs 11.7 K/h median), so
#     those mornings keep the building-wide rate.
#   * short-zone guard (SHORT_HOLD_H, SHORT_AFTER_H, SHORT_FRAC): a zone that
#     cannot hold its band (heating flat out and still below it, four hours or
#     more into comfort time) keeps v3's aim and the building-wide pre-heat
#     rate for two comfort days; once a quarter of the zones are short, all
#     are, since zones share walls. In an undersized building in deep cold the
#     lower aim and the later pre-heat cost more comfort than they save: the
#     long early pre-heat also warms the structure the zones then live on.
#   * days off (HOLIDAY_WAIT_H): the schedule knows no holidays, so comfort
#     time runs on one, but nobody comes in. Comfort is scored only while
#     someone is in: an hour into comfort time with num_occupants still at
#     its lowest, the day is run like an empty eco period, until someone
#     arrives or comfort time ends.
#
# v5 over v4 (Kaggle public 2026-12-14: v4 0.01303, v4 + v3c 0.01256;
# screened a week at a time on train and on the TUNE buildings,
# experiments/NOTES.md, "v5"):
#   * v3c on (HW_T_MIN, HW_DP_COIL): with v2's score known, v3c's notebook
#     was 2.1% better than v2 on Kaggle, and v4 + v3c 3.6% better than v4.
#   * deeper setback while the building is empty: RECOVER_FRAC 0.75 (from
#     0.5), ECO_FLOAT_HEAT_K and ECO_FLOAT_COOL_K 5 K (from 3 K). Zones may
#     drift as far as the learned recovery rate can undo in three quarters of
#     the maximum pre-conditioning lead, instead of half of it. Less envelope
#     and outside-air load through every night and weekend; the per-zone
#     pre-heat and pre-cool timing (v4) brings them back for comfort time.
#     RECOVER_FRAC carries most of it: in deep cold the learned rate, not the
#     float cap, bounds the drift.
#   * screened and left off (their switches remain): setback by cycles
#     (NIGHT_CYCLE_K: a charge overshoots the zone air, so cycling saves less
#     outside air than it adds heat), holding the supply air while zones
#     reheat (SAT_MIXED_START: helps alone, not with the cooling float), and
#     aims 0.10 from the band edges (comfort lost on the TUNE buildings).
# --------------------------------------------------------------------------- #

import math
import re
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

# Plant facts from the simulator (smart_control/simulator), not tunables.
MIN_DAMPER = 0.10          # VAV damper floor while the AHU runs
MAX_RECIRC = 0.70          # AHU recirculation cap
MIN_STATIC_PA = 200.0      # static pressure floor while running
# Kelvin of outside-air advantage per pascal before economising beats
# recirculating (COP / (fan_eff * rho * cp)); see baselines/pid_plus.py.
ECON_K_PER_PA = 0.00322
# Reheat coil of every VAV box (the scenario generator writes the same values
# for every building): valve Kv in m^3/h per sqrt(bar), design airflow in m^3/s
# (also reported by the observation, which takes precedence), and the
# discharge-air limit. Used only by the coil-based pump pressure (v3c).
COIL_KV = 0.108
VAV_DESIGN_FLOW = 2.0
MAX_DISCHARGE_K = 308.15
RHO_CP_AIR = 1.2 * 1006.0        # J / (m^3 K)
RHO_CP_WATER = 1000.0 * 4180.0   # J / (m^3 K)
# v5 controller timings (h), not tunables. A charge of the setback cycle moves
# the zone air faster than the structure follows, so the building-wide rates
# are not learned until this long after the last one. An AHU counts as serving
# zones in reheat for this long after the last of them closed its valve, so
# the supply air does not chatter between the two resets.
CYCLE_QUIET_H = 1.0
MIX_HOLD_H = 0.5

_NUM = re.compile(r"(\d+)")


def _num_suffix(name: str) -> int:
    m = _NUM.findall(name)
    return int(m[-1]) if m else 0


# Plausibility limits for decoded readings (K). A reading outside them is a
# sensor fault, not weather or a building property: it is replaced by the last
# good reading of that sensor (see TransferPolicy._sanitize and _control).
ZONE_T_RANGE = (240.0, 345.0)
SETPOINT_RANGE = (260.0, 320.0)
OAT_RANGE = (200.0, 340.0)


class _PI:
    """Vectorised PI with output clamped to [0, 1] and conditional integration."""

    def __init__(self, n: int, kp: float, ki: float):
        self.kp, self.ki = kp, ki
        self.i = np.zeros(n)

    def __call__(self, err: np.ndarray, active: np.ndarray) -> np.ndarray:
        u_unclamped = self.kp * err + self.i
        # Anti-windup: freeze the integrator when the output is saturated in
        # the direction the error pushes, and when the loop has no authority
        # (its air handler is not running).
        sat_hi = (u_unclamped >= 1.0) & (err > 0)
        sat_lo = (u_unclamped <= 0.0) & (err < 0)
        integrate = active & ~sat_hi & ~sat_lo
        self.i = np.clip(np.where(integrate, self.i + self.ki * err, self.i), 0.0, 1.0)
        return np.clip(self.kp * err + self.i, 0.0, 1.0)



# Every tunable constant of the policy, in one place. experiments/tune.py
# searches over (a subset of) these; TransferPolicy(meta, spec, config={...})
# overrides any of them. Plant facts (ventilation floors, actuator ranges) are
# not here: they are properties of the simulator, read from the metadata where
# the metadata carries them.
DEFAULT_CONFIG: dict[str, float] = {
    # Zone loops (per K of error; the integral gain is per 5-minute step).
    # The zones are fast: at full damper a zone can move ~10 K in one step, so
    # the loops are integral-dominated with a small proportional term. Larger
    # proportional gains limit-cycle between full heat and full cool.
    "KP_HEAT": 0.10,
    "KI_HEAT": 0.08,
    "KP_COOL": 0.05,
    "KI_COOL": 0.04,
    # Heating demand h in [0, 1]: the reheat valve opens over [0, VALVE_SPAN],
    # then the damper opens from its floor to HEAT_DAMPER_MAX over the rest
    # (more air at a capped discharge temperature can cool rather than heat a
    # zone in deep cold, hence the cap).
    "VALVE_SPAN": 0.5,
    "HEAT_DAMPER_MAX": 0.5,
    # Pressure-aware cap on top: the heating damper may open further, up to
    # the position that gives HEAT_FLOW_FRAC of the box's design airflow at
    # the AHU's current static pressure (flow ~ damper * sqrt(P / P_design)).
    # Below about half the design flow the coil still holds the 35 C discharge
    # limit, so more air is more heat. 0 = the fixed cap above (v1).
    "HEAT_FLOW_FRAC": 0.5,
    # v3a (on since v4): per-step rate at which a zone earns (heating loop
    # saturated, zone short) and gives back (target reached, or cooling) the
    # heating air above HEAT_DAMPER_MAX. 0 = always all of it (v2).
    "HEAT_BOOST_RATE": 0.1,
    # v3a (on since v4): 1 = a zone past its cooling target drops its heating
    # integral. 0 = off (v2).
    "HEAT_I_RESET": 1.0,
    # 1 = a zone below its heating target drops its cooling integral (not in
    # v3a: it costs comfort in hot weather). 0 = off (v2).
    "COOL_I_RESET": 0.0,
    # Cooling demand c in [0, 1]: the damper opens over [0, COOL_DAMPER_SPAN],
    # the AHU supply air temperature falls over [COOL_SAT_START, 1].
    "COOL_DAMPER_SPAN": 0.7,
    "COOL_SAT_START": 0.0,
    # Where in the comfort band to aim: heating target lo + f*(hi-lo),
    # cooling target hi - f*(hi-lo). 0 = the edge, 0.5 = the middle.
    "BAND_AIM": 0.35,
    # v3b (on since v4): the cooling target's own f (occupied hold and
    # pre-cool); < 0 = BAND_AIM (v2).
    "BAND_AIM_COOL": 0.15,
    # v4: the heating target's own f (occupied hold and pre-heat); < 0 =
    # BAND_AIM (v2). Short zones keep BAND_AIM (SHORT_HOLD_H below).
    "BAND_AIM_HEAT": 0.15,
    # v4: comfort hours with nobody in for this long (h) mean a day off (a
    # holiday the schedule does not know): the building is set back like an
    # empty eco period until someone arrives or comfort hours end. 0 = off (v2).
    "HOLIDAY_WAIT_H": 1.0,
    # Setback depth: during eco hours, hold this far inside the eco band edges
    # (negative = let zones drift past the eco edge; unoccupied, so unscored).
    "ECO_MARGIN_K": 0.3,
    # Extra setback while the building is empty, K beyond the eco hold above.
    # Comfort is scored only while someone is in, so an empty building may
    # drift further and is brought back by the pre-conditioning below. Never
    # past FLOAT_T_MIN / FLOAT_T_MAX (K), and off whenever the num_occupants
    # observation reports anyone in. 0 = hold the eco band as v1 did.
    # The drift is also capped at what the learned net recovery rate can undo
    # in RECOVER_FRAC * (LEAD_MAX_H - LEAD_MARGIN_H) hours, so a building that
    # recovers slowly (deep cold) barely drifts at all.
    # v5: 5 K, 5 K and 0.75 (v2 to v4c: 3 K, 3 K and 0.5).
    "ECO_FLOAT_HEAT_K": 5.0,
    "ECO_FLOAT_COOL_K": 5.0,
    "FLOAT_T_MIN": 283.15,
    "FLOAT_T_MAX": 305.15,
    "RECOVER_FRAC": 0.75,
    # Supply air temperature reset range while cooling (K).
    "SAT_COOL_WARM": 291.0,
    "SAT_COOL_COLD": 285.0,
    # AHU starts when a zone's demand exceeds this.
    "AHU_ON_DEMAND": 0.01,
    # Trim & respond on static pressure (Pa per step).
    "SP_START": 600.0,
    "SP_TRIM": 75.0,
    "SP_RESPOND": 150.0,
    "SP_RESPOND_MAX": 450.0,
    "SP_REQUEST_DAMPER": 0.9,
    # Only cooling dampers request pressure. A zone whose heating demand is at
    # least SP_REQUEST_HEAT requests it too; off (> 1), because more pressure
    # pushes more cold outside air through every zone of the AHU.
    "SP_REQUEST_HEAT": 2.0,
    # Hot water: supply temperature limits (K) and the reset over the largest
    # heating demand, frac = clip(HW_GAIN * h_max - HW_OFFSET, 0, 1).
    # v3c, on since v5: HW_T_MIN = HW_T_MAX, the top temperature whenever
    # heating (v2 to v4: 310 K, reset over the demand).
    "HW_T_MIN": 350.0,
    "HW_T_MAX": 350.0,
    "HW_GAIN": 1.25,
    "HW_OFFSET": 0.1,
    "HW_DP_MIN_FRAC": 0.3,
    "PUMP_ON_VALVE": 0.01,
    # v3c: > 0 = pump pressure from the neediest coil, with this safety factor
    # on its water flow, never below HW_DP_COIL_MIN of the range. 0 = off (v2
    # to v4). On since v5.
    "HW_DP_COIL": 1.25,
    "HW_DP_COIL_MIN": 0.05,
    # Pre-conditioning: learned-rate priors (K/h, 1/h), learning rates, and
    # the lead-time margin and cap (h).
    "R_HEAT0": 2.0,
    "R_COOL0": 1.5,
    "K_LOSS0": 0.02,
    "RATE_ALPHA": 0.05,
    "K_LOSS_ALPHA": 0.02,
    "LEAD_MARGIN_H": 0.5,
    "LEAD_MAX_H": 8.0,
    # v4: per-zone pre-conditioning rates. Each zone's pre-heat (pre-cool) is
    # timed from its own gross rate, learned from how long its last recovery
    # actually took (EMA with this weight), instead of the building-wide rate
    # learned from the mean temperature. 0 = off (building-wide rate only, v2).
    "PRE_RATE_ALPHA": 0.5,
    # ...but only after a short setback (overnight, under this many hours).
    # After a weekend or a day off the structure has cooled (or warmed) too,
    # so the zone recovers more slowly than it did overnight: those mornings
    # keep the building-wide rate, and teach nothing.
    "PRE_SHORT_H": 16.0,
    # ...for pre-cooling too (1), or for pre-heating only (0: pre-cooling keeps
    # the building-wide rate).
    "PRE_COOL": 1.0,
    # v4: a zone found short in comfort hours (heating flat out, still below
    # its band) keeps BAND_AIM for its heating target and the building-wide
    # pre-heat rate for this many comfort hours. Such a zone cannot hold its
    # band (deep cold, a small coil): aiming lower costs it comfort, and the
    # long early pre-heat of the building-wide rate also warms the structure
    # it then lives on all day. 0 = off (v2). 26 h = two comfort days.
    "SHORT_HOLD_H": 26.0,
    # A zone counts as short only this long (h) after comfort time starts: a
    # slow morning recovery (after a weekend) is not a zone that cannot hold.
    "SHORT_AFTER_H": 4.0,
    # Once this share of the zones is short, every zone is: zones share walls,
    # and a cooler neighbour draws heat from a zone that already lacks it.
    # 0 = each zone on its own.
    "SHORT_FRAC": 0.25,
    # v5: setback by cycles. Outside comfort time, with nobody in, a zone that
    # is not pre-conditioning is no longer held at its setback limit by its PI:
    # its AHU starts only once one of them drifts NIGHT_CYCLE_K / 2 past its
    # limit, each of them still short of NIGHT_CYCLE_K / 2 inside it is then
    # heated flat out until it gets there, and the AHU stops. 0 = off (v4,
    # and v5: screened and rejected, experiments/NOTES.md).
    "NIGHT_CYCLE_K": 0.0,
    # ...for cooling too (1), or for heating only (0).
    "NIGHT_CYCLE_COOL": 0.0,
    # v5: an AHU serving zones in reheat neither cools its supply air nor
    # economises below the mixed air at the recirculation cap until its
    # hottest zone's cooling demand passes this (the damper takes the load
    # first). 0 = off: the reset starts at COOL_SAT_START (v4, and v5: it
    # helps alone but not with v5's cooling float, experiments/NOTES.md).
    "SAT_MIXED_START": 0.0,
}


class TransferPolicy:
    """Zone PI + AHU reset + hot-water reset + learned pre-heat/pre-cool."""

    name = "transfer"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        config: Mapping[str, float] | None = None,
    ) -> None:
        unknown = set(config or {}) - set(DEFAULT_CONFIG)
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        for key, value in self.config.items():
            setattr(self, key, float(value))
        md = building_meta_data
        self.metadata = md
        self.action_spec = action_spec
        self.n_discrete = int(md["n_discrete_action"])
        self.n_continuous = int(md["n_continuous_action"])
        names = list(md["observation_field_names"])
        fidx = {n: i for i, n in enumerate(names)}
        norm = md.get("observation_normalization_metadata", {}) or {}

        def nconst(key, mean, std):
            c = norm.get(key)
            return (float(c["sample_mean"]), float(c["sample_std"])) if c else (mean, std)

        self._zt_mean, self._zt_std = nconst("zone_air_temperature_sensor", 295.0, 5.0)
        self._oat_mean, self._oat_std = nconst("outside_air_temperature_sensor", 295.0, 10.0)

        # ---------------- AHUs (action order == numeric ahu_N order) --------
        self.temp_idx = list(md["temp_indices"])
        K = len(self.temp_idx)
        self.K = K
        press = list(md["pressure_indices"])
        water = list(md["water_indices"])
        self.water_temp_idx = water[0] if water else None
        self.water_dp_idx = None
        if len(press) > K:
            # The water-loop differential pressure sits next to the water
            # temperature in the action layout; the rest are per-AHU.
            cand = [p for p in press if self.water_temp_idx is not None
                    and abs(p - self.water_temp_idx) == 1]
            self.water_dp_idx = cand[0] if cand else press[-1]
            press = [p for p in press if p != self.water_dp_idx]
        self.press_idx = press[:K]
        extra_press = press[K:]
        self.recirc_idx = list(md["recirculation_indices"])[:K]

        ahu_ids = sorted(md["ahu_zone_assignments"].keys(), key=_num_suffix)[:K]
        self.ahu_ids = ahu_ids

        # ---------------- zones ↔ VAVs ↔ AHUs -------------------------------
        zai = md["zone_action_indices"]
        zones = []  # (vav, ahu_k)
        for k, aid in enumerate(ahu_ids):
            for room in md["ahu_zone_assignments"][aid]:
                vav = room.replace("room_", "VAV_")
                if vav in zai:
                    zones.append((vav, k))
        served = {v for v, _ in zones}
        for vav in zai:  # any box not listed under an AHU: attach to AHU 0
            if vav not in served:
                zones.append((vav, 0))
        self.zone_ids = [v for v, _ in zones]
        self.zone_ahu = np.array([k for _, k in zones], dtype=int)
        Z = len(zones)
        self.Z = Z
        self.damper_idx = np.array(
            [zai[v].get("supply_air_damper_percentage_command", -1) for v in self.zone_ids])
        self.reheat_idx = np.array(
            [zai[v].get("reheat_valve_percentage_command", -1) for v in self.zone_ids])

        def zfield(v, suffix):
            return fidx.get(f"{v}_{suffix}", -1)

        self.obs_zt = np.array([zfield(v, "zone_air_temperature_sensor") for v in self.zone_ids])
        self.obs_hsp = np.array(
            [zfield(v, "zone_air_heating_temperature_setpoint_sensor") for v in self.zone_ids])
        self.obs_csp = np.array(
            [zfield(v, "zone_air_cooling_temperature_setpoint_sensor") for v in self.zone_ids])
        self.obs_oat = [fidx.get(f"ahs_{a}_outside_air_temperature_sensor", -1) for a in ahu_ids]
        self.obs_vflow = np.array(
            [zfield(v, "supply_air_flowrate_setpoint") for v in self.zone_ids])
        self.i_sws = fidx.get("hws_supply_water_temperature_sensor", -1)
        self.ahu_masks = [self.zone_ahu == k for k in range(K)]

        # ---------------- time / schedule -----------------------------------
        self.i_hs, self.i_hc = fidx.get("hod_sin_000", -1), fidx.get("hod_cos_000", -1)
        self.i_ds, self.i_dc = fidx.get("dow_sin_000", -1), fidx.get("dow_cos_000", -1)
        self.i_now = fidx.get("comfort_mode_now", -1)
        self.i_soon = fidx.get("comfort_mode_soon", -1)
        self.i_occ = fidx.get("num_occupants", -1)  # raw head count, building total
        self.morning = float(md.get("morning_start_hour", 6))
        self.evening = float(md.get("evening_start_hour", 19))
        cw = md.get("comfort_temp_window") or (294.0, 297.0)
        ew = md.get("eco_temp_window") or (289.0, 298.0)
        self.comfort_lo, self.comfort_hi = float(cw[0]), float(cw[1])
        self.eco_lo, self.eco_hi = float(ew[0]), float(ew[1])

        # ---------------- actuator native ranges (from the metadata) --------
        anm = md.get("action_normalization_metadata", {}) or {}

        def native_range(suffix, lo, hi):
            for key, v in anm.items():
                if key.endswith(suffix):
                    return float(v["min_native_value"]), float(v["max_native_value"])
            return lo, hi

        self.sat_lo, self.sat_hi = native_range("supply_air_temperature_setpoint", 285.0, 305.0)
        self.sp_lo, self.sp_hi = native_range("supply_air_static_pressure_setpoint", 0.0, 2000.0)
        self.hw_lo, self.hw_hi = native_range("supply_water_temperature_setpoint", 310.0, 350.0)
        self.dp_lo, self.dp_hi = native_range("differential_pressure_setpoint", 0.0, 20.0)

        # ---------------- every continuous slot gets a writer ---------------
        written = set(self.temp_idx) | set(self.press_idx) | set(self.recirc_idx)
        written |= {i for i in (self.water_temp_idx, self.water_dp_idx) if i is not None}
        written |= {int(i) for i in self.damper_idx if i >= 0}
        written |= {int(i) for i in self.reheat_idx if i >= 0}
        # Anything we do not understand is parked at its minimum, explicitly.
        self.unknown_idx = sorted(set(range(self.n_continuous)) - written) + extra_press
        self.ahu_run_didx = list(range(min(K, self.n_discrete)))
        self.pump_didx = self.n_discrete - 1 if self.n_discrete > K else None

        # ---------------- robustness ----------------------------------------
        self.n_obs = len(names)
        # Last finite value of every observation field; the clock fields are
        # not carried forward (a stale clock is advanced instead, in _clock).
        self._obs_good = np.full(self.n_obs, np.nan)
        self._fill = np.ones(self.n_obs, dtype=bool)
        for i in (self.i_hs, self.i_hc, self.i_ds, self.i_dc):
            if i >= 0:
                self._fill[i] = False
        self.n_bad_obs = 0    # steps whose observation needed repair
        self.n_fallback = 0   # steps answered by the fallback action
        self._last_action = None

        self._reset_state()

    def _reset_state(self) -> None:
        """Controller memory, as at the start of an episode."""
        Z, K = self.Z, self.K
        self.pi_heat = _PI(Z, self.KP_HEAT, self.KI_HEAT)
        self.pi_cool = _PI(Z, self.KP_COOL, self.KI_COOL)
        self.sp = np.full(K, self.SP_START)
        self.ahu_on = np.zeros(K, dtype=bool)
        self.r_heat = self.R_HEAT0
        self.r_cool = self.R_COOL0
        self.k_loss = self.K_LOSS0
        self.prev_tmean = None
        self.prev_mode = None  # "heat", "cool", "float"
        self.preheat = np.zeros(Z, dtype=bool)
        self.precool = np.zeros(Z, dtype=bool)
        self.heat_boost = np.zeros(Z)  # v3a: share of the extra heating air earned
        self.empty_h = 0.0  # v4: hours of comfort time with nobody in, so far today
        self.occ_min = math.inf  # v4: lowest occupancy reading seen (= nobody in)
        self.setback_h = math.inf  # v4: hours since comfort time last ran
        # v4: per-zone gross pre-heat / pre-cool rates (K/h; NaN = not learned
        # yet) and the recovery under way: start temperature (NaN = none),
        # hours since, and the integral of the outside-air gap (K h).
        self.g_heat = np.full(Z, np.nan)
        self.g_cool = np.full(Z, np.nan)
        self.rec_h = [np.full(Z, np.nan), np.zeros(Z), np.zeros(Z)]
        self.rec_c = [np.full(Z, np.nan), np.zeros(Z), np.zeros(Z)]
        self.short_h = np.zeros(Z)  # v4: comfort hours left of each zone's short guard
        # v5: zones being charged by the setback cycle (heating, cooling), hours
        # since the last charge, and hours since each AHU last served a zone in
        # reheat (inf = never).
        self.nc_heat = np.zeros(Z, dtype=bool)
        self.nc_cool = np.zeros(Z, dtype=bool)
        self.nc_quiet_h = math.inf
        self.mix_h = np.full(K, math.inf)
        self._T_last = np.full(Z, np.nan)
        self._oat_last = None
        self._clock_last = None

    def _state_ok(self) -> bool:
        return bool(np.isfinite(self.pi_heat.i).all() and np.isfinite(self.pi_cool.i).all()
                    and np.isfinite(self.sp).all() and np.isfinite(self.heat_boost).all()
                    and math.isfinite(self.r_heat) and math.isfinite(self.r_cool)
                    and math.isfinite(self.k_loss) and math.isfinite(self.empty_h)
                    and not np.isinf(self.g_heat).any() and not np.isinf(self.g_cool).any()
                    and np.isfinite(self.short_h).all()
                    and not math.isnan(self.nc_quiet_h) and not np.isnan(self.mix_h).any()
                    and all(not np.isinf(a).any() for a in self.rec_h + self.rec_c)
                    and (self.prev_tmean is None or math.isfinite(self.prev_tmean)))

    # ------------------------------------------------------------------ utils
    def _temp(self, raw: np.ndarray, mean: float, std: float) -> np.ndarray:
        """Kelvin from a field that may be normalised or raw.

        The observation mixes both (zone temperatures are normalised, setpoint
        sensors and AHU fields are raw). A value above 100 cannot be a
        normalised temperature, so decode by value rather than by name.
        """
        raw = np.asarray(raw, dtype=float)
        return np.where(raw > 100.0, raw, raw * std + mean)

    @staticmethod
    def _norm(x: float, lo: float, hi: float) -> float:
        """Native value -> [-1, 1] action."""
        return float(np.clip(2.0 * (x - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    @staticmethod
    def _angle(s: float, c: float) -> float:
        a = math.atan2(s, c)
        return a + 2 * math.pi if a < 0 else a

    def _clock(self, obs) -> tuple[float, int]:
        if self.i_hs < 0 or self.i_ds < 0:
            return 12.0, 0
        hs, hc = float(obs[self.i_hs]), float(obs[self.i_hc])
        ds, dc = float(obs[self.i_ds]), float(obs[self.i_dc])
        vals = (hs, hc, ds, dc)
        ok = (all(math.isfinite(v) and abs(v) <= 1.5 for v in vals)
              and hs * hs + hc * hc > 0.25 and ds * ds + dc * dc > 0.25)
        if not ok:
            # A broken clock reading: advance the last good one by one step.
            if self._clock_last is None:
                return 12.0, 0
            hour, dow = self._clock_last
            hour += 5.0 / 60.0
            if hour >= 24.0:
                hour, dow = hour - 24.0, (dow + 1) % 7
            self._clock_last = (hour, dow)
            return hour, dow
        hour = self._angle(hs, hc) / (2 * math.pi) * 24.0
        dow = int(round(self._angle(ds, dc) / (2 * math.pi) * 7.0)) % 7
        self._clock_last = (hour, dow)
        return hour, dow  # dow: Monday = 0

    def _hours_to_comfort(self, hour: float, dow: int, now: bool, soon: bool) -> float:
        """Hours until the next comfort period (0 if in one now)."""
        if now:
            return 0.0
        best = math.inf
        for d in range(8):
            day = (dow + d) % 7
            if day >= 5:
                continue
            start = d * 24.0 + self.morning - hour
            if start > 0:  # the next start strictly in the future
                best = start
                break
        if soon:
            best = min(best, 1.0)
        elif best <= 1.0:
            # The schedule says within the hour but the environment says not
            # (a holiday, or our clock reading is off): trust the flag.
            best = 1.0 + 1e-3
        return best

    # ------------------------------------------------------------- learning
    def _learn(self, tmean: float, oat: float, mode: str, dt_h: float = 5 / 60) -> None:
        if self.prev_tmean is not None and self.prev_mode == mode:
            rate = (tmean - self.prev_tmean) / dt_h  # K/h
            gap = tmean - oat
            if mode == "float" and abs(gap) > 3.0:
                k = -rate / gap
                if 0.0 < k < 0.5:
                    self.k_loss += self.K_LOSS_ALPHA * (k - self.k_loss)
            elif mode == "heat":
                gross = rate + self.k_loss * max(0.0, gap)
                if gross > 0:
                    self.r_heat += self.RATE_ALPHA * (gross - self.r_heat)
            elif mode == "cool":
                gross = -rate + self.k_loss * max(0.0, -gap)
                if gross > 0:
                    self.r_cool += self.RATE_ALPHA * (gross - self.r_cool)
        self.k_loss = float(np.clip(self.k_loss, 0.002, 0.2))
        self.r_heat = float(np.clip(self.r_heat, 0.3, 10.0))
        self.r_cool = float(np.clip(self.r_cool, 0.3, 10.0))
        self.prev_tmean, self.prev_mode = tmean, mode

    def _learn_recovery(self, rec, g, sign, T, gap, reached, close, start,
                        dt_h=5 / 60) -> None:
        """Per-zone recovery bookkeeping for one direction (sign +1 heat, -1 cool).

        rec = [start temperature, hours, integral of gap]. A recovery starts
        where ``start``; it ends where ``reached`` (the zone got to its target)
        or ``close`` (comfort time began first). At the end, the zone's gross
        rate is its mean net rate over the recovery plus the envelope loss the
        building-wide k_loss puts on the mean gap, folded into ``g`` (EMA).
        """
        t0, hours, gap_int = rec
        run = np.isfinite(t0)
        hours[run] += dt_h
        gap_int[run] += np.maximum(gap[run], 0.0) * dt_h
        end = run & (reached | close)
        if end.any():
            rise = sign * (T - np.where(run, t0, T))
            ok = end & (rise > 0.2) & (hours > 0)
            if ok.any():
                gross = rise[ok] / hours[ok] + self.k_loss * gap_int[ok] / hours[ok]
                gross = np.clip(gross, 0.3, 20.0)
                old = g[ok]
                g[ok] = np.where(np.isfinite(old),
                                 old + self.PRE_RATE_ALPHA * (gross - old), gross)
            t0[end] = np.nan
        new = start & ~np.isfinite(t0)
        t0[new] = T[new]
        hours[new] = 0.0
        gap_int[new] = 0.0

    def _coil_dp_frac(self, obs, damper, valve, t_in, t_water) -> float:
        """Pump pressure, as a fraction of its range, for the coil needing the most water.

        A fully open coil passes RHO_CP_WATER * COIL_KV * sqrt(dp_bar) / 3600 W/K
        of water. To take air from t_in to the discharge limit with water at
        t_water it needs (effectiveness = water / air capacity rate below 1)
        C_w >= RHO_CP_AIR * flow * (limit - t_in) / (t_water - t_in), with
        flow = damper * design flow * sqrt(P / P_design) as in the VAV model.
        """
        heat = (valve > self.PUMP_ON_VALVE) & np.isfinite(t_in)
        if not heat.any():
            return float(self.HW_DP_COIL_MIN)
        vflow = np.full(self.Z, VAV_DESIGN_FLOW)
        ok = self.obs_vflow >= 0
        if ok.any():
            seen = obs[self.obs_vflow[ok]]
            vflow[ok] = np.where(np.isfinite(seen) & (seen > 0.05) & (seen < 20.0),
                                 seen, VAV_DESIGN_FLOW)
        p_ratio = np.maximum(self.sp[self.zone_ahu], MIN_STATIC_PA) / max(self.sp_hi, 1.0)
        flow = damper * vflow * np.sqrt(p_ratio)
        lift = MAX_DISCHARGE_K - t_in[heat]
        head = t_water - t_in[heat]
        if (head <= np.maximum(lift, 0.0) + 1.0).any():
            return 1.0  # the water cannot reach the limit at all: full flow
        need = RHO_CP_AIR * flow[heat] * np.clip(lift, 0.0, None) / head
        c_w = self.HW_DP_COIL * float(need.max())
        dp_bar = (c_w * 3600.0 / (RHO_CP_WATER * COIL_KV)) ** 2
        frac = (dp_bar - self.dp_lo) / max(self.dp_hi - self.dp_lo, 1e-6)
        return float(np.clip(frac, self.HW_DP_COIL_MIN, 1.0))

    # ------------------------------------------------------------- control
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Never raises: a fault falls back to the last good action."""
        try:
            act = self._control(self._sanitize(obs))
            self._last_action = act
        except Exception as err:  # noqa: BLE001 - one bad step must not end the episode
            self.n_fallback += 1
            if self.n_fallback == 1:
                warnings.warn(f"TransferPolicy: fallback action after {err!r}", RuntimeWarning)
            act = self._last_action or self._safe_action()
        if not self._state_ok():
            self._reset_state()
        return {k: v.copy() for k, v in act.items()}

    def _sanitize(self, obs) -> np.ndarray:
        """Right length, and every non-finite field replaced by its last finite value
        (NaN if it never had one; the decoders treat that as missing)."""
        x = np.asarray(obs, dtype=float).ravel()
        if x.size != self.n_obs:
            y = np.full(self.n_obs, np.nan)
            n = min(x.size, self.n_obs)
            y[:n] = x[:n]
            x = y
        bad = ~np.isfinite(x)
        if bad.any():
            self.n_bad_obs += 1
            x = x.copy()
            fill = bad & self._fill
            x[fill] = self._obs_good[fill]
        self._obs_good[~bad] = x[~bad]
        return x

    def _safe_action(self) -> dict[str, np.ndarray]:
        """Mid-range everything, fans and pump on: used only before any good step."""
        cont = np.zeros(self.n_continuous, dtype=np.float32)
        for i in self.recirc_idx:
            cont[i] = 2.0 * MAX_RECIRC - 1.0
        for i in self.unknown_idx:
            cont[i] = -1.0
        return {"continuous_action": cont,
                "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def _control(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        Z, K = self.Z, self.K
        cont = np.full(self.n_continuous, np.nan, dtype=np.float32)
        disc = np.zeros(self.n_discrete, dtype=np.int32)

        # ---- read --------------------------------------------------------
        T = np.where(self.obs_zt >= 0,
                     self._temp(obs[np.maximum(self.obs_zt, 0)], self._zt_mean, self._zt_std),
                     np.nan)
        good = np.isfinite(T) & (T > ZONE_T_RANGE[0]) & (T < ZONE_T_RANGE[1])
        if not good.all():
            # Faulty or missing sensor: last good reading, else the zones'
            # mean, else the middle of the comfort band (no demand either way).
            T = np.where(good, T, self._T_last)
            miss = ~np.isfinite(T)
            if miss.any():
                T[miss] = (T[good].mean() if good.any()
                           else 0.5 * (self.comfort_lo + self.comfort_hi))
        self._T_last = T.copy()
        now = None
        if self.i_now >= 0 and math.isfinite(obs[self.i_now]):
            now = bool(obs[self.i_now] > 0.5)
        soon = bool(self.i_soon >= 0 and math.isfinite(obs[self.i_soon])
                    and obs[self.i_soon] > 0.5)
        hour, dow = self._clock(obs)
        if now is None:
            now = dow < 5 and self.morning <= hour < self.evening
        lo_default = self.comfort_lo if now else self.eco_lo
        hi_default = self.comfort_hi if now else self.eco_hi
        lo = np.where(self.obs_hsp >= 0, self._temp(obs[np.maximum(self.obs_hsp, 0)],
                                                   self._zt_mean, self._zt_std), lo_default)
        hi = np.where(self.obs_csp >= 0, self._temp(obs[np.maximum(self.obs_csp, 0)],
                                                   self._zt_mean, self._zt_std), hi_default)
        bad = ~(hi > lo) | ~(lo > SETPOINT_RANGE[0]) | ~(hi < SETPOINT_RANGE[1])
        lo = np.where(bad, lo_default, lo)
        hi = np.where(bad, hi_default, hi)
        oats = [v for v in (self._temp(obs[i], self._oat_mean, self._oat_std).item()
                            for i in self.obs_oat if i >= 0)
                if OAT_RANGE[0] < v < OAT_RANGE[1]]
        if oats:
            oat = float(np.median(oats))
            self._oat_last = oat
        else:
            oat = self._oat_last if self._oat_last is not None else float(np.mean(T))

        # ---- occupancy ---------------------------------------------------
        # num_occupants is the building's raw head count. A missing field
        # defers to the schedule; an unreadable one counts as occupied.
        occ = float(obs[self.i_occ]) if self.i_occ >= 0 else 0.0
        empty = math.isfinite(occ) and occ < 0.5
        # Day off: comfort hours, yet nobody has come in for HOLIDAY_WAIT_H.
        # Comfort is scored only while someone is in, so the day is run like
        # an empty eco period; the first arrival ends it at once. "Nobody" is
        # the lowest reading seen so far (nights are empty), so a rescaled
        # occupancy field (n - c) / (c + 1) cannot fake a day off.
        holiday = False
        if math.isfinite(occ):
            self.occ_min = min(self.occ_min, occ)
        nobody = empty and occ <= self.occ_min + 1e-3
        if self.HOLIDAY_WAIT_H > 0 and now and self.i_occ >= 0 and nobody:
            self.empty_h += 5.0 / 60.0
            holiday = self.empty_h >= self.HOLIDAY_WAIT_H
        else:
            self.empty_h = 0.0
        if holiday:
            # The setpoint sensors still show the comfort band: use the eco band.
            lo = np.full(Z, self.eco_lo)
            hi = np.full(Z, self.eco_hi)
            soon = False  # the schedule's flag knows no holidays

        # ---- targets -----------------------------------------------------
        aim_h = self.BAND_AIM if self.BAND_AIM_HEAT < 0 else self.BAND_AIM_HEAT
        aim_c = self.BAND_AIM if self.BAND_AIM_COOL < 0 else self.BAND_AIM_COOL
        # Short zones (v4) keep BAND_AIM and the building-wide pre-heat rate.
        guard = self.short_h > 0
        if self.SHORT_FRAC > 0 and Z and guard.mean() >= self.SHORT_FRAC:
            guard = np.ones(Z, dtype=bool)
        if guard.any():
            aim_h = np.where(guard, self.BAND_AIM, aim_h)
        c_heat = self.comfort_lo + aim_h * (self.comfort_hi - self.comfort_lo)
        c_cool = self.comfort_hi - aim_c * (self.comfort_hi - self.comfort_lo)
        if now and not holiday:
            width = hi - lo
            t_heat = lo + aim_h * width
            t_cool = hi - aim_c * width
            self.setback_h = 0.0
            if self.PRE_RATE_ALPHA > 0:
                none, every = np.zeros(Z, dtype=bool), np.ones(Z, dtype=bool)
                self._learn_recovery(self.rec_h, self.g_heat, 1.0, T, T - oat, none, every, none)
                self._learn_recovery(self.rec_c, self.g_cool, -1.0, T, oat - T, none, every, none)
            self.preheat[:] = False
            self.precool[:] = False
        else:
            # Setback with a safety floor at the eco band edges.
            t_heat = lo + self.ECO_MARGIN_K
            t_cool = hi - self.ECO_MARGIN_K
            # Net recovery rates (K/h) toward the comfort targets: the
            # building's, or (v4) each zone's own once it has recovered once.
            self.setback_h += 5.0 / 60.0
            per_zone = self.PRE_RATE_ALPHA > 0 and self.setback_h < self.PRE_SHORT_H
            g_h, g_c = self.r_heat, self.r_cool
            if per_zone:
                g_h = np.where(np.isfinite(self.g_heat) & ~guard, self.g_heat, self.r_heat)
                if self.PRE_COOL > 0:
                    g_c = np.where(np.isfinite(self.g_cool), self.g_cool, self.r_cool)
            net_h = np.maximum(0.3, g_h - self.k_loss * np.maximum(0.0, c_heat - oat))
            net_c = np.maximum(0.3, g_c - self.k_loss * max(0.0, oat - c_cool))
            # Empty building: drift further, but no further than the absolute
            # bounds and what can be recovered in a fraction of the maximum
            # lead time.
            if empty:
                window = self.RECOVER_FRAC * max(0.0, self.LEAD_MAX_H - self.LEAD_MARGIN_H)
                floor_h = np.maximum(self.FLOAT_T_MIN, c_heat - window * net_h)
                ceil_c = np.minimum(self.FLOAT_T_MAX, c_cool + window * net_c)
                t_heat = t_heat - np.clip(
                    np.minimum(self.ECO_FLOAT_HEAT_K, t_heat - floor_h), 0.0, None)
                t_cool = t_cool + np.clip(
                    np.minimum(self.ECO_FLOAT_COOL_K, ceil_c - t_cool), 0.0, None)
            # Pre-conditioning: start each zone early enough to arrive at the
            # comfort target when comfort begins, from its own deficit, the
            # learned recovery rate and the outside temperature.
            h2c = self._hours_to_comfort(hour, dow, now and not holiday, soon)
            d_heat = c_heat - T
            d_cool = T - c_cool
            lead_h = np.clip(d_heat / net_h, 0, self.LEAD_MAX_H) + self.LEAD_MARGIN_H
            lead_c = np.clip(d_cool / net_c, 0, self.LEAD_MAX_H) + self.LEAD_MARGIN_H
            # Latch once started, so a zone does not drop out mid-recovery.
            start_h = (d_heat > 0) & (h2c <= lead_h) & ~self.preheat
            start_c = (d_cool > 0) & (h2c <= lead_c) & ~self.precool
            self.preheat |= start_h
            self.precool |= start_c
            cancel = h2c > self.LEAD_MAX_H + self.LEAD_MARGIN_H
            if cancel:
                self.preheat[:] = False
                self.precool[:] = False
            if self.PRE_RATE_ALPHA > 0:
                if cancel or not per_zone:  # cut short, or after a long setback
                    self.rec_h[0][:] = np.nan
                    self.rec_c[0][:] = np.nan
                else:
                    none = np.zeros(Z, dtype=bool)
                    self._learn_recovery(self.rec_h, self.g_heat, 1.0, T, T - oat,
                                         T >= c_heat - 0.1, none, start_h)
                    self._learn_recovery(self.rec_c, self.g_cool, -1.0, T, oat - T,
                                         T <= c_cool + 0.1, none, start_c)
            t_heat = np.where(self.preheat, c_heat, t_heat)
            t_cool = np.where(self.precool, c_cool, t_cool)

        # ---- setback by cycles (v5) --------------------------------------
        # A running AHU puts every zone it serves on at least the damper floor
        # of mixed air, 30% of it outside air: in the cold most of the gas that
        # holds the setback heats that air, much of it through zones that need
        # no heat. So with nobody in, the zones that are not pre-conditioning
        # drift: an AHU starts only once one of them is NIGHT_CYCLE_K / 2 past
        # its setback limit, each of them still short of NIGHT_CYCLE_K / 2
        # inside it is then driven flat out until it gets there (the heat
        # still goes in at the discharge limit), and the AHU stops. The zones
        # of an AHU charge together, so the floor air runs only while they do.
        half = 0.5 * self.NIGHT_CYCLE_K
        cycle = half > 0 and empty and not (now and not holiday)
        if cycle:
            free = ~self.preheat
            self.nc_heat &= free & (T < t_heat + half)
            want = self.nc_heat | (free & (T < t_heat - half))
            trig = np.bincount(self.zone_ahu, weights=want.astype(float), minlength=K) > 0
            self.nc_heat |= free & (T < t_heat + half) & trig[self.zone_ahu]
        else:
            self.nc_heat[:] = False
        if cycle and self.NIGHT_CYCLE_COOL > 0:
            free = ~self.precool
            self.nc_cool &= free & (T > t_cool - half)
            want = self.nc_cool | (free & (T > t_cool + half))
            trig = np.bincount(self.zone_ahu, weights=want.astype(float), minlength=K) > 0
            self.nc_cool |= free & (T > t_cool - half) & trig[self.zone_ahu]
        else:
            self.nc_cool[:] = False

        # ---- zone loops --------------------------------------------------
        ahu_running = self.ahu_on[self.zone_ahu]
        e_heat = t_heat - T
        e_cool = T - t_cool
        if self.HEAT_I_RESET > 0:
            # Past its cooling target a zone needs no reheat: drop the heating
            # integral rather than keep it parked for the way back down.
            self.pi_heat.i[e_cool > 0] = 0.0
        if self.COOL_I_RESET > 0:
            self.pi_cool.i[e_heat > 0] = 0.0
        # A loop with no demand yet must still be allowed to integrate, or the
        # AHU (started by demand) would never start; demand itself starts it.
        u_h = self.pi_heat(e_heat, ahu_running | (e_heat > 0))
        u_c = self.pi_cool(e_cool, ahu_running | (e_cool > 0))
        if cycle:
            # Cycled zones: flat out while charging, nothing otherwise. Their
            # integrals stay empty for when pre-heat or comfort time begins.
            free = ~self.preheat
            self.pi_heat.i[free] = 0.0
            u_h = np.where(free, self.nc_heat.astype(float), u_h)
            if self.NIGHT_CYCLE_COOL > 0:
                free = ~self.precool
                self.pi_cool.i[free] = 0.0
                u_c = np.where(free, self.nc_cool.astype(float), u_c)
        # Never heat and cool one zone at once.
        u_h = np.where(u_c > 0, 0.0, u_h)
        if self.SHORT_HOLD_H > 0 and now and not holiday:
            # Short: heating flat out, yet below the band, well after the
            # morning recovery. The guard counts down in comfort hours only,
            # so it outlasts nights and weekends.
            self.short_h = np.maximum(self.short_h - 5.0 / 60.0, 0.0)
            if hour >= self.morning + self.SHORT_AFTER_H:
                self.short_h[(u_h >= 1.0) & (T < lo)] = self.SHORT_HOLD_H

        span = min(max(self.VALVE_SPAN, 0.05), 0.95)
        valve = np.clip(u_h / span, 0.0, 1.0)
        heat_cap = np.full(Z, self.HEAT_DAMPER_MAX)
        if self.HEAT_FLOW_FRAC > 0 and self.sp_hi > 0:
            p_ratio = np.maximum(self.sp[self.zone_ahu], MIN_STATIC_PA) / self.sp_hi
            boost = np.maximum(heat_cap, np.minimum(1.0, self.HEAT_FLOW_FRAC / np.sqrt(p_ratio)))
            if self.HEAT_BOOST_RATE > 0:
                # The extra air is earned by a zone the base cap cannot heat
                # (loop saturated, still short) and given back once it is not.
                short = (u_h >= 1.0) & (e_heat > 0)
                done = (e_heat <= 0) | (u_c > 0)
                step = np.where(short, self.HEAT_BOOST_RATE,
                                np.where(done, -self.HEAT_BOOST_RATE, 0.0))
                self.heat_boost = np.clip(self.heat_boost + step, 0.0, 1.0)
                boost = heat_cap + (boost - heat_cap) * self.heat_boost
            heat_cap = boost
        heat_damper = MIN_DAMPER + (heat_cap - MIN_DAMPER) * np.clip(
            (u_h - span) / (1.0 - span), 0, 1)
        cool_damper = MIN_DAMPER + (1.0 - MIN_DAMPER) * np.clip(u_c / self.COOL_DAMPER_SPAN, 0, 1)
        damper = np.maximum(heat_damper, cool_damper)

        # ---- AHUs --------------------------------------------------------
        new_on = np.zeros(K, dtype=bool)
        supply = np.full(K, np.nan)  # air leaving each running AHU (K), for the coils
        for k in range(K):
            m = self.ahu_masks[k]
            if not m.any():
                cont[self.temp_idx[k]] = 1.0
                cont[self.press_idx[k]] = -1.0
                cont[self.recirc_idx[k]] = 1.0
                continue
            uh, uc = u_h[m], u_c[m]
            # v5: hours since a zone of this AHU last had its reheat valve open.
            if (valve[m] > self.PUMP_ON_VALVE).any():
                self.mix_h[k] = 0.0
            else:
                self.mix_h[k] += 5.0 / 60.0
            demand = max(uh.max(), uc.max())
            on = demand > self.AHU_ON_DEMAND or (self.ahu_on[k] and demand > 0.0)
            new_on[k] = on
            if not on:
                # A setback-cycle charge (v5) starts at the pressure floor:
                # heating asks for no pressure, and floor air is what it saves.
                self.sp[k] = MIN_STATIC_PA if cycle else self.SP_START
                cont[self.temp_idx[k]] = 1.0
                cont[self.press_idx[k]] = -1.0
                cont[self.recirc_idx[k]] = 1.0
                continue
            # Supply air temperature: reset from the hottest zone's demand.
            ucmax = float(uc.max())
            t_ret = float(T[m].mean())
            econ = False
            if ucmax > 0:
                start, warm = self.COOL_SAT_START, self.SAT_COOL_WARM
                guard = self.SAT_MIXED_START > 0 and self.mix_h[k] < MIX_HOLD_H
                if guard:
                    # v5: zones of this AHU are in reheat, and every kelvin
                    # taken off their supply air, by the cooling coil or by
                    # more outside air, comes back as reheat. Until the cooling
                    # demand passes SAT_MIXED_START (dampers first), the air
                    # stays as it mixes at the recirculation cap.
                    start = max(start, self.SAT_MIXED_START)
                    mixed = MAX_RECIRC * t_ret + (1.0 - MAX_RECIRC) * oat
                    warm = min(self.sat_hi, max(warm, mixed))
                x = np.clip((ucmax - start) / max(1.0 - start, 1e-6), 0, 1)
                sat = warm - (warm - self.SAT_COOL_COLD) * float(x)
                econ = not guard or float(x) > 0.0
            else:
                sat = self.sat_hi  # heating only: no mechanical cooling
            cont[self.temp_idx[k]] = self._norm(sat, self.sat_lo, self.sat_hi)
            # Static pressure: trim & respond on cooling damper requests.
            req = int(((cool_damper[m] >= self.SP_REQUEST_DAMPER)
                       | (u_h[m] >= self.SP_REQUEST_HEAT)).sum())
            if req:
                self.sp[k] += min(self.SP_RESPOND * req, self.SP_RESPOND_MAX)
            else:
                self.sp[k] -= self.SP_TRIM
            self.sp[k] = float(np.clip(self.sp[k], MIN_STATIC_PA, self.sp_hi))
            cont[self.press_idx[k]] = self._norm(self.sp[k], self.sp_lo, self.sp_hi)
            # Recirculation: cap unless cooling and outside air is cool enough.
            recirc = MAX_RECIRC
            if econ and t_ret - oat > self.sp[k] * ECON_K_PER_PA:
                f_out = (t_ret - sat) / max(t_ret - oat, 1e-3)
                recirc = float(np.clip(1.0 - f_out, 0.0, MAX_RECIRC))
            cont[self.recirc_idx[k]] = 2.0 * recirc - 1.0
            supply[k] = min(recirc * t_ret + (1.0 - recirc) * oat, sat)
        self.ahu_on = new_on
        for k in range(min(K, len(self.ahu_run_didx))):
            disc[self.ahu_run_didx[k]] = int(new_on[k])

        # Zones on a stopped AHU: park at the floor, valve shut.
        off = ~new_on[self.zone_ahu]
        damper = np.where(off, MIN_DAMPER, damper)
        valve = np.where(off, 0.0, valve)
        ok = self.damper_idx >= 0
        cont[self.damper_idx[ok]] = 2.0 * damper[ok] - 1.0
        ok = self.reheat_idx >= 0
        cont[self.reheat_idx[ok]] = 2.0 * valve[ok] - 1.0

        # ---- hot water ---------------------------------------------------
        heating = valve.max() > self.PUMP_ON_VALVE if Z else False
        uhmax = float(u_h[~off].max()) if (~off).any() else 0.0
        if self.preheat.any() and heating:
            uhmax = 1.0
        t_w = self.hw_hi
        if self.water_temp_idx is not None:
            frac = float(np.clip(self.HW_GAIN * uhmax - self.HW_OFFSET, 0.0, 1.0))
            t_lo = max(self.hw_lo, min(self.HW_T_MIN, self.HW_T_MAX))
            t_hi = min(self.hw_hi, max(self.HW_T_MIN, self.HW_T_MAX))
            t_w = t_lo + frac * (t_hi - t_lo) if heating else self.hw_lo
            cont[self.water_temp_idx] = self._norm(t_w, self.hw_lo, self.hw_hi)
        if self.water_dp_idx is not None:
            if not heating:
                dp = 0.0
            elif self.HW_DP_COIL > 0:
                t_sw = float(obs[self.i_sws]) if self.i_sws >= 0 else math.nan
                if not (math.isfinite(t_sw) and 280.0 < t_sw < 380.0):
                    t_sw = t_w if self.water_temp_idx is not None else self.hw_hi
                dp = self._coil_dp_frac(obs, damper, valve, supply[self.zone_ahu], t_sw)
            else:
                dp = self.HW_DP_MIN_FRAC + (1 - self.HW_DP_MIN_FRAC) * uhmax
            cont[self.water_dp_idx] = 2.0 * dp - 1.0
        if self.pump_didx is not None:
            disc[self.pump_didx] = int(heating)

        for i in self.unknown_idx:
            cont[i] = -1.0

        # ---- learn building rates ---------------------------------------
        occ_heat = (u_h > 0.8).mean() if Z else 0
        occ_cool = (u_c > 0.8).mean() if Z else 0
        if not new_on.any():
            mode = "float"
        elif occ_heat >= 0.5:
            mode = "heat"
        elif occ_cool >= 0.5:
            mode = "cool"
        else:
            mode = "mixed"
        # v5: a setback-cycle charge moves the zone air faster than the
        # structure follows: no building rate is learned from it, nor from the
        # drift just after it.
        if self.nc_heat.any() or self.nc_cool.any():
            self.nc_quiet_h = 0.0
        else:
            self.nc_quiet_h += 5.0 / 60.0
        if self.nc_quiet_h < CYCLE_QUIET_H:
            mode = "cycle"
        self._learn(float(T.mean()), oat, mode)

        # Every slot must have been written; NaN here is a bug, not a choice.
        if np.isnan(cont).any():
            raise RuntimeError(f"unwritten action slots: {np.flatnonzero(np.isnan(cont))}")
        return {"continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
                "discrete_action": disc}
