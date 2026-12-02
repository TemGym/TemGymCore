# Change: every alignment of the guide by one fitted method, then a chain of them

Status: built on the simulated NEOARM. Path: larger. Decided by: the principal, 2026-12-01 (requirements S9), except the
rows marked assumed.

## 1. Need

The principal (persona in `stakeholders.md`) aligns the NEOARM by the guide. The scripts that
copied an operator's steering failed at the NEOARM, because their step sizes came from the
simulator. The need: alignments that measure their own scales, reach their end point precisely,
read in a few minutes, and chain into one routine that aligns more precisely than an operator
bothers to. Out of scope: the corrector beam tilt, the objective stigmator, image focus.

## 2. Interface

- Each existing alignment script is rewritten in place, keeping its name: `gun_alignment.py`,
  `centre_aperture.py`, `condenser_stigmator.py`, `tilt_balance.py`, `shift_balance.py`,
  `ht_centre.py`. New: `spot_alignment.py`, `diff_focus.py`, and last `align_all.py`.
- Each script: a docstring of what it sets and how, its conditions (mode, magnification, spot), a
  function that measures its response, one call to the shared method, the reset on an error.
- The shared method lives in `microscope_functions.py`: find the step of the setting by doubling,
  measure the response on a 3 x 3 grid of the setting (3 or 5 values for a single lens value),
  fit a plane or a curved surface, solve for zero (or the smallest size), set the setting, check.
- Calibration: `scripts/output/alignment_calibration.json` (pyjem rule 8) holds, per step, the step size, the fitted matrix
  and the date. With it, a script measures the response once, solves, sets and checks with one
  measurement. It measures the grid again only when the check misses.
- Console output: one line per change to the microscope (pyjem rule 7), and at most four summary
  lines per step: the scales found, the fit, the value set, what is left against its limit in px.

| Step | Setting | Test change | Measured on the SightX | Goal |
|---|---|---|---|---|
| Gun tilt | GunA2 (x, y) | anode wobbler | beam centre, wobbler on vs off | zero |
| Gun shift | GunA1 (x, y) | spot size 5 to 1 | beam centre | zero |
| Spot alignment | SpotA (x, y) per spot size | spot size 1 to 5 | beam centre against spot 3 | zero |
| Condenser aperture | Apt3 (x, y) | CL3 through the crossover | slope of the beam centre | zero |
| Condenser stigmator | CLs (x, y) | CL3 below and above the crossover | spot ellipticity, both sides | zero |
| Tilt balance | TiltBal (x, y) | CLA2 on a 3 x 3 grid | beam shift per CLA2 unit, as px at the grid's edge | zero |
| Shift balance | ShiftBal (x, y) | CLA1 on a 3 x 3 grid (DIFF 80 cm, assuming DIFF FOCUS is right) | spot shift per CLA1 unit, as px at the grid's edge | zero |
| HT centre | CLA2 (x, y) | HT wobbler | shift of the specimen's features | zero |
| Diff focus | DIFF FOCUS knob (steps) | CLA1 wobble (DIFF 80 cm), after the shift balance | spot centre, part in proportion | zero |

## 3. Decisions

| # | Question | Options | Choice | Decided by | Reversible? |
|---|---|---|---|---|---|
| 1 | Rewrite or add scripts | new scripts beside; rewrite in place | rewrite in place, all of them before `align_all.py` | principal 2026-12-01 | yes (git) |
| 2 | Comments | as the skill; none | none; names and blank lines carry the meaning | principal 2026-12-01 | yes |
| 3 | First step of a setting | from the simulator; doubling from 1 unit | doubling from 1 unit (Apt3: "test small units ... so it won't break") | principal 2026-12-01 | yes |
| 4 | End point | 10 px; 3 noise widths; 3 px | 3 px on the SightX (0.05 for the stigmator) | principal 2026-12-01, changed 2026-12-02 | yes |
| 5 | A step that cannot reach its end point | go on; stop | stop the chain, keep earlier steps, set that step back, say why | principal 2026-12-01 | yes |
| 6 | Unattended | confirm each step; unattended | unattended; no setting on jemwrap's list is off-limits | principal 2026-12-01 | yes |
| 7 | Time | — | one calibrated pass of the chain within 5 min; precision wins over time | principal 2026-12-01 | yes |
| 8 | The aperture's backlash | ignore; one-sided approach | every Apt3 value is reached from 50 units below in x and y | assumed | yes |
| 9 | Lenses (CL3, IL1) | any side; from below | from below, as everywhere else | record (hysteresis) | yes |
| 10 | Gun shift and spot alignment both null the beam's movement with the spot size | one joint fit; gun shift with spot 5 to 1, then SpotA per spot size | the second; the simulated console keeps SpotA per spot size | principal 2026-12-01 (simulator change: "Yes, change it") | yes |
| 11 | Safety stop: values outside 0 to 65535 | — | jemwrap refuses them; the shared method also refuses a grid outside the range | jemwrap (in code) | — |
| 12 | Safety stop: beam lost | — | a step that loses the beam goes back and halves; one unit losing it stops the script | in code | — |
| 13 | Safety stop: error or Ctrl-C | — | every value the script changed goes back (`reset_to_start`) | jemwrap (in code) | — |
| 14 | Develop against what | — | the simulated NEOARM; the real NEOARM after the principal runs each script there | principal (owner contact, R26) | — |

## 4. Scope

Must: E37, E38, E39, E40, E41, E10, E21, E28. Should: E29. Won't: the corrector beam tilt, the
objective stigmator, image focus, a joint fit across steps.
Size budget: the shared method under 250 lines; each step script under 120 lines; `align_all.py`
under 80 lines. No new dependency.

Build order: the shared method generalised from `find_pivot_point`; then the scripts in the
guide's order (gun, spot alignment, aperture, stigmator, balances, HT centre, diff focus), each
rehearsed with E37 and E40 before the next; then the calibration file; then `align_all.py` (E38,
E39). A fresh agent reviews the whole change before it is handed over.

## 5. Blocking questions

None. Row 10 is an assumption: if SpotA turns out to be one value for all spot sizes on the NEOARM,
spot alignment and gun shift become one joint fit instead.

## 6. Built (2026-12-01)

On the simulated NEOARM `align_all.py` settles after 3 passes: 298 s from scratch, then 74 s and
70 s with the saved calibration (no settle waits). Each step ends within its limit. Deviations from
the record, decided by the author while building:

- The limit is a fixed 3 px (`GOOD_ENOUGH_PX`), which the principal chose on 2026-12-02 in place of
  3 noise widths plus half a DAC unit's change. The noise rule depended on a scatter from two
  repeats. On the simulated NEOARM every step lands at 0.01 to 0.1 px after its first grid, so
  the limit decides when a step stops and not how well it lands. One Apt3 unit changes the
  measured beam shift by about 0.2 px, one TiltBal unit about 0.07 px.
- Only the part of what is left that the setting can change is judged. A response of four numbers
  (a balance) keeps a part that no balance changes, the part for ANGLE BALANCE.
- `condenser_stigmator.py` lowers CL3 until the spot is 60 px rms: after the gun and the aperture
  the crossover lies about 200 units lower, and a fixed offset met the focal line.
- Diff focus: the guide's shift wobble cannot tell IL1 from ShiftBal. The principal chose
  (2026-12-01) the shift balance in MAG with two objective focuses, then diff focus by the guide's
  test. On the simulated NEOARM ShiftBal ends within 50 units and IL1 within 1 unit of the truth.
  The principal then had the guide's order tried (2026-12-02): DIFF FOCUS at the smallest
  transmitted spot with CL3 1600 units below for a parallel beam, then the shift balance by the
  guide's test in DIFF. The smallest spot found the focus alone, and 18 knob steps off in the
  chain, where the beam is less parallel. In the guide's test, one knob step moves ShiftBal's
  answer about 170 units (2400 units at knob step 170, 265 units at step 182). The pattern that DIFF FOCUS gives the 4 numbers is nearly a sum of the
  two balance patterns (smallest singular value 0.019), so a joint fit of the three would leave
  about 110 units from the simulated noise alone. An IL1 that came from MAG, from above, also
  put ShiftBal about 11000 units off at the right knob setting. It did not once the script turned
  the knob down and up first. The principal kept the MAG two-focus shift balance.
- jemwrap's IL1 is free lens control, which holds IL1 in MAG too. The principal approved
  (2026-12-02) a DIFF FOCUS control in jemwrap: `eos.diff_focus_steps`, the steps a script turned
  the console's knob (PyJEM `EOS3.SetDiffFocus`, at most 50 a call, only in TEM DIFF, turned back by
  `reset_to_start`). The simulated console answers it with 4 IL1 units a step.
