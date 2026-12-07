# Change: one visible ground truth for the rehearsal

Status: decided. Path: larger. Decided by: the principal, 2026-11-29 ("Yes, all leans" for rows 5
to 8 and the closeness to the labels).

## 1. Need

The principal reads notebook 1 as the microscope we rehearse on, and found it 10 % to 36 % off the
console's labels. The principal, 2026-11-29: "what I want for notebook 1 is to show the best
surrogate model copying the dac curves lifted from the microscope", and "once this surrogate model
is made (Our best guess ground truth) then we need to fit this model using bad estimates and beam
images - like I do the real microscope. That is what notebook 2 does."

The need: one ground truth that a reader can see, and that is as close to the real NEOARM as the
console's tables allow. The rehearsal then fits a model to it from the estimates we would have on
the first day at the real NEOARM.

Out of scope: the real NEOARM, the objective lens (set aside 2026-11-23), E26.

## 2. Interface

- `notebooks/neoarm_model.ipynb` (notebook 1) builds the ground truth. It fits the lens strengths to
  the console's labels and the condenser to the console's spot table. It shows the physics that no
  model knows (hysteresis, lenses off the axis, a shorter objective post-field) and writes the truth
  to a file that the simulated NEOARM reads.
- `scripts/simulated_neoarm.py` reads that file. It keeps no lens numbers of its own.
- `notebooks/neoarm_fit.ipynb` (notebook 2) starts from the estimates of the first day: the
  drawing's positions, the strengths of `fit_projector_lenses.py` and `fit_condenser.py`, and the
  guessed focusing factor. It never reads notebook 1's file.
- Kept as it is: the console tables, the recording script, the rulers, the alignment scripts, the
  start json files `condenser.json` and `projector_lenses.json`.

## 3. Decisions

| # | Question | Options | Choice | Decided by | Reversible? |
|---|---|---|---|---|---|
| 1 | What is notebook 1? | start values / ground truth | The ground truth, the best guess of the real NEOARM | the principal, 2026-11-29 | yes |
| 2 | Does the truth hold the physics no model knows? | no / yes, hidden in the simulator / yes, shown in notebook 1 | Yes, shown in notebook 1 (question 13) | the principal, 2026-11-29 | yes |
| 3 | Where does notebook 2 start? | notebook 1's truth / the first day's estimates | The first day's estimates; notebook 2 never reads the truth (question 14) | the principal, 2026-11-29 | yes |
| 4 | Does the hidden condenser stay? | keep / new design | New design; this replaces "Keep it" of 2026-11-26 (question 15) | the principal, 2026-11-29 | yes, git has the old one |
| 5 | Which lens form has the truth? | Glaser, as the fit / pole-piece, another form than the fit | Pole-piece lenses, fitted to the labels; the fit keeps Glaser lenses, so the forms differ as a real column differs from any model (M16) | the principal, 2026-11-29 | yes |
| 6 | What does notebook 1 fit to the labels? | the coils only / the coils, gaps and bores | Each projector lens's gap and bore, with the measured coils held | the principal, 2026-11-29 | yes |
| 7 | Which parts of the truth live in notebook 1? | every hidden number / the column only | The column: lenses, positions, corrector, objective, deflectors, SightX placement, hysteresis. The gun, stigmators, condenser aperture and balances stay in the simulator, because notebook 2 does not model them | the principal, 2026-11-29 | yes |
| 8 | Where is the truth file? | beside notebook 2's files / beside the simulator | `scripts/neoarm_truth.json`, beside the simulator, so that notebook 2's folder holds only its own inputs | the principal, 2026-11-29 | yes |
| 9 | What is rerun? | | The recording, the rulers, notebook 2, the alignment notebooks, and every example of the first version | the principal, 2026-11-29 | |

Develop against what: the simulated NEOARM only. Nothing here reaches the real NEOARM.

## 4. Scope

Must: E1, E2, E3, E9, E13, E14, E16, E25 pass on a recording of the new truth; notebook 1 shows
its model against the labels after its fit (new example, to be written).
Should: E4, E10, E11 still pass.
Won't (this change): the real NEOARM, the objective lens, E15, E26.
Size budget: notebook 1 stays a notebook a reader can follow; the simulator gets shorter.

## 5. Blocking questions

None. Notebook 1 comes within 2 % of every label it fits, the error that notebook 2 allows the
labels (the principal, 2026-11-29).

## Added during the build (2026-11-29)

- The 2 % limit on every label cannot be met. With pole-piece lenses and only their gaps and bores,
  the truth reaches 1.9 % rms and 6.2 % on the worst row. With the tolerance offsets of E16 it
  needs the coils too (12 numbers): 2.3 % rms, 7.4 % worst (MAG 8k). The principal took the
  offsets and the 12 numbers ("Ok - lets for now make the rebuilds", 2026-11-29). The fitted
  coil of IL1 is 0.34 of the measured one, and its bore 0.10 of the start. That is far from the
  rotation measurement.
- The truth keeps the tolerance offsets of the old hidden microscope (positions, objective,
  post-field, lenses off the axis, corrector ends), so that E16 and E9 still test something.
- The condenser keeps the numbers that matched the console's spot table on 2026-11-22. They are
  written into notebook 1, and `hidden_condenser.json` is removed.
- Freeze rule: the truth's choices are fixed before notebook 2 first runs on a recording of it. If
  notebook 2 then fails, the fix goes into notebook 2 only.
- The deflectors, balances, SightX place, gun, stigmators and condenser aperture stay in the
  simulator's HIDDEN table, because notebook 2 does not model the gun, stigmators, aperture and
  balances, and the coil strengths follow from the finished column.

## Status (2026-11-29)

- Built: notebook 1 as the truth (runs, E13 passes), `scripts/neoarm_truth.json`, the simulator
  reading it.
- One rehearsal session on the new truth (under 2 minutes): gun, aperture (0.3 px), stigmators
  (ellipticity 0.005 and 0.006), tilt and shift balances (0.1 px), then the recording
  `recordings/lens_changes_simulated_truth_2026-11-29.csv` (1716 frames) and the rulers (grating
  65.24 px, gold 111 ring 36.76 px). `ht_centre.py` finds no better CLA2: the image still swings
  19.1 px under the HT wobbler. A likely cause is the projector lenses off the axis, which a tilt
  above the specimen cannot correct. Not checked.
- Notebook 2 on that recording, unchanged apart from its path (5 min 47 s on the GPU): misfit 2158
  (341 on the old hidden microscope), 13 of 18 starts with the best mirror choice reach it. E1
  0.62 px rms MAG and 0.36 px DIFF, E2 0.2 %, E3 at most 1.4 px, E14 1.0 px, E16 0.67 px rms on
  the fitted frames, E9 and E25 pass. Rulers 7.097 nm per px and 0.2897 mrad per px.
- Not done: notebook 2's text still quotes the old numbers (341, 10 of 18, the 2026-11-25
  recording); the alignment notebooks and `balance_versions.ipynb` were not run again; no
  fresh-agent review. The old recording of 2026-11-25 is removed.

## Which frames matter (2026-11-29, the principal: "1000 images is too much... I would like to be able to fit with 100 or so")

A scratch analysis (session scratchpad `truth/select_frames.py`, not in the repository) took J at
notebook 2's best fit on the new truth's recording. It added frames one at a time, each time the
frame that lowered the summed variance of the kept-back centres most, from the labels and priors
alone.

| Frames | Median sd of kept-back centres | Largest |
|---|---|---|
| all 1312 | 0.19 px | 1.2 px |
| greedy 50 | 0.96 px | 2.1 px |
| greedy 100 | 0.60 px | 1.5 px |
| greedy 200 | 0.41 px | 1.3 px |
| random 100 (mean of 5) | 0.80 px | 87 px |
| random 300 | 0.42 px | 6.8 px |

A refit from all 36 starts on the greedy 100 frames alone (2 minutes on the GPU) reached a misfit
of 1336. E1 1.66 px rms MAG and 0.82 px DIFF, E2 0.3 %, E3 at most 2.6 px, E14 1.6 px: all pass.
The 100 frames span 44 of the 151 settings: 33 frames with one lens moved, 25 at other spot sizes
(17 at spot 1), 21 plain rows, 21 from above. The choice is linear about a fit to every frame, on
the simulated truth, so it knows the answer it selects for. A recording plan built from it needs a
margin and a test on a second simulated truth.

Choosing whole settings (each records at least five frames), about 25 settings and 270 frames
give what the best 100 single frames give (median sd 0.62 px, largest 2.1 px). The principal,
2026-11-29, set the short recording aside for now ("this is good enough for now"). The lean on
record: the first real session records the full recording, the same analysis then picks the short
set from the real fit, and a refit on that set is checked against the full recording. A test that
picks settings on one simulated truth and checks them on a second one is cheaper and not yet run.

## The lens law of the fit (2026-11-29)

The principal asked whether the Glaser lens is too simple, against the generic three-number law
of 2026-11-19 (1/f = theta^2 / w (1 + alpha theta^2), principal planes moved by gamma theta^2).
Decided ("Yes, keep Glaser for now"): notebook 2 keeps `GlaserLens`. The generic law, or
`PolePieceLens` in the fit, is tried only if the real recording shows a prediction error that the
lens shape could explain. On the simulator the shape costs little: misfit 2158, predictions within
0.4 to 1.4 px, E25 0.17 px.

## The alignment on the new truth (2026-11-29)

- `alignment.ipynb` (48 s): every step ends under its limit, and the second pass changes nothing.
  The HT wobbler still swings the image 19.1 px (6.0 px on the old hidden microscope). With the
  projector lenses put on the axis it swings 14.3 px. The cause of the rest is not known; the
  test of the condenser lenses on the axis is confounded by the operator's alignment, which the
  simulator computes for the off-axis lenses.
- `alignment_window.ipynb` runs (62 s). `balance_versions.ipynb` (9.5 min): five of six versions
  end under 10 px; the turned coils end at 35 px (MAG) and 187 px (DIFF), as expected.
- `centre_beam.py` with the new fit: 2.0 px from the middle after the model's step (E4).
- The README's numbers are those of 2026-11-29.
- TemGym: `principal_planes` on `PolePieceLens` and `GlaserLens`, and the legacy plot draws rays
  through them (the principal: "yes, make that change - its ok if they are crossed"). 604 tests
  pass; `tests/test_constants_explicit.py` cannot run, because `tests/reference/baseline.json`
  is not in the repository.
- Not done: a fresh-agent review of the day's change, and the text of notebook 2, which still
  quotes the numbers of 2026-11-26.

## Short text and the tilt balance as the guide does it (2026-11-30)

- The principal found the docstrings too long and their words unclear ("Shrinking... swing... all
  of these verbs/nouns are awful!", "What is a wobble of wobbled?"). Decided ("Yes too all of
  this"): the readable-python skill gets length budgets (a function's docstring in a script or
  notebook three lines, a comment block four, a script's module docstring twenty, a notebook
  markdown cell ten), "say what it does", "name the physical thing, not the argument", and names
  of numbers that say the quantity. The checker flags each budget at the level "fix" and an
  argument's name used as a noun at the level "look". `SHRINKING` is now `SUCCESS_FRACTION`, and
  `set_balance`'s argument `wobbled` is `wobbler`.
- `microscope_functions.py` and `tilt_balance.py` meet the budgets. The other scripts and
  notebooks have 104 findings of the new rules, not yet shortened.
- The principal: "why are you doing tilt_balance at multiple magnifications? Does the guide say
  so?" The guide starts at 200K and goes up; the script started at X15k with 16 magnifications.
  Decided ("Yes too all of this"): `tilt_balance.py` goes up to X200k with the beam centred, then
  sets TiltBal at X200k to X500k. It stops at each magnification below 3 px, a third of the
  limit, because 1 to 2 px of the swing is a part that the balance cannot change.
  `set_balance` measures how the centring deflector moves the beam once per call. The run took
  2450 frames and now takes 98, with the same end: 1.9 px at X500k, TiltBal moved by about 600
  and -430 units. `shift_balance.py` still ends at 0.1 px. `alignment.ipynb` and
  `alignment_window.ipynb` run.
- `notebooks/alignment_tilt_balance.ipynb`: the first notebook of one alignment. It shows the
  script and the functions it calls, the SightX frames as the script takes them, a closer view,
  the DAC values against their start, a plot of the beam in every frame, and a movie with a play
  button. It stores the movie, about 5 MB.
- The guide's "METHOD - ITERATE" for the tilt balance: the script repeats x and y at each
  magnification until the x wobble is under 3 px after y, at most three rounds (the principal,
  2026-11-30: "Does the guide say anything about iterating between x and y also").
- Getting to X200k (the principal: "Jump, walk if lost"): the script goes straight to X200k and
  walks up from the start only when the beam is off the SightX there. From X40k on the simulated
  NEOARM it walks (112 frames); from X200k with the beam centred it does not.
- `balance_versions.ipynb` with the X200k start: four of six versions end under 10 px. The
  version whose balance moves the beam strongly at rest now fails (41.7 px along x). Each TiltBal
  step there moves the beam so far at X200k that the steps shrink to a few units, and the search
  stops. It passed from X15k. Open for the principal (31): accept and measure the real balance,
  restart lower after a large first swing, or let `set_balance` follow the beam in many small
  steps.
- The notebooks, the plot and the movie name the magnification of each frame.
- Question 31 answered ("(a) plus (c)", 2026-11-30). (a): at the console, measure whether the
  real balance moves the beam with the wobbler off; the README's list for the first real session
  already holds this measurement. (c): `set_balance` turns a balance in steps that move the beam
  at most LARGEST_MOVE_PX and centres the beam after each, as an operator follows the beam with
  the knob. Its trial change is at least SMALLEST_BALANCE_TRIAL_DAC (100 units, a choice). On
  the simulated NEOARM the strong version now ends at 2.0 px (126 frames), the as-built one at
  2.0 px (113 frames), and the shift balance at 0.1 to 0.3 px.
- With the step-by-step turning, `balance_versions.ipynb` is back to five of six versions under
  10 px (tilt 2.0 to 2.5 px, shift 0.0 to 0.3 px); the turned coils fail as before (35.5 px,
  187 px), and the scripts say the balance cannot change that part. `alignment.ipynb`,
  `alignment_window.ipynb` and `alignment_tilt_balance.ipynb` (113 frames) run. Not committed.

## The balances overnight (2026-11-30, the principal: "work on this overnight then. With the essential plans")

The principal on how a balance acts: "as you adjust the balance, because we adjust the total
balance, the center of the beam moves", and on the notebook: "I like showing it in the notebook
though. That would be really nice." The plan for the night:

1. The tilt-balance notebook shows each wobble as its two beam positions and its centre, step by
   step, so that the centre's drift and the swing's shrinking show together.
2. The simulated NEOARM's balance as built shares the whole coil current, the operator's
   aligning kick too (`at_rest=1`), so that turning a balance moves the beam at rest, as the
   principal says. This changes the truth after notebook 2 ran on it. The change comes from the
   principal's statement about the real NEOARM, not from a fit, so the recording and notebook 2
   run again on it.
3. `shift_balance.py` follows the guide (DIFF, camera length up, x and y iterated) and gets its own
   notebook like the tilt balance's.
4. A short script measures the real balance's law at the console: TiltBal (and ShiftBal) stepped
   about its value, with the wobbler off and at each side. A notebook reads such a recording and
   says which of the simulated balance versions it is closest to. Both are rehearsed on the
   simulated NEOARM.
5. Every check runs again, and a fresh agent reviews the night's change.

### What the night built (2026-11-30)

- The simulated NEOARM's `BALANCE_AS_BUILT` has `at_rest=1`: a turn of a balance moves the beam
  with the wobbler off. `balance_versions.ipynb` names its versions after that (only while
  wobbling, a little, turns the other way, curved, coils turned).
- The new recording `recordings/lens_changes_simulated_truth_2026-11-30.csv` (1708 frames, after
  the whole alignment) replaces that of 2026-11-29. Notebook 2 on it: misfit 2490, 6 of 18 starts
  with the best mirror reach it, E1 0.73 px rms (MAG) and 1.25 px (DIFF), E2 0.4 %, E3 at most
  1.6 px, E14 0.9 px, E9 (0.07 px) and E25 (0.54 px) pass. Rulers 7.427 nm per px and
  0.2917 mrad per px. `centre_beam.py` ends 5.1 px from the middle (E4).
- `shift_balance.py` follows the guide like the tilt balance: x and y in rounds at each camera
  length from 30 cm to 150 cm, 130 frames instead of 238.
- `notebooks/alignment_tilt_balance.ipynb` and `notebooks/alignment_shift_balance.ipynb` show each
  wobble as its two beam positions and its centre, and the beam after each turn of the balance,
  before the centring brings it back. On the simulator each turn moves the beam about 20 px.
- `scripts/record_balance_law.py` (about 120 frames, 60 in its table) steps TiltBal at X200k and
  ShiftBal at 150 cm by 100 and 200 units with the wobbler off and at each side.
  `notebooks/balance_law.ipynb` turns a recording into four numbers per balance (the move at rest,
  the change of the swing with its sign, the curve, the part across) and names the closest
  simulated version. The four numbers tell the six versions apart. On the simulator the as-built
  recording is closest to the as-built version, which is its own check.
- The README lists the new tools, the measurement for the first real session, and the numbers of
  2026-11-30.
- A fresh agent reviewed the night's change. It found nothing that can leave the microscope
  changed. Fixed: the balance scripts printed a failed check at X500k or 150 cm but kept the
  balance, while the text said the swing "must" be under 10 px; the text now says that the
  balance stays either way. The notebooks labelled the walk-up frames with the largest
  magnification so far, and could pair the wobble frames wrongly after a lost beam. The walk-up
  did nothing from above X200k; it now stops with a clear error. `record_balance_law.py` lost its
  table after an error, and its notebook failed on a lost frame. `set_balance` set a far-moved
  balance back in one jump; it now turns it back in steps. Smaller points were fixed too: the
  frame count in a docstring, comments, the skill's wording of the budgets.
  Not fixed: `centre_with` with a given response moves the deflector once without checking the
  beam first, and the next call catches a lost beam. `simulated_neoarm.py` and notebook 1 are
  over the new length budgets, with the other texts listed earlier.
- `alignment.ipynb`'s views now centre the beam first, and look for it on rings when a balance
  turn has moved it off the SightX. Without this, the second pass found no beam at X100k. All
  steps pass both rounds. The HT wobbler's swing that CLA2 cannot remove grew to 38 px with the
  new balance (19 px before). Its cause is still not known.
- Nothing is committed.

## The practice console and fewer notebooks (2026-11-30)

- The principal: "it would be really nice actually if you could as part of the notebook give me the
  simulator for the alignment, so I can practise it myself with the arrow keys", with an automate
  option and x and y. All leans of questions 35 to 40 accepted ("Yes really good ty").
  `notebooks/alignment_tilt_balance.ipynb` is now the text, the script's code and a console
  (`notebooks/balance_console.py`): the SightX averaged over a continuous wobble (nine frames over
  one sine period), arrow keys or buttons for TiltBal, shift and arrows for CLA1, X and Y for the
  wobbler's axis, + and - for the magnification, Misalign (up to 1000 units, then the beam centred),
  Automate (runs `tilt_balance.py` from there) and "show the answer". Pressed from a script, the
  buttons work: after Misalign, Automate brought TiltBal to (26132, 25059), the right value being
  (26136, 25088). The arrow keys need `%matplotlib widget` and are not tested without a screen.
- The tilt balance works from X200k to X500k again, as the guide says (the principal: "I would rather
  the tilt balance follows the guide and works from 200k to 500k").
- Words: "swing" is now "oscillation" in the scripts, notebooks and README. "The beam's move" is now
  "how far the beam moves on the SightX". Short helper names got their object (`turn_to` is
  `turn_balance_following_beam`). The readable-python skill gains three rules with examples.
- Fewer notebooks ("Yes, tidy them"): `alignment_window.ipynb` is removed (the per-alignment
  notebooks replace it, E11 says so), and `balance_versions.ipynb` and `balance_law.ipynb` move to
  `notebooks/checks/`. The shift balance's console (question 39) is next.
- The console (2026-11-30, the principal's tests in VS Code): the matplotlib live view and the
  first animated picture were "not smooth". The console now takes one wobble cycle (12 frames,
  about 0.25 s) after each change and shows it as a looping GIF in a plain HTML picture, which the
  browser plays by itself. "wobble larger" and "wobble smaller" double or halve the wobbler's
  amplitude ("Give me an option to increase the oscillation scale"); an enlarged window around the
  beam was tried and taken out ("Dont do that"). Automate shows each frame that the script takes,
  with its last printed lines, 0.15 s per frame. "centre the beam" centres with CLA1 or PLA in one
  press, and each row of buttons is labelled (TILT BALANCE x, BEAM SHIFT (CLA1) x, ...).
- Questions 41 and 42 and the arrow keys (the principal: "Yes do all of these"):
  - the balance scripts look for a beam lost after a step up in magnification or camera length
    (`find_lost_beam`, CLA1 rings 50 units apart, PLA rings 8000 units apart). With the beam put
    off the SightX at X500k, the search found it in 13 frames.
  - `set_balance` halves the wobble when it throws the beam off the SightX, down to an eighth,
    and starts its search again. With a wobble of 26000 units at X500k it went to 13000 and set
    TiltBal x to 26134 (right: 26136).
  - `ipyevents>=2,<3` is in the `notebooks` and `dev` extras of pyproject.toml and installed in
    the .venv. With the mouse over the picture, the arrows turn the balance (Ctrl: 100 units),
    Shift with an arrow moves CLA1 or PLA, and X, Y, + and - set the wobbler's axis and the
    magnification. Tested by sending the key events from a script, not by hand.

## The balance functions rewritten (2026-11-30)

The principal on `set_balance` and `centre_with`: "the name is not great and also the function is
really complicated - is it neccessary? Like what in gods name is this 'index = "xy".index(axis)'",
and on its comments and nested helpers. Decided ("yes, rewrite them that way", question 43, and
"Most_steps should be MAX_STEPS"):

- `microscope_functions.py` now has `oscillation` (one wobbler cycle, NaN when a side has no
  whole beam), `turn_balance_keeping_beam_centred` (a balance turned TURN_STEP_DAC = 25 units at a time, the beam
  centred after each step), `find_pivot_point` (wobble, a trial turn of 100 units, a straight-line
  estimate, the turn; it halves the wobble when the beam is lost, and stops when a turn no longer
  lowers the oscillation below 0.9 of the one before) and `centre_beam` (was `centre_with`). `X`
  and `Y` are one DAC unit along x and y. The probe, the step limits and the nested functions
  are gone. `MOST_` limits are `MAX_` everywhere (`MAX_ROUNDS`, `MAX_STEPS`, `MAX_ZEROING_STEPS`).
- On the simulated NEOARM: the as-built version ends at 2.0 and 1.9 px (tilt, 165 frames against
  112 before, the extra frames being the centring after each 25-unit step) and 0.2 px (shift,
  170 frames). The version that does not move the beam at rest ends the same. The turned-coils
  version ends without an error and reports the part that the balance does not change.
- The lessons are in the skills: readable-python gains "no index tricks", "no nested functions
  that share state", "rewrite a function at its third special case" and "limits are MAX_ and
  MIN_". pyjem gains "follow the guide's procedure", "do what an operator does, in the operator's
  words" and "show the run".

## jemwrap (2026-11-30)

- Reviewed with the principal and committed in jemwrap as 727af23 on branch `control` (not pushed:
  the CEA GitLab is reachable only from the principal's network). requirements.md there no longer
  quotes the principal or names session dates ("remove the quotes and the principal").
- `restore` → `reset_to_start`, `RestoreError` → `ResetToStartError`, `settable_snapshot` →
  `read_values`: these names lived only in the principal's unpushed control commit, so no
  colleague's code uses them.
- Accepted leans ("Accept your leans for A and D"): the per-monitor record of what a script changed
  (`_SET_BY_SCRIPT`) stays as it is; the stage Z stays a known gap until a script needs it.
- `git config core.fileMode false` in jemwrap hides 338 permission-only changes under
  `PyJEM-1.3.9.3617/`.

## The CLA2 calibration and the aperture-defined beam (2026-11-30)

The principal asked for CLA2's beam tilt in radians: "I need calibrated tilts from CLA2s ... from
DAC to radians, or radians to DAC". `scripts/calibrate_cla2_tilt.py` and
`notebooks/calibrate_cla2_tilt.ipynb` do it on a gold film in DIFF at 80 cm (E31). The gold-ring
functions moved to `microscope_functions.py`. The console has a "cla2 calibration" entry.

The simulated gold rings broke into about a hundred spots. The cause: the simulated parallel beam
is about 26 nm rms at the specimen. The five parallel frames of `calimages.zip` show a sharp disc
about 1.5 to 1.7 um across (0.37 to 0.40 um rms), the same at spots 1 to 5, measured against the
cross grating (assumed 463 nm, bar spacing about 195 px at full resolution).

Decisions:

- Smooth rings for now: the simulated gold has 1 nm grains, and the console and the rehearsal set
  the condenser stigmator right (the principal: "Yes, do it"). Reversible.
- The beam's width comes from the condenser aperture (the principal: "Aperture-defined beam", and
  "I think this is the case in the neoarm anyway... that the aperture sets the width... and
  spotsize sets current - although brightness adjusts around that").
- Evidence, scratch fits of `fit_condenser.py` with the five widths added: a Gaussian source
  cannot hold the width constant over the spots (0.91 to 1.59 of the measured width, parallel CL3
  missed by up to 1600 units, misfit 52). A point source whose cone the aperture cuts fits all
  three (focus curve within 1 %, parallel CL3 within 125 units, widths 1.04 to 1.16, misfit 7.6).
  The fitted aperture radius is 50 um.

The build, in order: `fit_condenser.py` with the aperture; notebook 1's truth gets a wide source
cone and the aperture's radius; the simulator clips with it; notebook 2's model gets the aperture;
a new recording; notebook 2 again; the gold back to 5 nm grains; E31 to E33 again.

What was built (2026-11-30, afternoon):

- The principal: "just say we have a 50um aperture - in the place we say it is, and operate from
  that idea". No record gives the hole or its height. The disc widths fix only the hole's radius
  times the magnification below it, so this is an effective aperture at the drawing's CLAperture.
- `fit_condenser.py` holds the radius at 50 um and fits the disc widths too: misfit 7.4, focus
  curve within 1 % (kept-back rows 0.90 to 0.91), parallel CL3 within 104 units, discs 1.03 to
  1.16 of measured. `condenser.json` has `aperture_radius_m` and `aperture_z`, no spread.
- Notebook 1 takes the fitted condenser at the drawing's places, with CL3 1.85 % weaker (1.27 %
  in the evening, below). The real
  focus curve's CL3 at X500k lies 20 units above the console's CL3. So spot 2 focuses 143 units
  below the console's CL3, and with the lag of 150 units CL3 from below sits just above the focus.
- The simulator draws a cone of 2 hole radii rms at the aperture, centred on the ray through the
  hole's centre. The gun's shift still shifts that ray sideways, and its tilt does not (brightness
  is left out). Hole 1 is the truth's 100 um. The default ray_sample_power is 19, because 12 % of
  the rays pass the hole. GOLD_FILM is back to 5 nm grains. SHARP_RINGS_CL3_DAC is -400 (replaced in
  the evening by PARALLEL_CL3_DAC and DIFF_FOCUS_IL1_DAC).
- E32 passes at the truth's own parallel CL3 (400 to 700 units above calimages, an operator's
  accuracy): 0.82 to 0.96 of the real width, 9 % from spot 1 to spot 5.
- `smallest_spot` (was `sharpest_rings`) picks the CL3 with the smallest direct beam among frames
  with rings. The ring match fell twice for the gold's shadow image at the wrong CL3.
- `record_lens_changes.py` raises CL3 at a new spot while the beam's lit pixels fall (spot 1's
  console CL3 lies below the focus), then finds and sizes the beam. The recording from the
  directly aligned state: `recordings/lens_changes_simulated_aperture_2026-11-30.csv`, 1618 frames.
  The alignment scripts do not yet run on the new beam (the other session adapts them).
- The grating ruler reads 73.2 px at X40k, what the nominal X40k gives. The gold 111 ring 36.8 px.
- E31 on the new truth: 0.824 against 0.821 urad per unit (x), 0.771 against 0.771 (y). With
  TiltBal 600 units off the result is off by up to a half.
- Notebook 2's model has the aperture: radius fitted (49.0 um, then 50.9 um), centre held on the
  axis, place held at the drawing's. A free centre left the predictions 9 px apart between starts.
- The principal on wording: "move" alone is vague ("moves on its own is awful"). The
  readable-python and clear-writing skills say so, and the checker flags a bare "move".

The evening (2026-11-30):

- The truth's condenser focus was on the wrong side. Spot 2 focused 90 units above the console's
  CL3 (from below), where the real focus curve puts it 109 below (60 px at X500k with CL3 33513, at
  X300k with 33599). Many frames then sat at the focus, and notebook 2 found two minima that put
  298 of 780 MAG frames on opposite sides of it. The principal: "Yes, match the real focus". The
  truth's CL3 is now 1.27 % weaker (factor 0.98731), and spot 2 focuses 110 units below.
- Notebook 2 runs the starts with the best mirror again until a round lowers the best misfit by
  less than 0.01 %. One run of each fit had stopped 0.5 % short, which moved E9's refits by 2 px.
- Notebook 2 fits the aperture's radius with a prior of 10 % about 50 um, and holds its centre on
  the axis and its place on the drawing. Held at exactly 50 um, every start fell in the wrong
  minimum. Free, one start ended at 19 um with CM twice as strong.
- Result on `recordings/lens_changes_simulated_aperture_2026-11-30.csv` (1618 frames, from the
  directly aligned state): misfit 1963, 14 of 18 starts agree within 0.8 px, E1 0.35 / 0.49 px,
  E2 0.2 %, E3 1.5 px, E14 1.9 px, E9 (0.56 px) and E25 pass, aperture 50.9 um. E33 passes.
- The CLA2 calibration: the operator makes the beam parallel and the rings sharp by hand, and the
  script changes PLA and CLA2 only (the principal: "assume that the user has already made CL3
  parallel"). On the truth the smallest diffraction spot is not a parallel beam: the console's IL1
  does not image the back focal plane of the truth's objective. The simulated preparation sets the
  parallel beam (CL3 1600 below its table value) and the diffraction focus (IL1 800 above). The
  principal: "I just want the model setup this way", not a step of the script.
- The calibration console: a still SightX on a log scale (the rings show), the DAC values, and to
  their right a TemGym view (plot_model) of the beam at the specimen and down to the SightX. The
  close view shows the middle ray only, because it stretches angles about 2000 times.
- The temgym skill now says that every view of rays, also a small one, is drawn with plot_model.
- E31 0.3 % and 0.3 %, E32 0.83 to 0.98 of the real width, 10 % across the spots.

After the review (2026-11-30, late):

- The simulated gold film added its diffraction angle, in radians, to a slope in metres per L. Its
  rings lay at an angle too large by 1/L (1.39). GOLD_FILM's spacings are now divided by L, and the
  111 ring at 80 cm measures 25.0 px. The CLA2 calibration and its answer key (`tilt_at_specimen`)
  are now in true radians: 1.148 against 1.142 urad per unit (x), 1.079 against 1.073 (y). Before,
  both carried the same factor, so E31 passed in the wrong unit. HIDDEN's CLA2 range, "38 mrad over
  half the range", is a slope of 38e-3 m per L, about 53 mrad. It is left as it is, because the
  recording and notebook 2 use it.
- The recording's spot loop climbs at most MAX_CLIMB_STEPS, clips CL3 to the DAC range, and counts
  a frame that the beam fills as still too large.
- Notebook 2: a refit with nothing changed shows E9's own noise. The aperture's place takes a
  plausible error of 3 mm, so that it stays above the CLA coils, and an assert checks that order.
  E2 prints the largest size miss for E33. The illumination's size and angle use x and y together.
- The calibration console's view takes its tilt from TemGym's ray at the specimen, in both
  directions, and the spot's move on the SightX from the ray there.

## Equal coils: the image's turn follows the console's sums (2026-12-07)

The principal showed the console's curves of the projector lenses and said: "can our foundational
neoarm follow this trend please? these graphs". From X8000 to X600k the table keeps
IL1 + IL2 + IL3 close to PL1 + OLf. A lens turns the image by its ampere-turns, whatever its shape.
So with equal coils and opposite signs, equal sums mean that the image does not turn.

- Notebook 1 holds the coils of IL1, IL2, IL3 and PL1 at their measured strengths (0.081
  ampere-turns per DAC unit; IL negative, PL1 positive). The truth before had its own coils, and
  the image turned by -84 to -33 degrees over the rows.
- The fit of the truth to the labels now changes each lens's gap, bore and position (allowed:
  a factor 2, 10 mm) and the objective's post-field (5 %). Result: gaps 1.01, 0.58, 1.78, 1.06 and
  bores 1.04, 1.34, 0.44, 0.57 times the measured ones; moves +10.8, -6.0, -7.3, +5.6 mm; the
  labels within 1.3 % rms, 2.9 % at most (before 2.3 % and 7.4 %).
- The objective turns the image as OLf with PL1's coil strength (69.5 degrees at the standard
  focus), as a `Rotator` at the post-field. This is an assumption. OLc is left out.
- The image's turn is within -0.8 to +1.4 degrees from X8000 to X600k without X25k, where PL1 is
  at 65535. Below X8000 and above X600k the sums differ in the table, and the image turns by up to
  -48 degrees.
- The lens centres are now up to 5 um off the axis (before 25 um). With 25 um the beam left the
  SightX from X150k up.
- Retuned for the new projector: CL3's factor 1.0006 (was 0.98731), the parallel beam at CL3 2100
  below its table value (was 1600), the diffraction focus at IL1 2350 above (was 800), SpotA 4 mm
  lower.
- New recording `lens_changes_simulated_equal_coils_2026-12-07.csv`, 1625 frames. Notebook 2 on
  it: misfit 19 (was 1963), E1 0.05 / 0.02 px, E2 0.1 %, E3 0.1 px, E14 0.2 px, E9 and E25 pass.
  With the start grid of the recording before, only one start of the objective's gap and CM
  reached the best misfit (was 14 of 18). The fitted coil strengths are the truth's within 0.5 %.
- Why the starts failed. The objective magnifies by about its focal length over the gap (2.07 mm
  over 0.028 mm). A gap start that is 20 % off contradicts the start projector, and the fit
  cannot move the gap that far: it bends other numbers. The wrong answers have CM about eight
  times too strong, CLA2's kick near zero and lens centres of 47 to 250 um. A free aperture
  radius traded against CM (87 to 310 um in the wrong answers). Tried without effect: more
  rounds, other first stages, a tight prior on CM, CM held, centres first, a signed beam size, a
  CL3 series through the focus, the objective's focus series.
- The remedy in notebook 2: the aperture's radius is held at 50 um (the principal: it is always
  known), the gap starts at nine values in steps of about 20 %, and CM starts weak (0.1 to 0.4
  of the drawing's). The step-limit check no longer counts the first stage's steps. The check
  of the starts counts the starts within 10 % of the best misfit and shows those within twice.
- Result: on the new recording 5 of 36 starts reach misfit 19 and end at the same numbers (gap
  0.019 mm); 4 stop at a second answer (misfit 30, gap 0.033 mm, 1.2 px away on the kept-back
  frames). On the recording before, 4 starts end at a gap of 0.041 mm (misfit 1963) and 4 at
  about 0.018 mm (misfit 1964), 1.7 px apart: the check fails there at its 1 px. Without the
  focus series the recording allows two gaps. Open.
- The illumination's rms sizes away from the focus are within 3 % of the truth's beam. Its rms
  angles are not (4.4 and 5.1 mrad against 9.4 and 15.9), and were not on the truth before.
- `align_all.py`: the first pass runs through. The HT wobbler leaves 8.0 px (was 4.6). The second
  pass stops at "the SightX shows no beam edge", as on the truth before.
- The camera lengths at the diffraction focus are 1.06 to 1.08 times the labels (before 0.70 to
  0.86). The gold 111 ring at 80 cm is 37.0 px (was 26.4). The table's IL1 is farther from the
  diffraction focus than before, about 2200 units.
- `calibrate_cla2_tilt.ipynb`, a copy rerun: 1.142 and 1.073 urad per unit against the truth's
  1.142 and 1.072 (E31).
- Not rerun: `alignment.ipynb`, the practice and balance notebooks.
  Their stored outputs are from the truth before. `tests/data/virtual_neoarm/virtual_neoarm.json`
  is a separate column and does not follow the sums.

