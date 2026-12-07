# A model of the JEOL NEOARM, and scripts that use it

This folder holds the first version of a TemGym model of the JEOL NEOARM at ER-C, fitted to what
the beam does on the SightX camera, and the PyJEM scripts that record, correct and align the
microscope. Every script runs on a simulated NEOARM first; the same text runs at the microscope
with one switch changed. The requirements are in `design/requirements.md`, the acceptance examples
in `design/examples.md`, and the record of how this version was built in
`design/changes/neoarm-first-version.md`.

## What is in this folder

- `tem_alignment/`: the alignment of the TEM. Its `scripts/` run at the microscope
  (`gun_alignment.py`, `centre_aperture.py`, `condenser_stigmator.py`, `spot_alignment.py`,
  `tilt_balance.py`, `shift_balance.py`, `diff_focus.py`, `ht_centre.py`, and `align_all.py`
  that runs them in the guide's order). Its `notebooks/` hold `alignment.ipynb`, and in
  `practice/` one practice notebook per alignment (`alignment_gun.ipynb`, `alignment_condenser_aperture.ipynb`,
  `alignment_condenser_stigmator.ipynb`, `alignment_tilt_balance.ipynb`,
  `alignment_shift_balance.ipynb`, `alignment_diff_focus.ipynb`,
  `alignment_spot_alignment.ipynb`). `checks/balance_versions.ipynb` checks the two balance
  scripts on six versions of how a balance acts.
- `precession_alignment/`: the calibration of CLA2 (BEAM TILT) with CLA1 and PLA for precession.
  Its `scripts/` are `calibrate_cla2_tilt.py`, `calibrate_cla2_to_cla1.py` and `calibrate_cla2_to_pla.py` measure
  it, and `tilt_in_a_circle.py` checks it. Each has its notebook in `notebooks/`.
- `common/`: what both alignments use. The functions that the scripts share
  (`microscope_functions.py`), the simulated NEOARM (`simulated_neoarm.py`), the beam
  centring (`centre_beam.py`), the practice console (`alignment_console.py`) and its ray views
  (`ray_views.py`).
- `fitting/`: the model of the NEOARM and its fit. Notebook 1 (`neoarm_model.ipynb`) and
  notebook 2 (`neoarm_fit.ipynb`). The recording scripts (`record_lens_changes.py`,
  `record_rulers.py`, `record_balance_law.py` with `balance_law.ipynb`) and the two fits of the
  start values (`fit_condenser.py`, `fit_projector_lenses.py`). `recordings/` holds the small
  tables that the fits read: the console's lens tables of 2026-11-17
  (`console_tables_2026-11-17.json`), the real recordings of 2026-11-10 that set the start
  values, and the simulated recording that notebook 2 fits. The json files are
  `neoarm_column_diagram.json` (the positions of the column's parts, read from the engineering
  drawing), `condenser.json` and `projector_lenses.json` (the start values that the two fits
  write), `neoarm_fit.json` and `neoarm_response.json` (what notebook 2 writes) and
  `neoarm_truth.json` (what notebook 1 writes, for the simulated NEOARM).
- `output/` in each of the three folders (frames that the scripts save) and `data/` (the real
  frames and zips of the sessions of 2026-11-10 to 2026-11-18) are kept on this disk only. Git
  ignores them.

The earlier version of this folder (the predictor and two-camera notebooks, the
`at_the_microscope/` scripts) and `examples/virtual_neoarm/` were removed on 2026-11-24. Git
history keeps them.

## Before you start

- Run each script in its `scripts/` folder and each notebook in its `notebooks/` folder, with the
  repository's Python environment (`../../../../.venv` from a script). The notebooks of
  `tem_alignment/notebooks/practice/` and `checks/` are one folder deeper. Each script finds
  `common/` by itself. The scripts and notebooks of `fitting/` sit together and read the recordings
  and json files beside them.
- The scripts talk to the microscope through jemwrap (`../../../../jemwrap/src`), which spaces every
  call to the microscope and refuses values that a script must not change.
- Each script has `SIMULATED = True` at the top. Then `import PyJEM` finds the simulated NEOARM of
  `simulated_neoarm.py`, a microscope that hides its own numbers, and nothing touches a real
  instrument. At the microscope the switch is `False`; nothing else changes.
- A rehearsal (a run on the simulated NEOARM) runs on the CPU: put `JAX_PLATFORMS=cpu` in front
  of `python`, for example `JAX_PLATFORMS=cpu ../../../../.venv/bin/python gun_alignment.py` in
  `tem_alignment/scripts/`. JAX uses every core it finds. On the 2026-12-01 machine `centre_beam.py` took seconds,
  `tilt_balance.py` about 30 s and `shift_balance.py` under a minute. The fit of
  notebook 2 runs best on a GPU (about 5 minutes there).
- The notebooks open in Jupyter with the kernel of the repository's `.venv`; the `.ipynb` files hold the
  outputs of their last run, so they can be read without running them.
- The simulated NEOARM can hold a specimen: `install_simulated_neoarm(specimen=CROSS_GRATING)`
  shows its shadow (rays), and `wave_beamlets=127` images it with one coherent Gaussian beam
  through the whole column (about 0.08 s a frame on the GPU after a first compilation of about
  9 s). `condenser_hole=4` selects the 10 um condenser aperture. Every hole limits the beam.
  The aperture centring uses the 100 um hole (hole 1), as the guide does.
- Each rehearsal from the command line starts a new simulated NEOARM, in the state of the
  console's MAG 40k row. Nothing carries over from one script to the next. At the microscope it
  does. The simulated NEOARM's gun has drifted since its alignment. So
  `record_lens_changes.py` and the gold ruler find no beam when they run alone. Rehearse them after
  `gun_alignment.py` on one simulated NEOARM, in one Python session, as `alignment.ipynb` does.
  `gun_alignment.py`, `condenser_stigmator.py`, the balance scripts and `centre_beam.py` run
  alone. Alone, the condenser stigmator also sees the objective stigmator's error (see below).

Words used below:

- A **row** is one line of the console's magnification table, chosen by its selector number: MAG
  rows 6 to 24 are X8000 to X500k, DIFF rows 0 to 14 are camera lengths 8 cm to 2 m.
- **Kept-back** settings are frames that the fit never sees; the fitted model predicts them, and
  the checks compare.
- E1, E4 and so on are the acceptance examples of `design/examples.md`; R, S, D and M numbers are
  requirements in `design/requirements.md`. Lengths in the model are in L, the distance from the
  specimen to the SightX.
- A **lag** is how far a lens's field trails its DAC value, because its iron remembers where it
  came from (hysteresis).
- Comments that name a stage (stage 8) or a decision refer to the build record,
  `design/changes/neoarm-first-version.md`; "the principal" is the scientist the work is for.

## The order

The work has two parts. First the alignment scripts bring the microscope into a known state,
with no model. Then the recording and the fit give a predictor of the microscope in that state.

### Part 1: alignment by recipe

1. **`alignment.ipynb`: the alignment guide, step by step.** It quotes each step of
   `design/alignment_guide.md`, shows what the step looks at, runs the step's script on one
   simulated NEOARM and checks the step's end point. It runs every step twice, as the guide
   advises. Steps without a script say why.
2. **The scripts it runs**, the same files that run at the microscope, in this order. Each sets
   its setting the same way (`align_setting` in `microscope_functions.py`): a test change shows
   the error, a first step of 1 DAC unit doubles until the response changes clearly, a 3 x 3 grid
   of the setting and a fit give the setting where the response is zero, and a finer grid follows
   until what is left lies within 3 px (`GOOD_ENOUGH_PX`). The scales and the fitted matrix
   go to `tem_alignment/output/alignment_calibration.json`; with it, later runs take one to three
   measurements instead of a grid. `tilt_balance.py`, `shift_balance.py` and
   `centre_aperture.py` call `align`, which
   builds the measurement and calls `align_setting`. It perturbs a second setting (CLA2, or CL3
   through the crossover) on a grid and fits how far the beam shifts per unit of it. Then
   `align_setting` sets the first setting where that shift is zero. Their calibration also keeps
   the perturbation.
   The guide adjusts each setting by hand instead.
   - `gun_alignment.py`: GunA2 where the anode wobbler leaves the beam in place, GunA1 where spot
     size 1 leaves the beam where spot size 5 put it (E27).
   - `spot_alignment.py`: SpotA at each spot size, so that the converged beam lies where spot size
     3 puts it (E41).
   - `centre_aperture.py`: Apt3 where CL3 through the crossover leaves the beam in place (E21),
     with `align`.
     Every Apt3 value is reached from 50 units below, for the drive's backlash.
   - `condenser_stigmator.py`: CLs where the spot below the crossover is round (E28).
   - `tilt_balance.py`: TiltBal where perturbing CLA2 leaves the beam in place, with `align`
     (E10, E29).
   - `shift_balance.py`: ShiftBal where perturbing CLA1 leaves the transmitted spot in place
     in DIFF at 80 cm, with `align`. It assumes that IL1 images the diffraction plane perfectly.
     A wrong DIFF FOCUS shifts the spot too, so `diff_focus.py` follows it.
   - `diff_focus.py`: the DIFF FOCUS knob where a CLA1 wobble leaves the transmitted beam in place
     in DIFF at 80 cm, the guide's own test. It runs after `shift_balance.py`, so only DIFF FOCUS
     is left to move the spot. jemwrap turns the knob as the console does (`eos.diff_focus_steps`,
     PyJEM's `EOS3.SetDiffFocus`), and the script keeps the steps it turned.
   - `ht_centre.py`: CLA2 where the HT wobbler oscillates the image least, on a specimen with
     features in focus (E24).
   - `align_all.py`: every script above in this order, repeated until a pass changes no setting by
     enough to move its response by 3 px (E37, E38, E39). It prints two lines a step and the
     time of each.

### Part 2: the predictor

3. **`record_lens_changes.py`: the recording.** It goes through the MAG rows X8000 to X500k and
   the DIFF camera lengths 8 cm to 2 m. It centres the beam (CLA1 in MAG, PLA in DIFF), kicks it
   (CLA1 in MAG, CLA2 in DIFF), moves each projector lens and the objective's fine focus, changes
   the spot size, and brings lenses to their values from below and, at a few rows, from above. At
   three DIFF rows it moves OLf up to 9000 units. Notebook 2 leaves these focus series out
   for now (E15 is set aside). It saves every frame and a table in
   `output/record_lens_changes/<time>/`. The
   recording that notebook 2 uses is
   `recordings/lens_changes_simulated_equal_coils_2026-12-07.csv`. The simulated NEOARM was set
   straight to its aligned state for it. The gun, the aperture's centre, both stigmators and both
   balances had their right values. The alignment scripts were made for a far smaller beam
   and do not yet run on this one.
4. **`neoarm_fit.ipynb` (notebook 2): the fit.** It fits the model to the recording and predicts
   settings that were not in the fit (E1, E2, E3, E9, E14, E17, E19, E25). It leaves the
   objective's focus series out, and E15 is set aside with the objective lens (2026-11-24). It
   writes the fitted
   numbers to `neoarm_fit.json` and the deflector response of each row to `neoarm_response.json`.
   It always holds the corrector off (the principal, 2026-11-24). At its end it
   turns the model's pixels into nm and mrad at the specimen with the rulers (E23).
5. **`record_rulers.py`: the rulers**, one run each. RULER = "grating" records the cross grating's
   463 nm period at MAG X40k. RULER = "gold" records the gold 111 ring at DIFF row 10.
6. **`centre_beam.py`: the correction.** When a prediction leaves the beam off the middle, it
   moves the beam back with CLA1 (MAG) or PLA (DIFF). It takes the model's step from
   `neoarm_response.json` first (E4). If the beam is still more than 10 px off, it nudges the
   deflector, watches the beam and steps again, as an operator does (E30).

### Other tools

- `neoarm_model.ipynb` (notebook 1): the ground truth of the rehearsal, our best guess of the
  real NEOARM. Its lenses are pole-piece lenses, fitted to the console's labels, with positions
  moved within a column's tolerances. It writes `fitting/neoarm_truth.json`, which the simulated
  NEOARM reads. Notebook 2 never reads it.
- `alignment_<name>.ipynb`: one alignment each, for the gun, the condenser aperture, the condenser
  stigmator and the two balances. Each shows the script and the functions it calls. Then a console
  shows the simulated SightX with the test running, and the DAC values. It has keys and buttons for
  a person, Misalign, Automate (the script, frame by frame) and a TemGym ray view of the test.
- `tem_alignment/notebooks/checks/balance_versions.ipynb`: the two balance scripts on six versions of how the balance acts.
  No source says how the NEOARM's balance acts with the wobbler off (E29).
- `fitting/record_balance_law.py` and `fitting/balance_law.ipynb`: a recording of about 60 frames that steps
  TiltBal at X200k and ShiftBal at 150 cm, and the notebook that names the simulated version
  closest to it.
- `calibrate_cla2_tilt.py` and `calibrate_cla2_tilt.ipynb`: the beam tilt of CLA2 in radians per
  DAC unit, and its inverse (E31). On a gold film in DIFF at 80 cm, with the beam parallel and the
  rings sharp, PLA centres the pattern, the 111 ring gives mrad per px, and CLA2 kicks each way.
  The script changes only PLA and CLA2. The notebook shows the script, runs it, and checks it. A
  console at its end shows the SightX, the DAC values and a TemGym view of CLA2's tilt.
- `microscope_functions.py`: the functions that more than one script needs. They find the beam
  and its shape, centre it, find a lost beam, wobble a deflector, bring a lens from below and
  measure a shift of features. `align_setting` is the shared method of the alignment scripts, and
  `align` builds its measurement for a setting tested by perturbing a second one.

## At the NEOARM for the first time

The scripts have run only on the simulated NEOARM. Before the first real run:

1. In each script you run, set `SIMULATED = False`. Nothing else changes.
2. Load a recent alignment on the console, TEM mode, alpha as in the recording (alpha 1). Insert
   the SightX at binning 4. Check that the beam is on the SightX at MAG X40k.
3. Before `centre_aperture.py`, select on the console the condenser aperture to centre. Check that
   the aperture the console shows as selected is the one Apt3 moves (jemwrap guards
   `GetExpKind`; Apt3 moves the kind set by `SelectKind`). If they differ, do not run it.
4. Then the alignment scripts in the order of the alignment notebook, then
   `record_lens_changes.py` (it takes longer than on the simulator: every call to the microscope
   waits 0.1 s), then notebook 2 on a GPU, then `record_rulers.py`.
5. Every script restores the values it changed, also after Ctrl-C. A script keeps only the value
   that is its result (the gun, the aperture position, a stigmator, a balance, CLA2, CLA1 or PLA).
6. Run `gun_alignment.py` first, before the aperture. Watch one step of GunA1 with the anode
   wobbler on, to learn which of GunA1 and GunA2 is the gun's shift.

What may differ at the real NEOARM:

- The anode (A2) wobbler: `gun_alignment.py` takes two frames with it on and reads the oscillation
  from their difference. The simulated wobbler changes side at each frame. A real one may
  oscillation continuously, and then the oscillation's sign changes from one measurement to the
  next. Check that the wobbler and the frames keep step before trusting the gun's result.
- How a balance acts is known only from the principal: turning it moves the beam with the wobbler
  off, and the simulated NEOARM is built so. `record_balance_law.py` measures it. Then
  `fitting/balance_law.ipynb`, with `MEASURED` set to the recording's folder, names the closest
  version.
- The balance scripts fit a flat surface over the 3 x 3 grid, or a curved one when the flat one
  misses the points by more than 3 times the noise. A balance law more curved than a quadratic
  leaves a few px. The shift balance's wobble measurement splits off the part with the cube of
  the wobble. `tilt_balance.py` perturbs CLA2 on three values per axis and cannot, so the part
  with the cube (the lenses' spherical aberration) adds to its slope. Its zero then depends a
  little on the size of the CLA2 grid. On the simulated NEOARM it lands at the same TiltBal as
  the older wobble measurement. On the real column this is not checked.
- The change of spot size changes CL1 and SPOT ALIGN with the gun. On the simulated NEOARM it moves
  the beam about 76 px at X25k even with the right gun. GUN SHIFT then ends about 400 units from the
  right value, where spot size 5 to 1 moves the beam under 1 px (E27 asks for 10).
- `shift_balance.py` assumes that DIFF FOCUS is right. The simulated NEOARM starts with it wrong,
  and ShiftBal then ends about 6500 units from the right value. With DIFF FOCUS right it ends
  within 800 units. `diff_focus.py` and `shift_balance.py` therefore run again in the next pass.
- The objective stigmator's error also stretches the converged spot. `condenser_stigmator.py`
  then makes up for it with CLs. Run it after the objective stigmator has been set.

- The HT wobbler's amplitude and frequency are not known. The simulated wobbler changes side at each
  frame. A real one oscillates continuously, so a frame catches some point of the oscillation, or a
  blur of it. `ht_centre.py` measures the spread of the features' positions over six frames. Check
  by eye that the oscillation it reports matches what the screen shows.
- A saved calibration belongs to one microscope in one state. After a service, a new gun tip or a
  changed aperture, delete `tem_alignment/output/alignment_calibration.json`, and the next run measures
  the grids again. A step whose saved calibration misses its limit measures a new grid by itself.
- Each alignment doubles its first step from 1 DAC unit until its response changes clearly, up to
  a cap per script. A step that takes the beam off the SightX goes back and halves. A cap reached
  without a clear change stops the script with a message that names the setting.
- How far one step of the DIFF FOCUS knob changes IL1, and whether the console keeps one value per
  camera length, are not known at the NEOARM. `diff_focus.py` measures the first by turning the
  knob 10 steps and reading IL1. The simulated knob changes IL1 by 4 units a step, at every
  camera length.
- The scripts that converge a spot in DIFF (`shift_balance.py`, the gold ruler) do not limit the
  dose on the SightX. Check the exposure first.
- `centre_aperture.py` perturbs CL3 each side of the crossover at X50k, doubling from 1 unit until
  the grid's edge puts the beam 40 px from rest, and it waits 0.2 s after each Apt3 change. The
  aperture motor may need longer. The size of one Apt3 unit on the NEOARM is not known: the
  first trial step is 1 unit.
- Gun shift and spot alignment both watch where the beam lies as the spot size changes. With a
  SpotA kept per spot size they partly make up for each other; `align_all.py` repeats until both
  settle. The simulated console keeps SpotA per spot size since 2026-12-01.
- The beam-shift and beam-tilt ranges of CLA1 and CLA2 are assumptions (about 50 um and 53 mrad
  over half the range). The real recording of 2026-11-10 agrees for CLA1.
- In DIFF at the shortest camera lengths the recording kicks CLA2 by up to 20000 units, about
  23 mrad of beam tilt on the simulator.
- The condenser aperture of the model is 50 um in radius at the drawing's CLAperture (the
  principal, 2026-11-30). No record gives the hole that was in, or its height. The parallel discs
  of calimages.zip give only the hole's radius times the magnification below it. Note the hole on
  the console at the first session.
- `calibrate_cla2_tilt.py` needs the tilt balance done first. With TiltBal 600 units off, its
  result on the simulated NEOARM is off by up to a half. Before it, make the beam parallel with CL3
  and the rings sharp with the diffraction focus, by hand.

## What to expect on the simulated NEOARM

The simulated NEOARM runs the ground truth of notebook 1 (2026-11-29). Its pole-piece lenses are
fitted to the console's labels, and their positions are moved within a column's tolerances. Its
lenses sit off the axis, and its corrector is off. Its condenser is that of `fit_condenser.py`,
with a 50 um aperture that sets the beam (2026-11-30). Its CL3 is weaker by 1.3 %, so that spot 2
focuses 109 units below the console's CL3, as on the real NEOARM. Its balances share the whole
coil current, so turning one moves the beam with the wobbler off too (the principal, 2026-11-30).
It starts from a recent alignment that is nearly right, with every lens from below. Since the
alignment, its gun has drifted, and its condenser and objective lenses are astigmatic.

- `alignment.ipynb` (on the truth before 2026-12-07, with hole 1 limiting the beam; not rerun on
  the truth with equal coils), before, after the first pass and after the second:
  - the gun: the anode wobbler oscillates the beam 175.8 px at X25k, then 0.7 px and 0.6 px. Spot
    size 5 to 1 moves it 0.5 px and 0.3 px at X50k. Before, spot size 1 is off the SightX.
  - the aperture: the beam moves 135.0 px through the crossover, then 0.3 px and 0.7 px.
  - the condenser stigmator, with the objective stigmator right: the spot's ellipticity is 0.83,
    then 0.001 and 0.001.
  - the tilt wobbler oscillates the beam 25.3 px, then 0.0 px. The shift wobbler oscillates the spot
    3.8 px, then 1.2 px.
  - the HT wobbler oscillates the image 1.5 px, then 0.8 px and 0.9 px.
- `tem_alignment/notebooks/checks/balance_versions.ipynb` (2026-11-30, the truth before): on five of six versions of how a balance acts, both
  balance scripts end under 10 px. On the version with turned coils the tilt balance stops with an
  error: the wobble at X200k takes the beam off the SightX before TiltBal changes.
- `fitting/balance_law.ipynb` (2026-11-30, the truth before): the four numbers tell all six versions apart, and the
  recording of the version as built is closest to the version as built.
- `centre_beam.py` (2026-12-07): the rehearsal uses X60k, a row that the recording did not use.
  There the model's step brings the beam from (-173.6, -113.4) px to 5.3 px from the middle (E4).
- Notebook 2 (2026-12-07, the recording `lens_changes_simulated_equal_coils_2026-12-07.csv`,
  Glaser lenses and a condenser aperture, without the focus series, the corrector held off). The
  truth's projector coils now have the measured strengths, which are the model's start. The best
  of 144 starts reaches a misfit of 19, with the mirror -1. The aperture's radius is known and
  held at 50 um. The gap starts at nine values from half to twice notebook 1's, and CM at four
  weak strengths. Five of the 36 starts with the best mirror and kick direction reach the best
  misfit, and they end at the same numbers (gap 0.019 mm). Four more stop at a second answer
  with a misfit of 30 and a gap of 0.033 mm, 1.2 px from the best fit on the kept-back frames.
  On the recording before, the two answers have the same misfit and differ by 1.7 px: without
  the focus series the recording allows two gaps.
  - E1 and E2: the kept-back MAG rows are within 0.05 px rms and the DIFF rows within 0.02 px.
    The beam sizes are within 0.1 % at the median and 0.2 % at most (E33).
  - E3: the settings with several lenses moved at once are within 0.1 px.
  - E14: spot 0 is within 0.2 px.
  - E9 passes. Each held number goes wrong by its plausible error, and the fit follows. The
    kept-back predictions then move by at most 0.40 px, most at spot 0 (the objective's focal
    length).
  - E25 passes: no held number moves a prediction outside the recorded range by over 1 px.
  - The check of the held numbers finds the seven expected freedoms, two of them among the
    fitted numbers. No prediction changes with them.
  - The projector lenses' ampere-turns end within 0.5 % of the truth's, and their positions
    within 3 mm. Other fitted numbers are not the microscope's. The objective's gap ends at
    0.019 mm, and the pivot plane of CLA1 about 520 mm above the specimen. Only the predictions
    are tested.
  - The rulers give 6.253 nm per px at MAG X40k and 0.2881 mrad per px at DIFF row 10. With CL3
    3000 and 6000 units above the focus, the predicted rms sizes (736 and 1535 nm) are within
    3 % of the simulated NEOARM's own beam (755 and 1575 nm). The predicted rms angles (4.4 and
    5.1 mrad) are not: the beam has 9.4 and 15.9 mrad. On the truth before they were also off
    (20.9 and 40.0 mrad against 8.4 and 14.7). The angles of E23 are not verified.
  - The whole notebook takes about 10 minutes on a GPU.
- `record_rulers.py` (2026-12-07): the grating's period is 74.1 px; a nominal X40k gives 73.2 px.
  The gold 111 ring is 37.0 px at the console's IL1, where the smallest diffraction spot is 80 px
  wide. The truth's camera length at 80 cm is 0.865 m (0.601 m on the truth before, with a ring
  of 26.4 px).
- `calibrate_cla2_tilt.ipynb` (2026-12-07): 1.142 urad per unit of CLA2 x against the truth's
  1.142, and 1.073 against 1.072 for y (E31). The 111 ring at the diffraction focus is 36.1 px.

## What this version does not do

- The model does not follow a change of TiltBal or ShiftBal, and `neoarm_response.json` holds
  only for the balances of the fitted recording.
- The model's beam assumes that every lens came to its value from below, as in the recording.
- The spot alignment, the corrector's beam tilt, the diff focus and the image focus of the
  alignment guide have no script. The guide has no procedure for the spot alignment. The
  corrector's beam tilt is set in its own software. The diff focus waits for a discussion with
  the principal.
- The objective stigmator has no script now (2026-11-30). The guide uses the FFT of an image of
  amorphous carbon. On the simulated NEOARM the FFT shows no rings, because the rings need a
  defocus that the simulated objective does not follow.
- Alignment that involves the objective lens is set aside for now (2026-11-23): OLf far from its
  row, image focus and the rotation centre. The objective stigmator came back (2026-11-25). The
  objective's focus series is also out of the fit, and E15 is set aside (2026-11-24). With the
  beam tilted at the specimen, the model does not follow how a change of OLf moves the beam.
  Predictions in MAG with OLf 9000 units off rest on the held CL1 position and objective focal
  length to about 2 px. The recording cannot reach them, because in MAG the beam leaves the
  SightX from 3000 to 6000 units off.
- Nothing here has run on the real NEOARM yet.
