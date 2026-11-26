# A model of the JEOL NEOARM, and scripts that use it

This folder holds the first version of a TemGym model of the JEOL NEOARM at ER-C, fitted to what
the beam does on the SightX camera, and the PyJEM scripts that record, correct and align the
microscope. Every script runs on a simulated NEOARM first; the same text runs at the microscope
with one switch changed. The requirements are in `design/requirements.md`, the acceptance examples
in `design/examples.md`, and the record of how this version was built in
`design/changes/neoarm-first-version.md`.

## What is in this folder

- `scripts/`: every script that runs at the microscope, the functions they share
  (`microscope_functions.py`), the simulated NEOARM (`simulated_neoarm.py`, with
  `hidden_condenser.json`), and the two fits of the start values (`fit_condenser.py`,
  `fit_projector_lenses.py`).
- `notebooks/`: notebook 1 (`neoarm_model.ipynb`), notebook 2 (`neoarm_fit.ipynb`),
  `alignment.ipynb` and `alignment_window.ipynb`.
- `recordings/`: the small tables that the fits read. The console's lens tables of 2026-11-17
  (`console_tables_2026-11-17.json`), the real recordings of 2026-11-10 that set the start
  values, and the simulated recording that notebook 2 fits.
- `neoarm_column_diagram.json`: the positions of the column's parts, read from the
  engineering drawing.
- `condenser.json` and `projector_lenses.json`: the start values that `fit_condenser.py` and
  `fit_projector_lenses.py` write and notebook 1 reads. `hidden_condenser.json` belongs to the
  simulated NEOARM.
- `neoarm_fit.json` and `neoarm_response.json`: what notebook 2 writes.
- `output/` (frames that the scripts save) and `data/` (the real frames and zips of the
  sessions of 2026-11-10 to 2026-11-18) are kept on this disk only. Git ignores both.

The earlier version of this folder (the predictor and two-camera notebooks, the
`at_the_microscope/` scripts) and `examples/virtual_neoarm/` were removed on 2026-11-24. Git
history keeps them.

## Before you start

- Run the scripts from `scripts/` and the notebooks from `notebooks/`, with the repository's
  Python environment (`../../../.venv`). They read the recordings and json files from this
  folder.
- The scripts talk to the microscope through jemwrap (`../../../jemwrap/src`), which spaces every
  call to the microscope and refuses values that a script must not change.
- Each script has `SIMULATED = True` at the top. Then `import PyJEM` finds the simulated NEOARM of
  `simulated_neoarm.py`, a microscope that hides its own numbers, and nothing touches a real
  instrument. At the microscope the switch is `False`; nothing else changes.
- A rehearsal (a run on the simulated NEOARM) runs on the CPU: put `JAX_PLATFORMS=cpu` in front
  of `python`, for example `JAX_PLATFORMS=cpu ../../../.venv/bin/python centre_beam.py`. JAX uses
  every core it finds. On the 2026-11-22 machine `centre_beam.py` took seconds,
  `shift_balance.py` under a minute and `tilt_balance.py` about 10 minutes. The fit of
  notebook 2 runs best on a GPU (about 5 minutes there).
- The notebooks open in Jupyter with the kernel of `../../../.venv`; the `.ipynb` files hold the
  outputs of their last run, so they can be read without running them.
- The simulated NEOARM can hold a specimen: `install_simulated_neoarm(specimen=CROSS_GRATING)`
  shows its shadow (rays), and `wave_beamlets=127` images it with one coherent Gaussian beam
  through the whole column (about 0.08 s a frame on the GPU after a first compilation of about
  9 s). `condenser_hole=4` selects the 10 um condenser aperture, which limits the beam.
- Each rehearsal from the command line starts a new simulated NEOARM, in the state of the
  console's MAG 40k row. Nothing carries over from one script to the next. At the microscope it
  does. The simulated NEOARM's gun has drifted since its alignment. So `centre_aperture.py`,
  `record_lens_changes.py` and the gold ruler find no beam when they run alone. Rehearse them after
  `gun_alignment.py` on one simulated NEOARM, in one Python session, as `alignment.ipynb` does.
  `gun_alignment.py`, `stigmators.py`, the balance scripts and `centre_beam.py` run alone.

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
2. **The scripts it runs**, the same files that run at the microscope, in this order:
   - `gun_alignment.py`: the gun's shift and tilt (GunA1, GunA2), set together. Then a change
     from spot size 5 to 1 does not move the beam, and the anode wobbler only breathes it (E27).
     It runs first. On the simulated NEOARM the drifted gun sends the beam past the small
     aperture hole.
   - `centre_aperture.py`: the condenser aperture selected on the console, centred so that CL3
     through the crossover does not move the beam (E21).
   - `stigmators.py`: the condenser and objective stigmators (CLs, OLs), set together. Then the
     spot is round before and after the condenser's crossover, and through a small objective
     defocus (E28).
   - `tilt_balance.py` and `shift_balance.py`: the condenser pivot points (E10). The tilt balance
     comes first, as in the guide. The shift balance works in DIFF and keeps the pattern in the
     middle with the projector deflector PLA. Each script steps its balance along the measured
     slope of the swing and halves the step after a step that does not help. So it makes no
     assumption about how the balance acts (E29).
   - `ht_centre.py`: the condenser alignment tilt (CLA2) with the HT wobbler, on a specimen with
     features in focus (E24). It stops where CLA2 cannot lower the swing and reports the rest.

### Part 2: the predictor

3. **`record_lens_changes.py`: the recording.** It goes through the MAG rows X8000 to X500k and
   the DIFF camera lengths 8 cm to 2 m. It centres the beam (CLA1 in MAG, PLA in DIFF), kicks it
   (CLA1 in MAG, CLA2 in DIFF), moves each projector lens and the objective's fine focus, changes
   the spot size, and brings lenses to their values from below and, at a few rows, from above. At
   three DIFF rows it moves OLf up to 9000 units. Notebook 2 leaves these focus series out
   for now (E15 is set aside). It saves every frame and a table in
   `output/record_lens_changes/<time>/`. The
   recording that notebook 2 uses is
   `recordings/lens_changes_simulated_aligned_2026-11-25.csv`. It was taken after the whole
   alignment of part 1, in one session on one simulated NEOARM.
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

- `neoarm_model.ipynb` (notebook 1): the column as TemGym components, with the start values of
  the fit. Its lenses are Glaser lenses, as in notebook 2. It holds the corrector off, as
  notebook 2 and `fit_condenser.py` do.
- `balance_versions.ipynb`: the two balance scripts on six versions of how the balance acts. No
  source says how the NEOARM's balance acts with the wobbler off (E29).
- `alignment_window.ipynb`: runs one script and shows, while it runs, the fitted column, the
  SightX frame with the model's beam, and what the script prints (E11).
- `microscope_functions.py`: the functions that more than one script needs. They find the beam
  and its shape, centre it, find a lost beam, wobble a deflector and set a balance. They also
  bring any deflectors to where a measured vector is zero (`bring_to_zero`), bring a lens from
  below, and measure a shift of features.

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

- The anode (A2) wobbler: `gun_alignment.py` takes two frames with it on and reads the swing from
  their difference. The simulated wobbler changes side at each frame. A real one may swing
  continuously, and then the swing's sign changes from one measurement to the next. Check that the
  wobbler and the frames keep step before trusting the gun's result.
- How a balance acts with the wobbler off is not known (`balance_versions.ipynb`). A short
  measurement answers it. Step TiltBal and ShiftBal with the wobbler off and with CLA2 or CLA1
  moved, and watch an x wobble for a swing along y (the console's ANGLE BALANCE).
- `set_balance` leaves a balance alone below a swing of 0.5 px, a value from the simulator's
  noise of about 0.1 px. With more noise at the real SightX, the balance scripts may end each
  magnification by halving their step to one unit, which takes longer.
- The objective stigmator reads the shadow of a converged beam through a small OLf defocus. Check
  it once against the FFT of a carbon film.

- The HT wobbler's amplitude and frequency are not known. The simulated wobbler changes side at
  each frame. A real one swings continuously, so a frame catches some point of the swing, or a
  blur of it. `ht_centre.py` measures the spread of the features' positions over six frames.
  Check by eye that the swing it reports matches what the screen shows.
- The wobble amplitudes of the balance scripts (`WOBBLE_DAC`) were chosen on the simulator. A
  balance whose wobble moves the beam less than 0.5 px is left as it is, and E10 then passes.
  If the real wobble is too small to see, raise `WOBBLE_DAC` before trusting that pass.
- The scripts that converge a spot in DIFF (`shift_balance.py`, the gold ruler) do not limit the
  dose on the SightX. Check the exposure first.
- `centre_aperture.py` assumes that CL3 at X8000 puts the beam near its crossover, and it waits
  0.2 s after each aperture move. The aperture motor may need longer.
- The beam-shift and beam-tilt ranges of CLA1 and CLA2 are assumptions (about 50 um and 38 mrad
  over half the range). The real recording of 2026-11-10 agrees for CLA1.
- In DIFF at the shortest camera lengths the recording kicks CLA2 by up to 20000 units, about
  20 mrad of beam tilt on the simulator.

## What to expect on the simulated NEOARM

The simulated NEOARM has the corrector off and a condenser matched to the console's spot table. It
starts from a recent alignment that is nearly right, with every lens from below. Since the
alignment, its gun has drifted, and its condenser and objective lenses are astigmatic.

- `alignment.ipynb` (2026-11-25), before and after the first pass:
  - the gun: spot size 5 to 1 moves the beam 14.6 px, then 0.9 px. The anode wobbler swings it
    25.8 px, then 0.1 px.
  - the aperture: the beam moves 14.1 px through the crossover, then 0.1 px.
  - the stigmators: the condenser's spot has an ellipticity of 0.20, then 0.021. The objective's
    part is 0.19, then 0.007.
  - the tilt wobbler swings the beam 1.6 px at X30k, then 0.0 px. The shift wobbler swings the
    spot 19.2 px at 80 cm, then 0.5 px.
  - the HT wobbler swings the image 6.0 px, before and after `ht_centre.py`. CL1 and CL3 sit off
    the axis, and the spot alignment has no script.
  - The second pass changes nothing.
- `balance_versions.ipynb`: on five of six versions of how a balance acts, both balance scripts
  end under 10 px. On the version with turned coils they end at 30 px (MAG) and over 200 px
  (DIFF). They say that the balance does not change that part.
- Notebook 2 (2026-11-25, the recording after the whole alignment, Glaser lenses, without the focus
  series, the corrector held off, from the corrector-off start of 2026-11-26). The best of 36
  starts reaches a misfit of 341, with the mirror -1. Ten of the 18 starts with that mirror reach
  it.
  - E1 and E2: the kept-back MAG rows are within 0.21 px rms and the DIFF rows within 0.09 px.
    The beam sizes are within 0.2 %.
  - E3: the settings with several lenses moved at once are within 0.3 px.
  - E14: spot 0 is within 1.1 px.
  - E9 passes. With each held number moved by its plausible error, the refits move the kept-back
    predictions by at most 0.10 px. The largest is the objective's focal length, 20 % longer.
  - E25 passes. With each projector lens 3000 units outside the recorded range, the held numbers
    move a prediction by at most 0.38 px.
  - The check of the held numbers finds the seven expected freedoms. Two of them are among the
    fitted numbers, one along x and one along y. Each moves the four projector lenses and the
    camera to one side together. No prediction changes with them, and the allowed errors of the
    lens centres hold them.
  - Some fitted numbers are not the microscope's. The objective's gap ends at 0.011 mm, and the
    pivot plane of CLA1 ends about 1000 mm above the specimen. Only the predictions are tested.
  - The rulers give 7.91 nm per px at MAG X40k and 0.2287 mrad per px at DIFF row 10.
  - The whole notebook takes about 6 minutes on a GPU.
- `record_rulers.py`: the grating's period is 58.53 px and the gold 111 ring 46.58 px. The script
  finds CL3 where the three gold rings match best.

## What this version does not do

- The model does not follow a change of TiltBal or ShiftBal, and `neoarm_response.json` holds
  only for the balances of the fitted recording.
- The model's beam assumes that every lens came to its value from below, as in the recording.
- The spot alignment, the corrector's beam tilt, the diff focus and the image focus of the
  alignment guide have no script. The guide has no procedure for the spot alignment. The
  corrector's beam tilt is set in its own software. The diff focus waits for a discussion with
  the principal.
- The objective stigmator uses the beam itself (`stigmators.py`). The guide uses the FFT of an
  image of amorphous carbon. On the simulated NEOARM the FFT shows no rings, because the rings
  need a defocus that the simulated objective does not follow.
- Alignment that involves the objective lens is set aside for now (2026-11-23): OLf far from its
  row, image focus and the rotation centre. The objective stigmator came back (2026-11-25). The
  objective's focus series is also out of the fit, and E15 is set aside (2026-11-24). With the
  beam tilted at the specimen, the model does not follow how a change of OLf moves the beam.
  Predictions in MAG with OLf 9000 units off rest on the held CL1 position and objective focal
  length to about 2 px. The recording cannot reach them, because in MAG the beam leaves the
  SightX from 3000 to 6000 units off.
- `find_lost_beam` (in `microscope_functions.py`) has no caller yet. It is the routine for a beam
  lost off the SightX.
- Nothing here has run on the real NEOARM yet.
