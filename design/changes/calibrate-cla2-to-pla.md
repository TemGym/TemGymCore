# Change: calibrate PLA against CLA2, so that the direct beam stays still while CLA2 tilts

Status is first script built. Path is small.

## 1. Need

The principal, 2026-12-01: "I am doing a 4D stem acquisition, and when I tilt the beam with CLA2,
the 4D stem image that we make from summing the diffraction pattern shifts." PLA can shift the
pattern back to the centre. The pattern then stays at one place on the camera for every tilt. The
principal, the same day: "we will need to use a vacuum beam ok - so its effectively a CLA2 to PLA1
calibration routine is what I need", and "the calibration is how to centre the beam when CLA2 tilts
the beam with PLA".

The need is one matrix of PLA units per CLA2 unit, which a script learns with the direct beam in
vacuum. With each tilt, a 4D-STEM run then sets PLA = centred PLA + matrix @ (CLA2 change).

## 2. What the script does

`scripts/calibrate_cla2_to_pla.py` runs in DIFF with no specimen and the beam not scanned.

1. PLA centres the beam with `centre_beam`. Its two trial kicks give PLA's shift per unit.
2. CLA2 kicks along x and y give CLA2's shift per unit. `find_beam` finds the beam each time.
3. The matrix is `-inv(PLA's px per unit) @ CLA2's px per unit`. The script saves it with the
   centred PLA to `output/calibrate_cla2_to_pla/<time>/cla2_to_pla.json`.
4. The script tilts the beam with CLA2 changes that the fit did not use, one of them diagonal. After
   each tilt, PLA from the matrix centres the beam. The script prints how far the beam is from the
   middle.

`notebooks/calibrate_cla2_to_pla.ipynb` shows the script, each frame it took, the result and E34.
Its console tilts the beam with CLA2 and centres it with PLA.

## 3. Limits

- jemwrap refuses a microscope in STEM mode, and `take_frame` reads the SightX only. So this
  version runs in TEM DIFF on the SightX. The Merlin and STEM mode need a jemwrap change, which is
  the principal's decision (pyjem rule 5).
- The matrix holds for one camera length, one diffraction focus (IL1) and one TiltBal.
- Nobody knows yet whether the matrix measured on the SightX holds on the Merlin.

## 4. Open questions

- Does the 4D-STEM run use STEM mode, and how does Python read a Merlin frame? This question is for
  the principal. It blocks the run on the Merlin.
- Does the SightX matrix hold on the Merlin? A check on the simulated column with its lower camera
  answers it.

Acceptance: E34.
