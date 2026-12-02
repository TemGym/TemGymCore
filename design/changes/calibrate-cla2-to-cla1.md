# Change: CLA1 holds the STEM image still while CLA2 tilts the beam

Status is first script built. Path is small.

## 1. Need

The principal, 2026-12-01: "learn the correction matrix to fix how CLA1 can reshift the beam as
CLA2 tilts, by using cross correlated images. We need 5 images in total - a reference image, and
+- in x and y". The principal also asked for the same five images for CLA1. One measurement says
how a tilt shifts the image and the other how a shift does. "One can be used to compensate the
other - especially on the real microscope which is more non linear."

The need is one matrix of CLA1 units per CLA2 unit, which a script learns from ADF1 images. With
each tilt, a 4D-STEM run then sets CLA1 = CLA1 at the start + matrix @ (CLA2 change). The image
shift per CLA1 unit alone also re-centres the image from a measured shift.

## 2. What exists

- `scripts/calibrate_cla2_to_cla1.py` takes nine ADF1 frames (a reference, then CLA1 and CLA2
  each way along x and y). It computes both shifts per unit and the matrix, and checks the matrix
  with three new tilts. It saves everything to `output/calibrate_cla2_to_cla1/<time>/`.
- `microscope_functions.image_shift` measures a shift in two passes, because `feature_shift`'s
  taper pulls a large shift about 1.5 % towards zero.
- `notebooks/calibrate_cla2_to_cla1.ipynb` shows the script, each frame, both measurements, the
  matrix in sympy symbols, and E36. Its console has two buttons. **hold with the matrix** sets CLA1
  from the newest matrix. **re-centre with CLA1** removes a measured shift in one step.
- The simulated NEOARM gives ADF1 frames in STEM mode (E35).

## 3. Limits

- The simulated NEOARM is linear, so the matrix alone holds its image within 0.15 px. The real
  NEOARM may not be. Then re-centring from a measured shift, after the matrix's guess, helps.
- The matrix holds for one probe, one focus and one TiltBal. With the right TiltBal the simulated
  CLA2 shifts the image not at all.
- jemwrap reads ADF1 by `snapshot_rawdata`. It is untested at the NEOARM, where the usage notes say
  that a snapshot "only seems to work once".

## 4. Open questions

- Does a second ADF1 snapshot work after `livestart` at the NEOARM? This question is for the
  principal, at the next session.
- Should the script measure CLA2 at several tilt sizes, to show how far it is linear? This
  question is for the principal.

Acceptance: E36 (and E35 for the simulated ADF1).
