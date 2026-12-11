# The Titan 300 (3217) of EDMORE in TemGym

EDMORE's TEM twin describes a Thermo Fisher Titan 300 (3217) column in NeXus files. The script
`titan_first_order.py` reads these files and computes the first-order optics from the specimen to
the BM-Ceta camera. It downloads the files from EDMORE at commit `89da5c7` into `edmore/`. The files
are not in this repository, because EDMORE says the Titan twin has its own licence terms.

```bash
python examples/titan/titan_first_order.py
```

## What the column holds

Every lens is a Glaser bell with a half-width and a peak field (T). emtwin cuts each bell off at
20 half-widths and lowers it so that it ends at zero there. The specimen sits at the centre of the
objective field, 900 mm below the source. The BM-Ceta camera is at 1610 mm.

The files have two lens programs for the four lenses below the objective (diffraction,
intermediate, P1, P2). The low-magnification program has 16 rows from 27.5x to 930x, with the
objective off. The camera-length program has 21 rows from 18.5 mm to 2050 mm. The other settings
are "focus" conditions, which emtwin solves when it builds the column.

## Results

| Setting | Integrated paraxial rays | TemGym `GlaserLens`, one full bell per lens |
|---|---|---|
| 16 LM magnifications | equal to the label, within 0.001 % | from -14.6 % (27.5x) to +2.1 % (930x), image out of focus by up to 0.2 m |
| 21 camera lengths | equal to the label, within 0.001 % | not computed, see below |
| nominal TEM | 1079x (EDMORE's challenge says about 1100x) | not computed |

- The image rotation from the specimen to the camera is 299 to 493 degrees in LM, 534 to 664
  degrees in diffraction, and 455 degrees at the nominal TEM setting.
- The objective needs 3.70 T to image the specimen on the SA aperture plane. The file holds
  1.84 T, which is the starting value of emtwin's solver. The camera lengths come out right only
  with the solved field.

## What does not fit TemGym yet

- `GlaserLens` is a full bell. emtwin's bells are cut off at 20 half-widths, which removes about
  6 % of the field integral, and neighbouring fields overlap. One `GlaserLens` per lens therefore
  gives wrong magnifications and a defocused image.
- `GlaserLens` acts at the centre of its field. It cannot start a ray at the specimen, which sits
  in the middle of the objective field.
- TemGym has no component that integrates the paraxial ray equation through a given axial
  field. Such a component would carry the Titan column, and also a measured field of any lens.

## Open questions

- Should TemGym get a component for a given axial field (or a sum of cut-off Glaser bells), so
  that the whole Titan column runs through `run_to_end`?
- The Titan numbers are the design of a digital twin, not measurements. The half-widths (8, 5,
  2.5 and 2 mm) look chosen. The image rotations of the twin come from a Talos F200X table. Which
  real Titan measurements could we get?
- The gun lens and the accelerator are left out. The first-order model starts at the specimen.
