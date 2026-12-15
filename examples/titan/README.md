# The Titan 300 (3217) of EDMORE in TemGym

> **Looking to profile or speed up the full-column nonlinear GPU forward model & 52-parameter Jacobians?**
> Start directly at **[`FORWARD_PROFILING.md`](FORWARD_PROFILING.md)** and run `python examples/titan/titan_forward_benchmark.py`.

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

The script computes each setting in three ways. It integrates the paraxial rays itself, as emtwin
does. It traces rays with TemGym through one `AxialFieldLens` that holds the sum of all the cut-off
fields from the specimen to the camera. And it uses one TemGym `GlaserLens` per lens, a full bell.

| Setting | Integrated rays | TemGym `AxialFieldLens` | TemGym `GlaserLens`, one per lens |
|---|---|---|---|
| 16 LM magnifications | equal to the label, within 0.0001 % | equal to the label, within 0.0001 % | from -14.6 % (27.5x) to +2.1 % (930x), and not in focus |
| 21 camera lengths | equal to the label, within 0.0001 % | equal to the label, within 0.0001 % | cannot start at the specimen |
| nominal TEM | 1079x (EDMORE's challenge says about 1100x) | 1079x | cannot start at the specimen |

- The image rotation from the specimen to the camera is 299 to 493 degrees in LM, 534 to 664
  degrees in diffraction, and 455 degrees at the nominal TEM setting. TemGym gives the same angles.
- With one `GlaserLens` per lens, the image is not in focus on the camera. A ray that leaves the
  specimen at 1 mrad lands 0.22 mm (27.5x) to 1.34 mm (930x) away from the image point.
- The objective needs 3.70 T to image the specimen on the SA aperture plane. The file holds
  1.84 T, which is the starting value of emtwin's solver. The camera lengths come out right only
  with the solved field.
- The script takes about 20 minutes on one CPU. Most of it is the 21 focus solves of the objective.

## AxialFieldLens

`AxialFieldLens` is a new TemGym component. It takes the magnetic field on the axis, sampled at
equal steps, and spans the column from its first sample to its last. It integrates the paraxial ray
equation in the rotating frame and turns the result by the integral of the field. So it carries
overlapping and cut-off fields, a measured field, and a specimen inside the objective field. Its
tests compare it with `HardEdgeSolenoid` for a uniform field and with `GlaserLens` for a wide bell.

- It follows rays and series rays. It refuses Gaussian beams, because a long field has several
  crossovers and the coherent factor would need the Gouy phase of each.
- Where an end lies inside the field, its slopes are the canonical slopes: the slopes of the
  rotating frame, turned into the laboratory frame. Outside the field they are the directions of
  flight.

## Open questions

- Should `AxialFieldLens` also carry Gaussian beams? It would need short pieces of field or the
  Gouy phase of every crossover.
- The Titan numbers are the design of a digital twin, not measurements. The half-widths (8, 5,
  2.5 and 2 mm) look chosen. The image rotations of the twin come from a Talos F200X table. Which
  real Titan measurements could we get?
- The gun lens and the accelerator are left out. The first-order model starts at the specimen.

## Full-column nonlinear forward model & GPU profiler (`titan_forward_benchmark.py`)

`temgym_core.axial_map` provides general multi-chief-ray `jax.experimental.jet` (`Dopri5`) axial
electromagnetic transfer maps (`section_ray_map`, `em_multi_ray_map`,
`aperture_pupil_and_specimen_map`, `tilted_bundle_ray_maps`), periodic grating cell-overlap
transmission (`periodic_grating_transmission_1d`), and local-stencil Gaussian detector splatting
(`fast_gaussian_splat`). `titan_forward_benchmark.py` composes those general primitives on the full
300 kV Titan column (`z = 0` einzel gun lens + 6-stage `tanh` accelerator + 9 cut-off Glaser bells +
5 flat-top `tanh` dipoles + C2 aperture + 5-spot Au `{200}` reflections).

To profile forward evaluation and 52-parameter forward-mode Jacobians (`jax.jacfwd` / `jax.jvp`)
standalone without external downloads:

```bash
python examples/titan/titan_forward_benchmark.py
```
