# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- `temgym_core.axial_map`: `em_multi_ray_map` and `tilted_bundle_ray_maps` take `n_steps`, a static
  number of integrator steps spent only where the mesh needs them (none on the zero-length pieces
  left by clipped knots, one on field-free pieces), and `drift_unenergised`, which also treats
  un-energised lenses and deflectors as field-free. `aperture_pupil_and_specimen_map` takes
  `n_steps_aperture` and `n_steps_specimen`. `em_step_budget` returns the step count that
  reproduces the default mesh without its wasted steps. Without these arguments nothing changes.
- `em_multi_ray_map` and `tilted_bundle_ray_maps` take `n_dirs`, the number of Taylor-jet
  directions the map is recovered from. The default oversamples (28 at third order); the minimum of
  20 gives the same map up to rounding at proportionally lower cost. The Titan benchmark uses 20 for
  the lower column.
- `em_multi_ray_map`, `tilted_bundle_ray_maps` and `aperture_pupil_and_specimen_map` take
  `compose_steps`. With it, values on a GPU with a working Pallas (Triton) backend are built by
  integrating only the chief rays step by step, expanding the Taylor map of every step at once and
  composing the step maps with a tree of matrix products. The map agrees with the default to about
  1e-12 of its largest coefficient. The work grows with bundles times steps (including an outer
  `vmap` batch), so it suits long integrations of few bundles. Derivatives, the CPU and GPUs
  without that backend are unaffected.
- `aperture_pupil_and_specimen_map` takes `n_dirs_specimen`, forwarded as `n_dirs` to its
  source -> specimen map.
- `em_multi_ray_map`, `tilted_bundle_ray_maps` and `aperture_pupil_and_specimen_map` take
  `tangent_chunks=(n_chunks, n_active)` for first derivatives in forward mode. The integrator steps
  are split into chunks that are integrated side by side and composed; under `jacfwd` each chunk
  carries only the `n_active` tangents that act on it directly, chosen at run time, plus four
  chief-ray directions shared by all parameters. Derivatives agree with the default to about 1e-12
  of the largest entry. If more than `n_active` parameters act on one chunk the derivatives are
  NaN rather than wrong.

### Changed
- `em_multi_ray_map` on a GPU keeps the ray state as separate component arrays inside the
  integrator loop, which roughly halves the number of kernels per step. Results are unchanged; the
  first call compiles more slowly. On CPU the previous layout is kept.
- `em_multi_ray_map` evaluates the axial field for all steps once before the integrator loop, takes
  square roots of Taylor series with a direct recurrence instead of JAX's `pow`/`log` rule, divides
  Taylor series with one division instead of one per order, and on a
  GPU uses a magnetic-only right-hand side on sections without electrostatic steps and carries the
  reference ray broadcast over the jet directions. Results agree with the previous code to 2e-13;
  the Titan column stages run 1.5x to 2.1x faster on a GH200.
- `em_multi_ray_map` values on a GPU with a working Pallas (Triton) backend come from one
  hand-written kernel that carries each ray through all integrator steps in registers. Derivatives,
  the CPU and GPUs without that backend keep the loop. Results agree to 2e-15; the Titan forward
  column stages run 1.3x (upper) and 2.9x (lower) faster, at the price of a slower first call.
- `examples/titan/titan_forward_benchmark.py` uses step budgets, differentiates each column half
  only against the parameters it depends on, and renders frames in a per-frame loop instead of
  `vmap`. `--legacy` restores the previous configuration.
- `render_titan_example_shot` in that benchmark takes `stencil_half` and `skip_dark_bundles`; the
  benchmark picks the splat window from the largest spot width (5x5 instead of 9x9 here) and skips
  Bragg bundles that lie entirely off the detector. Images and Jacobians agree with the previous
  render to 1e-14; the render runs 2.6x faster. Its polynomial evaluation (`poly_eval`) has a
  tangent rule that contracts coefficients before forming tangents, which makes the 52-parameter
  render Jacobian another 2.5x faster. The monomial basis is built once by multiplication and
  shared, spots of a Bragg bundle are evaluated inside the skip branch so that skipped bundles
  form no tangents, and the two grating-transmission factors stay in separate GPU kernels.
- The Titan benchmark builds the upper-column map with `compose_steps`: 2.7x faster forward at
  batch 32 on a GH200 (18.0 to 6.6 ms), ahead of the default up to a batch of about 130.
  It also recovers the source -> specimen map from 20 instead of 28 jet directions (upper
  52-parameter Jacobian 127 to 119 ms).
- The Titan benchmark takes both column Jacobians with `tangent_chunks` (upper 119 to 48 ms, lower
  86 to 46 ms at batch 32 on a GH200) and stops if a Jacobian is not finite.
- The Titan benchmark reports the full 52-parameter image Jacobian of the stencil render as its
  own stage and does not render tangents whose Stage 1 Jacobian columns are zero for the whole
  batch (42 of 52 here: 2.18 to 2.00 ms per frame).
- `render_titan_example_shot` with `skip_dark_bundles` takes one branch per frame instead of one
  per Bragg bundle when at most one bundle is lit (render 11.5 to 9.0 ms at batch 32).
- The Titan benchmark evaluates the grating transmission through a contracted tangent rule: its
  derivatives are formed once per frame instead of once per tangent (52-parameter render Jacobian
  63.0 to 58.2 ms at batch 32).
- `render_titan_example_shot` can report the lit Bragg bundles (`return_lit`) and render a single
  named bundle without the test and its branch (`lit_bundle`). The Titan benchmark's render Jacobian
  uses the flags of the forward render to do so for frames with at most one lit bundle
  (58.1 to 54.7 ms at batch 32; the forward render goes from 9.00 to 9.10 ms).
- The Titan benchmark's column Jacobians first try the smallest `tangent_chunks` reservation that
  fits its settings and fall back to the roomier one if the result is not finite (upper 47.6 to
  43.9 ms, lower 45.6 to 39.7 ms at batch 32, no fallback needed).

## [0.2.0rc1] - 2026-12-09

### Added
- NEOARM viewer (`examples/gaussian_beams/neoarm_console.py`, `neoarm_column_viewer.ipynb`): the
  lower ray view runs from the specimen to the Green Screen at full width, the beam pictures are
  titled "Beam at z" and "Beam on Green Screen", and the hologram figure shows the phase read by
  LiberTEM-holo beside the true phase.
- Two figures of one Gaussian beamlet at the edge of a biprism wire:
  `beamlet_at_biprism_edge.py` (amplitude and phase below the wire) and `beamlet_side_view.py`
  (the beamlet comes straight down and leaves the wire tilted).
- The simulated microscope has ADF1 frames in STEM mode, for hidden optics of the whole console.
  `SimulatedMicroscope.adf1_expected_image` scans the probe, the beam at the specimen from the
  present lens and deflector values, over a square field of 2 um on 512 x 512 points. The signal is
  the fraction of the probe that the specimen stops. `acquire_adf1` adds Poisson noise, and the
  simulated PyJEM's `detector.Detector("ADF1")` gives `get_detectorsetting`, `snapshot_rawdata`,
  `snapshot("tif")`, `livestart` and `livestop`. A snapshot stops the live scan, as on the NEOARM.
  `physical_setting(stem=True)` accepts STEM mode for that probe. In STEM mode the projector
  lenses take the DIFF row of the selected camera length, and a camera frame shows the probe's
  diffraction pattern at its present place. Such a frame needs the whole column and a DIFF table.
- `PolePieceLens.principal_planes(voltage)` and `GlaserLens.principal_planes(voltage)` give the
  positions of a thick lens's two principal planes, from its transfer matrix. For a strong lens
  the second plane can lie before the first.
- The legacy plot (`plot_model`, `plot_model_plotly`) and `trace_ray_paths` draw a ray through a
  `PolePieceLens` or `GlaserLens` to its first principal plane and on from its second, so the ray
  no longer jumps at the lens's centre plane. `plot_model` marks the two planes as dashed lines.
  Where a lens's planes cross, so that the second lies before the first, the ray is drawn to
  their midpoint instead. It no longer runs back along the axis. The plot breaks the ray for a short
  gap there, where the line in and the line out end apart.
  The planes of a pole-piece or Glaser lens cross at most excitations, and for a lens with the
  same field on both sides the midpoint is the centre plane. `plot_model` draws no dashed lines
  for crossed planes.
- `ABCDTransfer` takes an optional `length` (metres, default 0). The map then spans a region of
  the column: a ray at the entrance `z` leaves at `z + length`. The legacy plot draws such a
  region as a box. A long transfer block, such as a corrector that is off (free space) or that
  only images with magnification -1, is one component.
- A spot row of the simulated microscope may hold a deflector's values, such as the console's
  spot alignment `SpotA`. `SimulatedMicroscope.select_spot` (and `EOS3.SelectSpotSize`) sets that
  deflector, as the console does. `from_console` takes `SpotA` from the console's spot table.
- The simulated microscope answers the PyJEM calls that jemwrap reads. `install()` registers
  `PyJEM.sightx` (and `PyJEM.offline.sightx`) with the same `Detector` calls. `detector.set_ip`,
  `EOS3.GetAlphaSelectorEx` and `Detector3.GetScreen` / `SetScreen` exist.
- The simulated microscope has the anode (A2) wobbler of PyJEM's `GUN3.SetA2Wobbler`. While it is
  on, the console that `whole_column` receives has `A2Wobble` at +1 and -1 in turn, one per camera
  frame, and 0 while it is off. The hidden optics decide what the wobble does to the beam.
- `GlaserLens`: a magnetic lens with Glaser's bell-shaped field, set by its half-width.
  Excitation is `turns * current` and the image rotation is `Rc * NI`, as for `PolePieceLens`.
  Its centre-to-centre ray map is Glaser's closed formula, exact at any excitation, so the lens
  needs no integration. An optional `focusing` factor scales the focusing strength against the
  rotation, for a field whose shape differs from the bell. The lens accepts rays and Gaussian
  beams.
- `PolePieceLens`: a magnetic lens with Lenz's field of two iron pole pieces, set by its gap
  and bore radius. Excitation is `turns * current` as for `ElectromagneticLens`, and the image
  rotation is the same. The lens is not thin. A fourth-order Runge-Kutta integration across
  the field gives its centre-to-centre ray map, so a strong lens can focus less than a thin
  lens of the same field. The lens accepts rays only.
- `Ray.amplitude` (default 1): an absorbing component, such as `SigmoidAperture`, multiplies it
  by its field transmission at the ray. `Detector.intensity_image(rays)` adds `amplitude**2` of
  each ray to the pixel it reaches, the image of geometric optics. `ray_image` weights its rays
  by the same amplitude. Until now an aperture left
  rays unchanged, so a ray picture did not show it.
- `SeriesRay` (`temgym_core.series`): a third kind of beam beside `Ray` and `GaussianBeam`. It
  carries one ray and the derivatives of that ray along a direction of start values, and it
  runs through `run_to_end` and every component. Thin components need no new code: the base
  class applies `jax.experimental.jet` to their ray code. A series ray lives in rotating
  coordinates: `Rotator`, `RotatingLens`, `ElectromagneticLens`, `PolePieceLens` and `GlaserLens`
  add their image rotation to its `frame_angle` and do not mix x and y;
  `in_laboratory_frame()` gives laboratory coordinates. A series ray through
  `ElectromagneticLens` compiles under `jax.jit` with a traced current, thickness or stigmator
  strength.
- `ray_map` and `RayMap` (`temgym_core.ray_map`): the position, momentum and pathlength at the end
  of a column as polynomials of the start values, to fifth order by default, with the
  first-order matrix as `RayMap.matrix`.
- `RefractiveIndexLens` (`temgym_core.components`): an `ODEComponent` for a lens given by its
  refractive index, with Hamilton's equations for H = -sqrt(n**2 - p**2) and no small-angle
  approximation. `FreeSpaceExact` (`temgym_core.propagator`) is the exact free-space drift
  that belongs to it. `ray_map` takes a `propagator`.
- `Ray.slope_x` and `Ray.slope_y`: the slopes of a ray from its momenta.
- `ray_integral` (`temgym_core.ray_integral`): the complex wave on a `Detector` from an object
  wave, through the `RayMap` of a column, at an image plane, a diffraction plane or between.
  It chooses between two kernels, follows image rotation through the rotating frame, and sets
  its integration step from the fastest oscillation of the integrand. The object wave comes
  with the grid it is sampled on, a `Detector` at the object plane.
- `ODEComponent` (`temgym_core.components`): base class for a component that integrates rays
  along the axis with diffrax (new optional extra `ode`). A `SeriesRay` is integrated together
  with its derivatives, which keeps them under the step control of the solver.
- `temgym_core.render`: the differentiable GPU renderer behind `evaluate_gaussians`. Three JAX
  primitives (forward field, tangent map, adjoint map) with hand-written Pallas/Triton float64
  kernels make `method="sparse"` and `method="dense"` first-order differentiable with `jit`,
  `grad`, `jvp`, `jacfwd`, `jacrev`, `vmap` and `checkpoint`, with respect to every beamlet field
  and, in the default pixel-index mode, the detector pose (rotation, flip, pixel size, centre).
  Second derivatives raise `NotImplementedError` (use `scan`). Gradients are those of the
  cutoff-truncated sum: one pair predicate gates the forward, tangent and adjoint kernels.
- `RenderConfig` (cutoff, coordinate mode, radius classes, launch shapes; every field
  documented), `Tiles`, `evaluate_packed` and `describe_plan` (class occupancy of a bundle).
  `evaluate_gaussians(..., config=RenderConfig(...))`.
- Radius classes: beamlets are classified on the device by the footprint of their cutoff
  ellipse, each class with its own bin size, and beamlets that miss the detector are never
  visited, so a few very broad beamlets no longer slow a bundle of narrow ones and no host-side
  culling is needed. The adjoint cuts broad windows into work items of equal size and reduces
  them in a fixed order, so results are bitwise reproducible (no atomics).
- `coordinates="metre"` (`RenderConfig`): renders with the metre-space parameters and pixel
  coordinates exactly as the historical dense kernel; differentiating with respect to the
  detector pose then raises a clear error.
- Benchmark `benchmarks/render.py` (synthetic cases and mixed radii).
- `temgym_core.wave` (**experimental**): sampled wavefronts propagated through a column by linear
  canonical (Collins) transforms. `propagate(Wavefront, components, out_lattice)` splits a column at
  its thin non-linear elements (apertures, biprisms, phase plates, specimens become exact
  multiplicative masks) and applies one transform per linear span, planned from `run.column_matrix`,
  with the physical Gouy/Maslov phase taken from a chief Gaussian propagated through the same
  components (`column_transform`). Lattices are affine (rotation, scale, shear), so a Larmor rotation
  or astigmatism costs no interpolation; `input_lattice` adapts the source lattice backwards from a
  detector grid, and `resample` interpolates imported arrays between lattices with the exact
  band-limited interpolant. Three branches (matrix Fourier transform, drift + lattice map + chirp near an
  image plane, and the exact `B = 0` map) run in 0.1 to 0.5 ms at 1024^2 and 0.3 to 1.5 ms at 4096^2 on a GH200 (17 ms for the O(N^3) matrix-product mode), are
  differentiable in the field, the component parameters, the wavelength and the lattice, and `vmap`
  over the voltage for energy spread. A sampling planner raises `SamplingError` (naming the failing
  inequality) instead of returning aliased data; `check="off"` is the expert override.
  Tutorial: *Skipping planes*.
- `temgym_core.enable_x64()`, `require_x64()` and `x64_enabled()`. Propagation
  (`run_to_end`), rendering (`evaluate_gaussians`) and the simulated microscope now raise a clear error when 64-bit arithmetic is off, instead of
  silently computing in single precision. Importing the package changes no JAX setting.
- `temgym_core.__version__`, derived from git tags (hatch-vcs).
- Frozen numerical baseline (`tests/test_reference_values.py`) covering physical constants, the
  focused example column, Gaussian propagation through the biprism column and the
  coherent renderer, on CPU and GPU.
- Public constants in `temgym_core.constants` (`ELEMENTARY_CHARGE`, `ELECTRON_MASS`,
  `SPEED_OF_LIGHT`, `PLANCK`, `HBAR`, `VACUUM_PERMEABILITY`).
- Continuous integration for Linux, Windows and macOS, a GPU workflow for a
  self-hosted runner, and a tag-driven release workflow.
- Documentation skeleton (Sphinx, MyST-NB), `tools/smoke_imports.py`, a docstring
  ratchet (`tools/docstring_ratchet.py`) and a test that runs the README examples.
- Optional extras: `plot`, `widgets`, `notebooks`, `plotly`, `symbolic`, `gpu`,
  `gpu-cuda12`, `dev`, `docs`.

- `RegularPolygonAperture` (`temgym_core.components`): a field stop shaped as a regular polygon
  with a smooth edge. `fit_gaussian_lattice` (`temgym_core.source`): the weights of a lattice of
  Gaussian beamlets that reproduce a sampled target.
- `diagnose_gaussian_action_sampling` (`temgym_core.sampling_diagnostics`): for each beamlet at a
  thin component, the phase and the log amplitude that the second-order update leaves out. It
  says where beamlets are too wide for a component.
- `examples/gaussian_beams/`: six notebooks at 200 kV, each checked against a wave calculation:
  aperture diffraction (01), a bar target in amplitude and phase (03), Zernike aberrations of a
  probe (04), off-axis Seidel aberrations (05), an off-axis hologram through six elements (06)
  and a point source through a smooth aperture (07). `full_column_hologram.ipynb`: a hologram
  through the whole example column from ten million beamlets.
- `examples/gaussian_beams/neoarm_column_slider.ipynb`: a slider through the NEOARM column. It
  shows the amplitude of one coherent beam of Gaussian beamlets at any height from the gun to
  the SightX, beside a view of the rays. The specimen is a field of round particles. The column
  is `neoarm_thin_lenses.json` in the same folder, a thin-lens model of the NEOARM at MAG X40k.
- `examples/gaussian_beams/neoarm_column_viewer.ipynb`: a three-cell console for the same column,
  with its code in `neoarm_console.py`. Particles lie on one side of the beam. A button runs the
  height from the gun down to the SightX, a switch shows the rays alone, and LiberTEM-holo reads
  a hologram. It needs the package `libertem-holo`, which the `notebooks` extra installs.
- `examples/three_beams_one_column.ipynb`: a `Ray`, a `GaussianBeam` and a `SeriesRay` through one
  column, and the three results side by side. `examples/series_ray/single_ray_imaging.ipynb`: the
  transfer matrix and images of a two-lens column from one ray.
- `tests/test_three_image_methods.py`: the ray integral, the Gaussian beamlets and the sampled
  wave give the same complex wave on one column, at an image plane and at a diffraction plane.

### Changed
- The ground truth of the NEOARM example (`examples/microscope_inversion/fitting/neoarm_model.ipynb`
  and `neoarm_truth.json`) keeps the measured coil strengths of the projector lenses: equal for
  IL1, IL2, IL3 and PL1, with the intermediate lenses opposite to PL1. Its fit to the console's
  labels adjusts each lens's gap, bore and position, and the objective's field after the
  specimen. The objective turns the image in proportion to OLf, an assumption. The image's turn
  now follows the console's sums of DAC values: within 1.4 degrees from MAG 8k to 600k, where
  the console holds IL1 + IL2 + IL3 near PL1 + OLf. The labels fit to 1.3 % rms (2.3 % before).
  `examples/gaussian_beams/neoarm_thin_lenses.json` holds the thin-lens numbers of this truth,
  now for the rows X8000 to X2.0M.
- In the simulated microscope, `EOS3.GetCurrentMagSelectorID` returns the selector index as an
  integer, as PyJEM does, not `[index, value]`. A detector's `BinningSize` and
  `OutputImageInformation.ImageSize` are `{Width, Height}` mappings, as in PyJEM, not integers.
- Gaussian beamlets go through a column about five times faster on a GPU. The free-space step,
  the lens rotation and the thin-element update now do their 2 by 2 matrix algebra entry by entry,
  which the GPU fuses into one pass over the bundle; the results agree with the old ones to 1e-14.
  Ten million beamlets through the ten elements of the example column take 0.15 s (0.77 s before).
- `evaluate_gaussians` on a `Detector` packs the bundle and builds the pixel map inside one compiled
  call. A plain call no longer pays about 40 ms of dispatch per image: 100 000 beamlets of waist
  2.5 px render in 6 ms (49 ms before), and ten million in 0.11 s (0.22 s before).
- The sparse renderer looks for the beamlets near a pixel in finer bins. `RenderConfig` has a new
  option `bins_per_radius` (default 4; 1 is the old 3 by 3 search), and a pixel visits only the bins
  inside the largest footprint of a radius class. Ten million beamlets of waist 2.5 px render 1.5
  times faster, and beamlets wide on the detector 1.7 to 2 times faster. The image is the same
  truncated sum. `RenderPlan` gains the field `reach`.
- The sparse Gaussian renderer has a second forward kernel, the block kernel, for beamlets
  that are wide on the detector. It is the default for beamlets of 32 px or more
  (`RenderConfig.block_radius`; `None` turns it off). A GPU program owns a block of rows, visits the beamlets one at a time and steps the
  complex factor of a beamlet along each pixel row with two complex products. Ten million
  beamlets through the example column: 11 ms against 35 ms for the render, 17 ms a frame.
  Round beamlets of waist 6.5 to 40 px: 1.1 to 1.7 times faster. Both kernels are equally close
  to a sum in quadruple precision; they round differently, by about 1e-16 of the largest
  phase of a pair. New options `block_rows` and `block_pixels`.
- `Ray.dx` and `Ray.dy` (and the same fields of `GaussianBeam` and `SeriesRay`) are transverse
  momenta: the direction cosines times the refractive index. They were documented as slopes.
  The small-angle model computes the same numbers with either meaning, so no result of
  `FreeSpaceParaxial` changes. Beyond small angles, a thin element changes the momentum by the
  gradient of its optical path exactly, and every step keeps the pathlength consistent with
  the positions. The names stay for now.

- `KrivanekLens` writes its aberration function in x and y (`W_krivanek_cartesian`). The polar
  form switched to a quadratic expression on the axis, so derivatives above second order were
  zero there. The field `axis_eps` is gone.
- **Breaking:** `pathlength` is now the *excess* optical path, for rays and Gaussian beamlets alike:
  what is accumulated beyond straight-line axial travel from the launch plane. Free space adds
  `d * (dx**2 + dy**2) / 2` (`FreeSpaceParaxial` used to add `d`), a thin element adds its
  optical path and kicks the slope by that path's gradient, and a ray parallel to the axis
  accumulates none. The common carrier `k * (z - z0)` is the same for every beamlet of one
  voltage and drops out of intensities. `FreeSpacePropagator`, `HardEdgeSolenoid` and
  `DoubleDeflector` lose their `include_axial_path` argument (the behaviour of
  `include_axial_path=False` is now the only one), and `FreeSpaceDirCosine` adds `(N - 1) * d`.
  The README ray example prints `pathlength=-0.048125` instead of `0.88875`.
- Rays and Gaussian beamlets now follow the same chief ray through every component, and a test
  (`tests/test_ray_gaussian_consistency.py`) holds them together: `GaussianActionComponent` gains
  a ray branch (the element's optical path plus a slope kick by its gradient), so `PhaseBiprism`,
  `ZernikeAberration`, the constant/linear/quadratic phase shifts and the specimen phase objects
  accept rays; `HardEdgeSolenoid` rays accumulate the quadratic action its Gaussian branch
  already had (they used to add the body length only); `KrivanekLens` rays follow the lens's
  `phase_shift` (they used to replace the path with the aberration function of the ideal slope);
  `DeflectionBiprism` adds `def_x * |x|` (it added `dx * x + dy * y`).
- **Behaviour:** `method="spatial"` is now `"sparse"` (alias kept) and `"gpu_kernel"` is
  `"dense"` (alias kept); both are differentiable. `"sparse"` no longer sends the whole bundle to
  the dense kernel when one beamlet is broad: on the hologram notebook's 160,801-beamlet bundle
  on a 1024 x 1024 camera the forward render takes about 20 ms instead of 4.4 s.
- **Behaviour:** the GPU renderers evaluate in the detector's pixel-index frame by default
  (`RenderConfig(coordinates="index")`), which re-rounds the packed parameters. Fields differ
  from the historical dense kernel by rounding, and by about 1e-7 of the peak for phases of
  1e10 rad; use `coordinates="metre"` for the historical arithmetic (it agrees to 1e-12 of the
  peak). `scan` is unchanged.
- **Behaviour:** a beamlet with a non-finite field contributes zero and receives a zero gradient
  on the GPU renderers; before, NaN spread to every pixel. A beamlet whose `Im Q_inv` is not
  positive definite is summed by every pixel, without forcing the rest of the bundle onto the
  dense kernel.
- `evaluate_gaussians` keywords `tile_pixels`, `tile_beams`, `spatial_cutoff` and `spatial_bins`
  default to `None` (tuned values); explicit values still work and `tile_beams` may be any power
  of two. `gaussian_image(tile_beams=...)` defaults to `None` for the same reason.
- **Breaking:** `transfer_matrices` constructors return NumPy arrays by default. Pass
  `xp=jax.numpy` for JAX or `xp=sympy` for symbolic matrices (the `symbolic` extra).
  Previously the default was SymPy, which was not a declared dependency, so the module
  could not be imported from a clean install.
- Python 3.11 or later; JAX `>=0.10.2,<0.11`; `interpax>=0.3.15`; NumPy `>=2.0`.
- `ase` and `numba` are no longer dependencies. The physical constants are explicit and
  numerically identical to the values previously taken from `ase.units`.
- `temgym_core.plotting` raises an `ImportError` naming the `plot` extra when Matplotlib is
  missing.
- The source distribution is 340 kB instead of 240 MB.

### Removed
- The microscope model and the calibration code of 0.1: `temgym_core.microscope` (`Microscope`,
  `CurrentTable`, `find_imaging_condition`), `temgym_core.calibration`,
  `temgym_core.optimization`, `temgym_core.moments`, `temgym_core.scattering`,
  `temgym_core.reflection_calibration` and `temgym_core.experimental`, with their tests. The
  examples `examples/sem_reflection/`, `examples/microscope_models/` and
  `examples/holography/gaussian_biprism_hologram.ipynb` went with them, and so did the folder
  `archived/`. `examples/microscope_inversion/` and
  `temgym_core.pyjem_simulator` take their place.
- The plots of `temgym_core.plotting` that drew the removed microscope model. The legacy plot
  (`plot_model`, `plot_model_plotly`, `plot_abcd_profile`, `trace_ray_paths`) stays.
- `FreeSpaceDirCosine`. It moved a ray by dx / (1 + dx**2 + dy**2) per unit length, which is
  not a straight line for any meaning of dx. Use `FreeSpaceExact`.
- Private helpers `evaluate._build_spatial_bins`, `_SpatialBins`, `_spatial_kernel`,
  `_evaluate_spatial` and `_evaluate_gaussians_spatial`, replaced by the plan of
  `temgym_core.render.plan` (`describe_plan` is the supported diagnostic).
- Commented-out test modules (`test_gaussians_old.py`, `test_gaussian_taylor_old.py`),
  two skipped tests for an unimplemented Gaussian ABCD propagator, and the legacy
  `.flake8`, `MANIFEST.in` and `test_requirements.txt` (superseded by `ruff` and the
  `dev` extra).

### Fixed
- `SigmoidAperture`'s Gaussian action was singular at the aperture's exact centre: the plain radius
  has a conical tip whose Hessian is about `1 / eps` (-1e15 1/m² for `radius / edge_width = 16`), so
  a beamlet centred exactly on the axis, such as the middle one of an odd lattice, left several times
  narrower. The distance is now softened over a twentieth of the edge width. Beamlets more than a
  tenth of an edge width from the centre, and the profile at the edge, are unchanged.
- `gpu_kernel_available()` cached "no GPU" for the whole process when its first call happened
  while JAX was tracing (inside `jit`, `grad` or `vmap`), because the probe could not convert a
  tracer; `evaluate_gaussians(method="auto")` or `"sparse"` then silently used the far slower
  portable renderer (88 s instead of 50 ms on the hologram bundle). The probe now runs eagerly
  in a worker thread.
- `rectangular_input_wave` and `square_input_wave` normalised with the requested aperture area
  instead of the area the beamlet lattice actually covers, so the coherent sum had an interior
  intensity of ((L/d)^2/N)^2 rather than `amp`^2: 0.68 for a 40 um aperture with 22 x 22
  beamlets, 0.81 for 39.9 um with 21 x 21, and about 0.99 at hologram scale. The interior
  intensity is now `amp`^2 whatever the lattice size. Fringe period and contrast are unchanged;
  absolute intensities (and anything scaled from them) change by a factor N/(L/d)^2 (10% for the
  reference biprism column), and `tests/reference/` was regenerated.
- The README and the code map no longer describe `KrivanekLensCartesian` and Seidel ray
  support, which do not exist yet; every README example now runs in the test suite.
