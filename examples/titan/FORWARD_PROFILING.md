# Titan 300 Full-Column Forward Model & GPU Profiling Handover

This document is a self-contained handover for profiling and accelerating the differentiable 300 kV
Titan (3217) forward model in `TemGymCore` (`temgym_core.axial_map`), and for keeping its public API
compatible with downstream microscope-calibration / column-inversion code.

---

## 1. Quickstart (No External Data or Downloads Required)

From the root of `TemGymCore` on branch **`titan_fast_forward`**:

```bash
pip install -e .

# 1. Verify numerical accuracy (AxialFieldLens parity, 52-param jacfwd vs FD, stencil vs gemm)
pytest -q tests/test_axial_map.py tests/test_axial_field_lens.py

# 2. Run the standalone Stage 1 + Stage 2 GPU/CPU forward + Jacobian profiler
XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
python examples/titan/titan_forward_benchmark.py
```

*(Note: `titan_forward_benchmark.py` embeds the public Titan 300 geometry constants directly, so unlike
`titan_first_order.py` it performs zero network downloads and runs offline.)*

---

## 2. How Downstream Code Pulls This Branch

Downstream repos (such as `titan-column`) install or pull this branch directly:

```bash
pip install "git+https://github.com/TemGym/TemGymCore.git@titan_fast_forward"
```

and import the forward-modelling primitives from `temgym_core.axial_map` (also lazy-exported on
`temgym_core`):

- **Stage 1 — Column Polynomial Ray Maps (`src/temgym_core/axial_map.py`):**
  - `em_multi_ray_map(...)`: Expands `B` chief-ray bundles simultaneously to Taylor `order` across
    `[z_start, z_end]` through `tanh` electrostatic acceleration steps (`4.5 kV -> 300 kV`), cut-off
    Glaser bells (`20` half-widths), and flat-top `tanh` dipole deflectors using lockstep fixed-step
    Dormand–Prince RK5 (`jax.lax.scan` + `jax.experimental.jet`), sharing **one** 11-component axial
    field evaluation `(B0..B3, Dx, Dy, U0..U4)` per RK stage across all `B * n_dirs` trajectories.
  - `aperture_pupil_and_specimen_map(...)`: Traces `z = 0 -> z_c2_aperture` (`order=1`) to obtain the
    exact source solid angle `log_omega` and aperture-centered chief ray, then expands
    `z = 0 -> z_specimen` (`order=3`) around that chief ray.
  - `bragg_camera_maps(...)`: Expands `z_specimen -> z_camera` (`order=3`) around `y_spec0` (`1`
    bundle when `specimen=False`, or `5` simultaneous Au `{200}` Bragg bundles
    `0, (±θ_B, 0), (0, ±θ_B)` when `specimen=True`).
  - `section_ray_map(...)`: Post-accelerator magnetic section returning a native
    `temgym_core.ray_map.RayMap`.
- **Stage 2 — Specimen Quadrature & Detector ROI Splatting (`src/temgym_core/axial_map.py`):**
  - `aperture_source_quadrature(aperture_points, source_nodes)`
  - `periodic_grating_transmission_1d(...)`: Smooth 5-period `erf` + 2-harmonic Fourier analytical
    beamlet open-hole probability for periodic square-bar gratings (`463 nm` pitch).
  - `fast_gaussian_splat(...)`: `O(N_spots)` local `(2 * stencil_half + 1)^2` pixel-box Gaussian
    integrator matching `temgym_core.evaluate.gaussian_intensity_image` to `~1e-15`.
  - `render_aperture_bragg_shot(..., method="stencil" | "gemm")`: Full Stage-2 renderer mapping
    `(m_ap, c_sp, m_sp, c_cams)` to a `(crop_px, crop_px)` detector image.

Keep these function signatures and `tests/test_axial_map.py` passing so downstream consumers pick up
any speedups as a drop-in upgrade.

---

## 3. Measured Baseline Timings (NVIDIA A100 80GB PCIe, `float64`, Batch = 32 Settings)

Output of `python examples/titan/titan_forward_benchmark.py` (`ap_points=95` → `27,684` specimen
beamlets → `138,420` Bragg-split Gaussian spots per `64x64` frame):

| Stage & Kernel | Cold XLA Compile | Warm Batch (`32`) | Warm Per-Setting / Frame | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1A Upper Forward** (`z = 0 -> 0.90 m`, gun + accel + C2 pupil + `order=3`) | `35.75 s` | `177.40 ms` | **`5.54 ms / setting`** | Exact `log_omega` + chief ray + specimen map |
| **Stage 1A Upper 52p `jacfwd`** | `99.56 s` | `809.36 ms` | **`25.29 ms / setting`** | `4.6x` forward cost |
| **Stage 1B Lower Forward** (`z = 0.90 -> 1.61 m`, `5` Bragg bundles × `order=3`) | `18.28 s` | `79.30 ms` | **`2.48 ms / setting`** | `105` simultaneous `jet` rays *(vs ~6,500 ms in `ray_map`)* |
| **Stage 1B Lower 52p `jacfwd`** (`52` params + `4` `y_spec0` chain-rule tangents) | `70.81 s` | `7,591.13 ms` | **`237.22 ms / setting`** | **`95.7x` forward cost — primary GPU bottleneck!** |
| **Stage 2 `method="stencil"`** (`138,420` spots → `64x64` px, `9x9` local scatter) | `14.17 s` | `161.04 ms` | **`5.03 ms / frame`** | `18`-tangent JVP = **`18.09 ms / frame`** (`~52 ms` for 52p) |
| **Stage 2 `method="gemm"`** (`gaussian_intensity_image` dense separable matmul) | `17.75 s` | `195.27 ms` | **`6.10 ms / frame`** | `18`-tangent JVP = **`40.14 ms / frame`**; `|stencil - gemm|/peak = 8.6e-15` |

- **Total Forward-Only Latency (Gun → Specimen → 5-Bragg → `64x64` Image):** **`13.05 ms / frame`**
- **Total Forward + 52-Parameter Jacobian Latency:** **`~320 ms / frame`** (dominated `74%` by Stage 1B `jacfwd` and `~16%` by Stage 2 JVP scatter-add, plus `~224 s` one-time cold XLA compilation).

---

## 4. Highest-Leverage Profiling & Optimization Targets

### Target 1 (Biggest Win — ~75% of wall time & compile time): Stage 1B `jacfwd` over `scan(jet)`
- **Symptom:** Forward evaluation of `Stage 1B` (`32` settings × `5` Bragg bundles × `21` `order=3`
  directions = `3,360` jets) takes **`79.3 ms` (`2.48 ms/setting`)**, whereas `jax.jacfwd` with `56`
  tangents (`52` parameters + `4` `y_spec0` inputs) jumps `95.7x` to **`7,591 ms` (`237.2 ms/setting`)**
  and **`170 s` cold XLA compile** across Stage 1A+1B.
- **Why:** Nesting `56`-wide `jacfwd` around `105`-wide `order=3` `jax.experimental.jet` inside a
  6-stage Dopri5 `lax.scan` tracks `56 * 105 * 4 * 4 = 94,080` `float64` state scalars *per setting*
  per RK stage, spilling GPU registers heavily to local/global memory and bloating XLA HLO fusion.
- **What to try:**
  1. **Chunked `jax.jvp` (`lax.map` over chunks of 8–12 parameter tangents)** instead of monolithic
     56-wide `jacfwd`: keeps working state inside A100 registers and compiles one small JVP body!
  2. **Sparse / active-parameter differentiation:** `lower_column_ray_maps` only depends on the
     post-C2 lenses (`lz[2:]`, `7` lenses = `28` params) + `2` image deflectors (`6` params) + `4`
     `y_spec0` coords (`38` active inputs, not all `56` — `18` upper-column columns are identically
     zero before the `jc_y0 @ jy0` chain rule!). Similarly `upper_column_ray_map` only depends on
     lenses `[:6]`, deflectors `[:3]`, and `c2_z` (`34` of `52` params!).
  3. **Custom polynomial ODE pushforward or `custom_jvp` sensitivity ODE:** Propagating truncated
     multivariate polynomial coefficients (or variational equations) directly avoids `jacfwd`-of-`jet`
     altogether.
  4. **Tighter knot grid (`steps_per_piece` / adaptive knot pruning for zero-excitation lenses):**
     Inactive lenses (`peak_field == 0`) currently still insert `7` graded knots into `ends`; skipping
     or coalescing zero-field knots cuts `lax.scan` trip count by `2x–3x` on isolated-lens settings.

### Target 2: Tile-Binned Gather / Pallas Kernel for Incoherent `fast_gaussian_splat`
- **Symptom:** `fast_gaussian_splat` (`method="stencil"`) beats dense `gaussian_intensity_image`
  (`method="gemm"`) by `2.2x` on JVPs (`18.1 ms` vs `40.1 ms` for 18 tangents), but `.at[flat_idx].add`
  performs `138,420 * 81 = 11.2M` `float64` atomic adds into `4,096` pixels per frame.
- **What to try:** Reuse `temgym_core.render`'s device tile-binning + Pallas pixel-major gather
  pattern (`src/temgym_core/render/`) for real-valued separable pixel-box Gaussians (`ndtr` intervals)
  so each `64x64` pixel thread accumulates in registers with **zero global memory atomics**.

### Target 3: Upstreaming into Core `TemGymCore` Components
- Unify `AxialFieldLens` (`src/temgym_core/components/lenses.py`) and `axial_map.py` so a sequence of
  `GlaserLens`, electrostatic step elements, and multipole deflectors can automatically dispatch to
  `em_multi_ray_map` when `temgym_core.ray_map.ray_map` is called.
