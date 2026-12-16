"""Standalone GPU/CPU profiler for the full 300 kV Titan (3217) forward model and 52-param Jacobians.

Profiles the two stages of differentiable full-column image formation in :mod:`temgym_core.axial_map`
without requiring external data or downloads:

1. **Stage 1 (Column Polynomial Optics):**
   - Upper column (``z = 0 -> 0.90 m``): einzel gun lens + 6-stage ``tanh`` electrostatic accelerator
     (``4.5 kV -> 300 kV``) + C1/C2/C3/MC/Obj Glaser bells + gun/beam dipole deflectors + C2 aperture
     chief-ray & log solid angle ``log_omega``.
   - Lower column (``z = 0.90 -> 1.61 m``): simultaneous 5-bundle Au ``{200}`` Bragg ``order=3``
     Taylor jets through Obj/DL/IL/P1/P2 + image dipole deflectors.
   - Forward batch (32 settings) and full **52-parameter forward-mode Jacobian** (``jax.jacfwd``).

2. **Stage 2 (Specimen Transmission & 64x64 Detector Splatting):**
   - ``95x95`` C2-aperture disk x ``2x2`` Gauss-Hermite source quadrature (``28,340`` specimen cells
     -> ``141,700`` Bragg-split Gaussian spots per shot) through periodic ``463 nm`` CrossGrating
     ``erf``/Fourier cell overlap.
   - Head-to-head comparison of ``method="stencil"`` (:func:`~temgym_core.axial_map.fast_gaussian_splat`
     ``9x9`` local scatter-add) vs ``method="gemm"``
     (:func:`~temgym_core.evaluate.gaussian_intensity_image` separable ``cuBLAS`` matrix multiply),
     both forward and 18-tangent ``jax.jvp``.

Usage::

    python examples/titan/titan_forward_benchmark.py
"""

from __future__ import annotations

import argparse
import math
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from temgym_core.axial_map import (
    aperture_pupil_and_specimen_map,
    aperture_source_quadrature,
    deflector_fields_T,
    em_step_budget,
    fast_gaussian_splat,
    first_degree_indices,
    jet_basis,
    periodic_grating_transmission_1d,
    safe_inv_2x2,
    tilted_bundle_ray_maps,
)
from temgym_core.constants import energy2wavelength
from temgym_core.evaluate import gaussian_intensity_image

jax.config.update("jax_enable_x64", True)

# Public Titan 300 (3217) optical geometry (einzel gun + 6-stage accelerator + 9 lenses + 5 dipoles).
VOLTAGE_V = 300e3
PHI0_V = 4500.0
C2_APERTURE_Z_M = 0.65694
C2_APERTURE_RADIUS_M = 35e-6
SPECIMEN_Z_M = 0.9000
CAMERA_Z_M = 1.6100

PUBLIC_E_STEPS = jnp.array(
    [
        [0.032, 0.0015, -2366.968821, 10.0],
        [0.038, 0.0015, 2366.968821, 10.0],
        [0.150, 0.0080, 49250.0, 10.0],
        [0.200, 0.0080, 49250.0, 10.0],
        [0.250, 0.0080, 49250.0, 10.0],
        [0.300, 0.0080, 49250.0, 10.0],
        [0.350, 0.0080, 49250.0, 10.0],
        [0.400, 0.0080, 49250.0, 10.0],
    ],
    dtype=jnp.float64,
)

NOMINAL_LENS_Z_M = jnp.array([0.5378, 0.6345, 0.7349, 0.8709, 0.9000, 1.0613, 1.1542, 1.2000, 1.2773])
NOMINAL_LENS_HW_M = jnp.array([8e-3, 8e-3, 8e-3, 2.5e-3, 2e-3, 5e-3, 5e-3, 5e-3, 5e-3])
NOMINAL_LENS_PEAK_T = jnp.array([
    0.3448992513856406,
    0.08702597898452924,
    0.12,
    0.08,
    3.7047095502729284,
    0.42593089889075114,
    0.40730028566941406,
    0.42314591224580655,
    0.2625749714158713,
])
NOMINAL_DEFL_Z_M = jnp.array([0.3377, 0.8148, 0.8423, 0.9504, 0.9933])
NOMINAL_DEFL_GAIN_T = jnp.full(5, 1e-4, dtype=jnp.float64)


def unpack_52_params(u52: jnp.ndarray):
    """Unpack 52 prior-scaled Titan parameters: 9x4 lens + 5x3 deflector + 1 C2 aperture z."""
    lz = NOMINAL_LENS_Z_M + 2e-3 * u52[0:9]
    lhw = NOMINAL_LENS_HW_M * (1.0 + 0.15 * u52[9:18])
    lgain = 1.0 + 0.05 * u52[18:27]
    lhyst = 0.002 * u52[27:36]
    dz = NOMINAL_DEFL_Z_M + 2e-3 * u52[36:41]
    dgain = NOMINAL_DEFL_GAIN_T * (1.0 + 0.10 * u52[41:46])
    drot = jnp.deg2rad(5.0 * u52[46:51])
    c2_z = C2_APERTURE_Z_M + 2e-3 * u52[51]
    return lz, lhw, lgain, lhyst, dz, dgain, drot, c2_z


# Of the 52 parameters, each column half only sees its own lenses and deflectors (see unpack_52_params):
# upper = lenses 0-5, deflectors 0-2 and the C2 aperture plane; lower = lenses 2-8 and deflectors 3-4.
UPPER_ACTIVE_PARAMS = np.r_[0:6, 9:15, 18:24, 27:33, 36:39, 41:44, 46:49, 51]
LOWER_ACTIVE_PARAMS = np.r_[2:9, 11:18, 20:27, 29:36, 39:41, 44:46, 49:51]
ALL_PARAMS = np.arange(52)


def scatter_param_columns(jac_active, active, n_params: int = 52):
    """Place Jacobian columns taken w.r.t. ``u52[active]`` back into zero-filled 52-parameter columns."""
    return jax.tree.map(
        lambda a: jnp.zeros(a.shape[:-1] + (n_params,), dtype=a.dtype).at[..., active].set(a), jac_active
    )


def step_budgets(u52, excs, defls, signs, *, steps_per_piece: int = 6, drift_unenergised: bool = True):
    """Integrator steps needed by the worst setting of a batch, per column section.

    Returns static Python ints ``(source -> C2 aperture, source -> specimen, specimen -> camera)`` to
    pass as ``n_steps_aperture`` / ``n_steps_specimen`` (:func:`upper_one`) and ``n_steps``
    (:func:`lower_one`). ``drift_unenergised=True`` is safe here because every one of the 52 parameters
    enters a lens field multiplied by its excitation, so an un-energised lens has zero field tangents too.
    """

    def one(exc9, defl5, signs9):
        lz, lhw, lgain, lhyst, dz, dgain, drot, c2_z = unpack_52_params(u52)
        lpeak = NOMINAL_LENS_PEAK_T * exc9 * lgain * (1.0 + signs9 * lhyst)
        dbxy = deflector_fields_T(defl5, dgain, drot)
        kw = dict(steps_per_piece=steps_per_piece, drift_unenergised=drift_unenergised)
        upper = (lz[:6], lhw[:6], lpeak[:6], dz[:3], dbxy[:3])
        return jnp.stack(
            [
                em_step_budget(0.0, c2_z, *upper, e_steps=PUBLIC_E_STEPS, **kw),
                em_step_budget(0.0, SPECIMEN_Z_M, *upper, e_steps=PUBLIC_E_STEPS, **kw),
                em_step_budget(
                    SPECIMEN_Z_M, CAMERA_Z_M, lz[2:], lhw[2:], lpeak[2:], dz[3:], dbxy[3:],
                    include_electrostatic=False, **kw,
                ),
            ]
        )

    return tuple(int(v) for v in np.max(np.asarray(jax.vmap(one)(excs, defls, signs)), axis=0))


def upper_one(u52, exc9, defl5, signs9, *, order: int = 3, steps_per_piece: int = 6, **map_kwargs):
    lz, lhw, lgain, lhyst, dz, dgain, drot, c2_z = unpack_52_params(u52)
    lpeak = NOMINAL_LENS_PEAK_T * exc9 * lgain * (1.0 + signs9 * lhyst)
    dbxy = deflector_fields_T(defl5, dgain, drot)
    return aperture_pupil_and_specimen_map(
        0.0,
        c2_z,
        SPECIMEN_Z_M,
        C2_APERTURE_RADIUS_M,
        lz[:6],
        lhw[:6],
        lpeak[:6],
        dz[:3],
        dbxy[:3],
        e_steps=PUBLIC_E_STEPS,
        phi0_V=PHI0_V,
        voltage_V=VOLTAGE_V,
        order_upper=order,
        steps_per_piece=steps_per_piece,
        **map_kwargs,
    )


def lower_one(u52, exc9, defl5, signs9, y_spec0, *, order: int = 3, steps_per_piece: int = 6, **map_kwargs):
    lz, lhw, lgain, lhyst, dz, dgain, drot, _ = unpack_52_params(u52)
    lpeak = NOMINAL_LENS_PEAK_T * exc9 * lgain * (1.0 + signs9 * lhyst)
    dbxy = deflector_fields_T(defl5, dgain, drot)
    th_b = jnp.asarray(energy2wavelength(VOLTAGE_V), dtype=jnp.float64) / 2.039e-10
    z0 = jnp.zeros_like(th_b)
    kicks_xy = jnp.stack(
        [jnp.stack([z0, z0]), jnp.stack([th_b, z0]), jnp.stack([-th_b, z0]), jnp.stack([z0, th_b]), jnp.stack([z0, -th_b])]
    )
    return tilted_bundle_ray_maps(
        SPECIMEN_Z_M,
        CAMERA_Z_M,
        lz[2:],
        lhw[2:],
        lpeak[2:],
        dz[3:],
        dbxy[3:],
        y_spec0,
        kicks_xy,
        voltage_V=VOLTAGE_V,
        order=order,
        steps_per_piece=steps_per_piece,
        **map_kwargs,
    )


def monomial_basis(x, exps):
    """Monomials ``prod_i x[n, i] ** exps[m, i]`` and their gradient; shapes ``(N, M)`` and ``(n_vars, N, M)``.

    ``exps`` must be concrete. Powers are built by repeated multiplication and looked up, which is far
    cheaper on a GPU than one floating-point ``pow`` per beamlet, monomial and variable.
    """
    exps = np.asarray(exps)
    n_vars = exps.shape[1]
    powers = [jnp.ones_like(x), x]
    for _ in range(2, int(exps.max()) + 1):
        powers.append(powers[-1] * x)
    table = jnp.stack(powers)  # (degree + 1, N, n_vars)
    factors = [table[exps[:, i], :, i].T for i in range(n_vars)]  # each (N, M)
    lowered = [table[np.maximum(exps[:, i] - 1, 0), :, i].T * exps[:, i] for i in range(n_vars)]
    phi = math.prod(factors[1:], start=factors[0])
    dphi = jnp.stack(
        [math.prod((f for k, f in enumerate(factors) if k != i), start=lowered[i]) for i in range(n_vars)]
    )
    return phi, dphi


@jax.custom_jvp
def poly_from_basis(x, coeffs, phi, dphi):
    """Polynomials ``phi @ coeffs`` of shape ``(..., N, J)``, with ``phi, dphi = monomial_basis(x, exps)``.

    ``x`` is passed only to receive tangents. The tangent rule contracts the coefficients with the
    monomial gradient first, so a tangent costs ``N * J * n_vars`` products instead of materialising a
    tangent of the whole ``(N, n_monomials)`` basis, and the basis itself is shared by every call.
    """
    return phi @ coeffs


@poly_from_basis.defjvp
def _poly_from_basis_jvp(primals, tangents):
    x, coeffs, phi, dphi = primals
    dx, dcoeffs = tangents[:2]  # the basis is a function of a gradient-free copy of x
    dout = phi @ dcoeffs
    for i in range(x.shape[1]):
        dout = dout + (dphi[i] @ coeffs) * dx[:, i, None]
    return phi @ coeffs, dout


def poly_eval(x, coeffs, exps):
    """Evaluate polynomials ``sum_m coeffs[..., m, j] * prod_i x[n, i] ** exps[m, i]``; shape ``(..., N, J)``."""
    return poly_from_basis(x, coeffs, *monomial_basis(jax.lax.stop_gradient(x), exps))


def grating_transmission(u, sigma, period_m: float, hole_fraction: float, offset_m: float = 0.0):
    """:func:`~temgym_core.axial_map.periodic_grating_transmission_1d` with a contracted tangent rule.

    The transmission is a sum of twenty error-function terms per beamlet. Its derivatives with respect
    to the position and the footprint are formed once, so every tangent costs two products per beamlet
    instead of a pass through all the terms.
    """

    def value(uu, ss):
        return periodic_grating_transmission_1d(uu, ss, period_m, hole_fraction, offset_m)

    @jax.custom_jvp
    def transmission(uu, ss):
        return value(uu, ss)

    @transmission.defjvp
    def _transmission_jvp(primals, tangents):
        uu, ss = primals
        out, by_u = jax.jvp(lambda a: value(a, ss), (uu,), (jnp.ones_like(uu),))
        by_s = jax.jvp(lambda b: value(uu, b), (ss,), (jnp.ones_like(ss),))[1]
        return out, by_u * tangents[0] + by_s * tangents[1]

    return transmission(u, sigma)


def render_titan_example_shot(
    m_ap,
    c_sp,
    m_sp,
    c_cams,
    u_all,
    s_all,
    base_w,
    du: float,
    exps_u,
    exps_l,
    fidx_l,
    offset_px,
    dose: float,
    pixel_size_m: float,
    *,
    crop_px: int = 64,
    method: str = "stencil",
    stencil_half: int = 4,
    skip_dark_bundles: bool = False,
    return_lit: bool = False,
    lit_bundle=None,
) -> jnp.ndarray:
    """Example Titan CrossGrating + 5-spot Au {200} composition built on temgym_core.axial_map.

    ``stencil_half`` is the half-width in pixels of the splat window (see :func:`stencil_half_for`).
    ``skip_dark_bundles`` splats each Bragg bundle separately and skips, with a real branch, every
    bundle whose spots all lie so far off the detector that their contribution is exactly ``0.0``.
    The branch only saves work outside ``vmap`` over frames (``lax.map`` or a single frame).
    With ``return_lit`` the result is ``(image, lit)``, ``lit`` flagging the bundles that were not skipped.
    ``lit_bundle`` names the only bundle to splat, for a frame whose ``lit`` flags are already known
    to hold at most that one: no test and no branch, so nothing is read back from the device.
    """
    source_sigma_m = 15e-9 / 2.3548
    inv_mab = safe_inv_2x2(m_ap[:2, 2:])
    s_m = s_all * source_sigma_m
    dt = (inv_mab @ (C2_APERTURE_RADIUS_M * u_all.T - m_ap[:2, :2] @ s_m.T)).T
    dx0 = jnp.hstack([s_m, dt])

    sc_u = dx0 / jnp.array([30e-9, 30e-9, 2e-3, 2e-3])[None, :]
    spec_pts = poly_eval(sc_u, c_sp, exps_u)
    j_u_spec = m_sp @ jnp.vstack([jnp.zeros((2, 2), dtype=jnp.float64), C2_APERTURE_RADIUS_M * inv_mab])

    sc_l = (spec_pts - c_sp[0][None, :]) / jnp.array([25e-6, 25e-6, 3e-3, 3e-3])[None, :]

    b_probs = jnp.array([0.75, 0.0625, 0.0625, 0.0625, 0.0625], dtype=jnp.float64)
    sig_cx = jnp.hypot(j_u_spec[0, 0], j_u_spec[0, 1]) * du / math.sqrt(12.0)
    sig_cy = jnp.hypot(j_u_spec[1, 0], j_u_spec[1, 1]) * du / math.sqrt(12.0)
    g_off = 0.5 * 1.35 * 463e-9
    # Each 1D transmission is a long expression (20 erf per beamlet). Compiled into one GPU kernel
    # together, the two run several times slower than as two kernels, so keep the compiler from merging them.
    trans_x, trans_y = jax.lax.optimization_barrier(
        (
            grating_transmission(spec_pts[:, 0], sig_cx, 463e-9, 0.65, g_off),
            grating_transmission(spec_pts[:, 1], sig_cy, 463e-9, 0.65, g_off),
        )
    )
    trans = base_w * (trans_x * trans_y)
    m_cam0 = c_cams[0, fidx_l, :2].T / jnp.array([25e-6, 25e-6, 3e-3, 3e-3])[None, :]
    spot_var = jnp.maximum(jnp.sum(((m_cam0 @ (j_u_spec * du)) / pixel_size_m) ** 2) / 24.0, 1e-4)

    basis_l = monomial_basis(jax.lax.stop_gradient(sc_l), exps_l)

    def bundle_spots(sc, c_b, prob, trans_b):
        """Detector-plane spot centres (pixels) and weights of the Bragg bundle(s) with camera map ``c_b``.

        ``trans_b=None`` returns the weights without the grating transmission.
        """
        cam_rays = poly_from_basis(sc, c_b, *basis_l)
        at_cam, slopes = cam_rays[..., :2], cam_rays[..., 2:]
        valid = 1.0 / (1.0 + (jnp.sum(slopes**2, axis=-1) / 2.25) ** 4)
        centres_b = jnp.stack((at_cam[..., 0], -at_cam[..., 1]), axis=-1) / pixel_size_m - offset_px
        return centres_b, (valid if trans_b is None else prob * trans_b * valid)

    splat = partial(fast_gaussian_splat, dose=dose, shape_yx=(crop_px, crop_px), stencil_half=stencil_half)
    if lit_bundle is not None:
        centres_b, w_b = bundle_spots(sc_l, c_cams[lit_bundle], b_probs[lit_bundle], trans)
        return splat(centres_b, spot_var, w_b)
    if method == "gemm" or not skip_dark_bundles:
        centres, w_all = bundle_spots(sc_l, c_cams, b_probs[:, None], trans[None, :])
        centres, w_all = centres.reshape(-1, 2), w_all.ravel()
        if method == "gemm":
            return gaussian_intensity_image(centres, spot_var, w_all, dose=dose, shape_yx=(crop_px, crop_px))
        return splat(centres, spot_var, w_all)

    # Beyond 40 sigma a normal tail is exactly 0.0 in float64 (and so is its density, hence every
    # derivative), so a bundle with all spots further than that from the detector adds nothing.
    # NaNs fail the comparison and non-finite weights are excluded, so such bundles are still splatted.
    # The test uses gradient-free copies and the spots of a lit bundle are evaluated again inside the
    # branch, so no tangents are ever formed for the bundles that are skipped.
    limit = 0.5 * crop_px + 40.0 * jnp.sqrt(jnp.maximum(jax.lax.stop_gradient(spot_var), 1e-12))
    centres0, valid0 = bundle_spots(jax.lax.stop_gradient(sc_l), jax.lax.stop_gradient(c_cams), None, None)
    dark_all = jnp.all((jnp.abs(centres0[..., 0]) > limit) | (jnp.abs(centres0[..., 1]) > limit), axis=1)
    # the weight is prob * trans * valid; test the factors separately so the transmission is not recomputed per bundle
    dark_all = dark_all & jnp.all(jnp.isfinite(valid0), axis=1) & jnp.all(jnp.isfinite(jax.lax.stop_gradient(trans)))

    def splat_bundle(bundle):
        c_b, prob, dark = bundle

        def lit():
            centres_b, w_b = bundle_spots(sc_l, c_b, prob, trans)
            return splat(centres_b, spot_var, w_b)

        return jax.lax.cond(dark, lambda: jnp.zeros((crop_px, crop_px), dtype=jnp.float64), lit)

    def several_lit():
        return jnp.sum(jax.lax.map(splat_bundle, (c_cams, b_probs, dark_all)), axis=0)

    def at_most_one_lit():
        # The usual case, without a branch per bundle: every branch stalls the GPU while its condition
        # is read back. With no lit bundle the first one is splatted with zero weight.
        first = jnp.argmin(dark_all)
        centres_b, w_b = bundle_spots(sc_l, c_cams[first], b_probs[first] * ~dark_all[first], trans)
        return splat(centres_b, spot_var, w_b)

    image = jax.lax.cond(jnp.sum(~dark_all) <= 1, at_most_one_lit, several_lit)
    return (image, ~dark_all) if return_lit else image


def spot_sigma_px(m_ap, m_sp, c_cams, du: float, fidx_l, pixel_size_m: float):
    """Detector-plane spot sigma in pixels used by :func:`render_titan_example_shot` for one setting."""
    inv_mab = safe_inv_2x2(m_ap[:2, 2:])
    j_u_spec = m_sp @ jnp.vstack([jnp.zeros((2, 2), dtype=jnp.float64), C2_APERTURE_RADIUS_M * inv_mab])
    m_cam0 = c_cams[0, fidx_l, :2].T / jnp.array([25e-6, 25e-6, 3e-3, 3e-3])[None, :]
    return jnp.sqrt(jnp.maximum(jnp.sum(((m_cam0 @ (j_u_spec * du)) / pixel_size_m) ** 2) / 24.0, 1e-4))


def stencil_half_for(sigma_px_max: float, *, n_sigma: float = 8.5, largest: int = 4) -> int:
    """Smallest splat half-width (pixels) whose window keeps every spot centre ``n_sigma`` from its edge.

    A spot centre is at least ``stencil_half`` pixels from the window edge, so the mass left outside
    is below ``erfc(8.5 / sqrt(2)) ~ 2e-17`` of the spot. Capped at the previous fixed half-width of 4.
    """
    return int(min(largest, max(1, math.ceil(n_sigma * float(sigma_px_max)))))


def make_stage1_functions(u52, *, upper_kw=None, lower_kw=None, upper_active=ALL_PARAMS, lower_active=ALL_PARAMS):
    """Jitted batch functions ``(upper, upper_jac, lower, lower_jac)`` for the two column halves.

    ``upper_kw`` / ``lower_kw`` are forwarded to the ray-map calls (step budgets); ``*_active`` select
    the ``u52`` entries each half is differentiated against, the other Jacobian columns being zero.
    """
    upper_kw, lower_kw = upper_kw or {}, lower_kw or {}
    upper_batch = jax.jit(
        jax.vmap(partial(upper_one, order=3, steps_per_piece=6, **upper_kw), in_axes=(None, 0, 0, 0))
    )
    upper_jac_batch = jax.jit(
        jax.vmap(
            lambda e, d, s: scatter_param_columns(
                jax.jacfwd(
                    lambda ua: upper_one(
                        u52.at[upper_active].set(ua), e, d, s, order=3, steps_per_piece=6, **upper_kw
                    )
                )(u52[upper_active]),
                upper_active,
            ),
            in_axes=(0, 0, 0),
        )
    )
    lower_batch = jax.jit(
        jax.vmap(partial(lower_one, order=3, steps_per_piece=6, **lower_kw), in_axes=(None, 0, 0, 0, 0))
    )
    lower_jac_batch = jax.jit(
        jax.vmap(
            lambda e, d, s, y0, jy0: (
                lambda j_uy: scatter_param_columns(j_uy[0], lower_active)
                + jnp.einsum("bmjy,yk->bmjk", j_uy[1], jy0)
            )(
                jax.jacfwd(
                    lambda ua, y_in: lower_one(
                        u52.at[lower_active].set(ua), e, d, s, y_in, order=3, steps_per_piece=6, **lower_kw
                    ),
                    argnums=(0, 1),
                )(u52[lower_active], y0)
            ),
            in_axes=(0, 0, 0, 0, 0),
        )
    )
    return upper_batch, upper_jac_batch, lower_batch, lower_jac_batch


def with_fallback(tight, roomy, used):
    """``tight(*args)`` if every value it returns is finite, else ``roomy(*args)``; ``used`` counts both.

    A ray-map Jacobian from ``tangent_chunks`` is NaN wherever a chunk has more active tangents than
    were reserved, so the smallest reservation can be tried first and the result is never wrong.
    """
    all_finite = jax.jit(lambda out: jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in jax.tree.leaves(out)])))

    def fn(*args):
        out = tight(*args)
        ok = bool(all_finite(out))
        used["tight" if ok else "roomy"] += 1
        return out if ok else roomy(*args)

    return fn


def _time_fn(fn, *args, repeats: int = 5):
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    t_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(repeats):
        out = jax.block_until_ready(fn(*args))
    t_warm = (time.perf_counter() - t0) / repeats
    return out, t_cold, t_warm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32, help="Number of microscope settings per batch.")
    parser.add_argument("--ap-points", type=int, default=95, help="C2 aperture quadrature grid points per axis.")
    parser.add_argument("--crop-px", type=int, default=64, help="Detector ROI side in pixels.")
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Default integration mesh (no step budget) and all 52 tangents in both column halves.",
    )
    args = parser.parse_args()

    n_batch = args.batch
    print(f"JAX {jax.__version__} | Devices: {jax.devices()} | Batch: {n_batch} settings")

    rng = np.random.default_rng(7)
    u52 = jnp.zeros(52, dtype=jnp.float64)
    # Isolated-projector / condenser excitations representative of full-column tomography
    excs = np.zeros((n_batch, 9), dtype=np.float64)
    excs[:, 0] = rng.uniform(0.6, 1.4, size=n_batch)
    excs[:, 1] = rng.uniform(0.6, 1.4, size=n_batch)
    excs[:, 2] = rng.uniform(0.4, 1.2, size=n_batch)
    excs[:, 8] = rng.uniform(0.5, 1.4, size=n_batch)
    excs_j = jnp.asarray(excs)
    defls_j = jnp.asarray(rng.uniform(-0.2, 0.2, size=(n_batch, 5, 2)))
    signs_j = jnp.ones((n_batch, 9), dtype=jnp.float64)

    if args.legacy:
        upper_kw, lower_kw = {}, {}
        upper_active = lower_active = ALL_PARAMS
    else:
        n_ap, n_sp, n_cam = step_budgets(u52, excs_j, defls_j, signs_j)
        # One bundle over 900 steps: composing per-step maps beats carrying the Taylor terms through
        # them up to a batch of about 130 settings on a GH200. The lower column has five bundles over
        # 200 steps and is faster with the default beyond about 10 settings.
        # Jacobians: steps in chunks side by side, each carrying only the parameters that act on it
        # (tangent_chunks = chunks, active tangents per chunk). The upper column is bound by its chain of
        # steps and wants many chunks; the lower one by the amount of tangent arithmetic and wants few.
        # Too few active tangents give NaN. These reservations have one more than the benchmark settings
        # need; the Jacobians first try the smallest that fits them (below) and fall back to these.
        upper_kw = dict(
            n_steps_aperture=n_ap,
            n_steps_specimen=n_sp,
            drift_unenergised=True,
            compose_steps=True,
            n_dirs_specimen=20,
            tangent_chunks=(16, 14),
        )
        lower_kw = dict(n_steps=n_cam, drift_unenergised=True, n_dirs=20, tangent_chunks=(4, 15))
        upper_active, lower_active = UPPER_ACTIVE_PARAMS, LOWER_ACTIVE_PARAMS
        print(
            f"Step budgets: source->aperture {n_ap}, source->specimen {n_sp}, specimen->camera {n_cam} | "
            f"active tangents: upper {len(upper_active)}/52, lower {len(lower_active)}/52 (+4 y_spec0)"
        )

    upper_batch, upper_jac_batch, lower_batch, lower_jac_batch = make_stage1_functions(
        u52, upper_kw=upper_kw, lower_kw=lower_kw, upper_active=upper_active, lower_active=lower_active
    )
    fallbacks = dict(upper=dict(tight=0, roomy=0), lower=dict(tight=0, roomy=0))
    if not args.legacy:
        # No spare tangent: more chunks for the upper column, and the lower column stays below the
        # array size at which its tangent arithmetic becomes much slower on this GPU.
        _, upper_jac_tight, _, lower_jac_tight = make_stage1_functions(
            u52,
            upper_kw={**upper_kw, "tangent_chunks": (24, 13)},
            lower_kw={**lower_kw, "tangent_chunks": (5, 12)},
            upper_active=upper_active,
            lower_active=lower_active,
        )
        upper_jac_batch = with_fallback(upper_jac_tight, upper_jac_batch, fallbacks["upper"])
        lower_jac_batch = with_fallback(lower_jac_tight, lower_jac_batch, fallbacks["lower"])

    (_, m_ap_b, c_sp_b, m_sp_b), tc_uf, tw_uf = _time_fn(upper_batch, u52, excs_j, defls_j, signs_j)
    print(
        f"[Stage 1A Upper Forward]    compile={tc_uf:6.2f}s | warm={tw_uf*1e3:7.2f} ms "
        f"({tw_uf/n_batch*1e3:6.3f} ms/setting)"
    )

    (_, jm_ap_b, jc_sp_b, jm_sp_b), tc_uj, tw_uj = _time_fn(upper_jac_batch, excs_j, defls_j, signs_j, repeats=3)
    print(
        f"[Stage 1A Upper 52p Jacfwd] compile={tc_uj:6.2f}s | warm={tw_uj*1e3:7.2f} ms "
        f"({tw_uj/n_batch*1e3:6.3f} ms/setting)" + (f" | fallback calls: {fallbacks['upper']['roomy']}" if not args.legacy else "")
    )
    if not all(bool(jnp.all(jnp.isfinite(a))) for a in (jm_ap_b, jc_sp_b, jm_sp_b)):
        raise SystemExit("upper-column Jacobian is not finite: raise n_active in upper_kw['tangent_chunks']")

    y_spec0_b = c_sp_b[:, 0, :]
    c_cams_b, tc_lf, tw_lf = _time_fn(lower_batch, u52, excs_j, defls_j, signs_j, y_spec0_b)
    print(
        f"[Stage 1B Lower 5-Bragg]    compile={tc_lf:6.2f}s | warm={tw_lf*1e3:7.2f} ms "
        f"({tw_lf/n_batch*1e3:6.3f} ms/setting)"
    )

    jc_cams_b, tc_lj, tw_lj = _time_fn(
        lower_jac_batch, excs_j, defls_j, signs_j, y_spec0_b, jc_sp_b[:, 0, :, :], repeats=3
    )
    print(
        f"[Stage 1B Lower 52p Jacfwd] compile={tc_lj:6.2f}s | warm={tw_lj*1e3:7.2f} ms "
        f"({tw_lj/n_batch*1e3:6.3f} ms/setting)" + (f" | fallback calls: {fallbacks['lower']['roomy']}" if not args.legacy else "")
    )
    if not bool(jnp.all(jnp.isfinite(jc_cams_b))):
        raise SystemExit("lower-column Jacobian is not finite: raise n_active in lower_kw['tangent_chunks']")

    # Stage 2: 64x64 CrossGrating + 5-spot Bragg detector rendering (stencil vs gemm)
    u_all, s_all, base_w, du = aperture_source_quadrature(args.ap_points, 2)
    u_all_j, s_all_j, base_w_j = jnp.asarray(u_all), jnp.asarray(s_all), jnp.asarray(base_w)
    _, _, _, exps_np = jet_basis(3)
    exps_j = jnp.asarray(exps_np)
    fidx_j = jnp.asarray(first_degree_indices(3))
    print(f"\nStage 2 Quadrature: {len(u_all)} specimen beamlets -> {5 * len(u_all)} Bragg spots -> {args.crop_px}x{args.crop_px} px")

    if args.legacy:
        render_kw = {}
    else:
        sigma_px = jax.vmap(lambda ma, ms, cc: spot_sigma_px(ma, ms, cc, du, fidx_j, 112e-6))(m_ap_b, m_sp_b, c_cams_b)
        sigma_max = float(jnp.max(sigma_px))
        render_kw = dict(stencil_half=stencil_half_for(sigma_max), skip_dark_bundles=True)
        k = 2 * render_kw["stencil_half"] + 1
        print(f"Largest spot sigma {sigma_max:.3f} px -> {k}x{k} stencil; off-detector Bragg bundles are skipped")

    rendered_imgs = {}
    for method in ("stencil", "gemm"):
        def render_one(ma, cs, ms, cc, _m=method, **kw):
            return render_titan_example_shot(
                ma, cs, ms, cc, u_all_j, s_all_j, base_w_j, du, exps_j, exps_j, fidx_j,
                jnp.zeros(2, dtype=jnp.float64), 1e6, 112e-6,
                crop_px=args.crop_px, method=_m, **render_kw, **kw,
            )

        if args.legacy:
            render_batch_jit = jax.jit(jax.vmap(render_one))
        else:
            # One frame per loop iteration: XLA's code for a single frame is ~2.5x faster per frame
            # than the vmap-batched render (measured on a GH200), and the frames are independent.
            # The stencil render also reports which Bragg bundles it found lit, for the Jacobian stage.
            with_lit = dict(return_lit=True) if method == "stencil" else {}
            render_batch_jit = jax.jit(
                lambda *batch, _kw=with_lit: jax.lax.map(lambda frame: render_one(*frame, **_kw), batch)
            )
        render_jvp18_jit = jax.jit(
            lambda ma, jma, cs, jcs, ms, jms, cc, jcc: jax.vmap(
                lambda k: jax.jvp(
                    render_one,
                    (ma, cs, ms, cc),
                    (jma[..., k], jcs[..., k], jms[..., k], jcc[..., k]),
                )[1]
            )(jnp.arange(18))
        )

        imgs, tc_r, tw_r = _time_fn(render_batch_jit, m_ap_b, c_sp_b, m_sp_b, c_cams_b, repeats=10)
        _, tc_rj, tw_rj = _time_fn(
            render_jvp18_jit,
            m_ap_b[0], jm_ap_b[0], c_sp_b[0], jc_sp_b[0], m_sp_b[0], jm_sp_b[0], c_cams_b[0], jc_cams_b[0],
            repeats=10,
        )
        if method == "stencil" and not args.legacy:
            imgs, lit_b = imgs
        rendered_imgs[method] = np.asarray(imgs)
        print(
            f"[Stage 2 {method:7s}]           compile={tc_r:6.2f}s | warm={tw_r*1e3:7.2f} ms "
            f"({tw_r/n_batch*1e3:6.3f} ms/frame) | 18-tangent JVP={tw_rj*1e3:6.3f} ms/frame"
        )

    rel_diff = np.max(np.abs(rendered_imgs["stencil"] - rendered_imgs["gemm"])) / max(np.max(rendered_imgs["gemm"]), 1.0)
    print(f"Max relative difference |stencil - gemm| / peak: {rel_diff:.3e}")

    # Full 52-parameter image Jacobian with the stencil render, one frame per loop iteration. A parameter
    # whose column is zero in every Stage 1 Jacobian of the batch (the gain and hysteresis of a lens
    # that is switched off, for instance) cannot change any image, so its tangent is not rendered.
    def render_stencil(ma, cs, ms, cc, **kw):
        return render_titan_example_shot(
            ma, cs, ms, cc, u_all_j, s_all_j, base_w_j, du, exps_j, exps_j, fidx_j,
            jnp.zeros(2, dtype=jnp.float64), 1e6, 112e-6,
            crop_px=args.crop_px, method="stencil", **render_kw, **kw,
        )  # fmt: skip

    stage1_jacobians = (jm_ap_b, jc_sp_b, jm_sp_b, jc_cams_b)
    if args.legacy:
        live = np.arange(52)
    else:
        live = np.flatnonzero(np.any([np.asarray(jnp.any(j != 0, axis=tuple(range(j.ndim - 1)))) for j in stage1_jacobians], axis=0))
    live_j = jnp.asarray(live)

    def frame_jacobian(frame, **kw):
        ma, jma, cs, jcs, ms, jms, cc, jcc = frame
        return jax.vmap(
            lambda k: jax.jvp(
                partial(render_stencil, **kw), (ma, cs, ms, cc), (jma[..., k], jcs[..., k], jms[..., k], jcc[..., k])
            )[1]
        )(live_j)

    if args.legacy:
        render_jac_jit = jax.jit(lambda *batch: jax.lax.map(frame_jacobian, batch))
    else:
        # The forward render reported the lit Bragg bundles of every frame. A frame with at most one is
        # rendered for that bundle alone, without the test and its branch, whose condition would be read
        # back from the device once per frame. The split is fixed here, on the host, once per batch.
        n_lit = np.sum(np.asarray(lit_b), axis=1)
        single, several = np.flatnonzero(n_lit <= 1), np.flatnonzero(n_lit > 1)
        first_lit = np.argmax(np.asarray(lit_b), axis=1)[single]
        print(f"Lit Bragg bundles per frame: at most one in {len(single)} frames, several in {len(several)}")

        def render_jac(*batch):
            out = jnp.zeros((n_batch, len(live), args.crop_px, args.crop_px), dtype=jnp.float64)
            if len(single):
                rows = jax.lax.map(
                    lambda item: frame_jacobian(item[1:], lit_bundle=item[0]),
                    (jnp.asarray(first_lit), *(a[single] for a in batch)),
                )
                out = out.at[single].set(rows)
            if len(several):
                out = out.at[several].set(jax.lax.map(frame_jacobian, tuple(a[several] for a in batch)))
            return out

        render_jac_jit = jax.jit(render_jac)
    _, tc_j, tw_j = _time_fn(
        render_jac_jit, m_ap_b, jm_ap_b, c_sp_b, jc_sp_b, m_sp_b, jm_sp_b, c_cams_b, jc_cams_b, repeats=3
    )
    print(
        f"[Stage 2 52p Jacobian]      compile={tc_j:6.2f}s | warm={tw_j*1e3:7.2f} ms "
        f"({tw_j/n_batch*1e3:6.3f} ms/frame) | {len(live)} of 52 tangents rendered"
    )


if __name__ == "__main__":
    main()
