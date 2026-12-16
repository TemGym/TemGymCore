"""Fast multi-bundle Taylor-jet ray maps and local-stencil detector rendering for axial columns.

While :func:`~temgym_core.ray_map.ray_map` traces one :class:`~temgym_core.series.SeriesRay` per
direction through generic :class:`~temgym_core.components.Component` sequences, an electromagnetic
column made of cut-off Glaser bells, flat-top ``tanh`` dipole deflectors, and ``tanh``
electrostatic acceleration steps only needs its axial derivatives evaluated once per Runge-Kutta
stage and shared across every chief-ray bundle and every ``jax.experimental.jet`` Taylor
direction in lockstep.

This module provides general, instrument-agnostic building blocks:

- **Stage 1 (Column Optics):** :func:`em_multi_ray_map`, :func:`section_ray_map`,
  :func:`aperture_pupil_and_specimen_map`, and :func:`tilted_bundle_ray_maps`.
- **Stage 2 (Quadrature, Periodic Transmission & Detector Splatting):**
  :func:`aperture_source_quadrature`, :func:`periodic_grating_transmission_1d`, and
  :func:`fast_gaussian_splat`.
"""

from __future__ import annotations

import contextlib
import math
from functools import lru_cache, partial
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import jet as _jet_module
from jax.experimental import pallas as pl
from jax.experimental.jet import jet

try:
    from jax.experimental.pallas import triton as _plgpu
except ImportError:  # pragma: no cover
    _plgpu = None

from .config import require_x64
from .constants import ELECTRON_MASS, ELEMENTARY_CHARGE, SPEED_OF_LIGHT
from .evaluate import gpu_kernel_available, normal_interval_probability
from .ray_map import RayMap

EPS_REL = ELEMENTARY_CHARGE / (2.0 * ELECTRON_MASS * SPEED_OF_LIGHT**2)
ETA_EM = math.sqrt(ELEMENTARY_CHARGE / (2.0 * ELECTRON_MASS))

# Dormand-Prince 5th-order 6-stage Runge-Kutta tableau.
DP5_C = jnp.array([0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0])
DP5_A = (
    (),
    (1.0 / 5.0,),
    (3.0 / 40.0, 9.0 / 40.0),
    (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
    (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
    (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
)
DP5_B = (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0)


def eta_per_tesla_metre(voltage_V: float) -> float:
    """Relativistic magnetic coupling ``e * c / p`` in ``1 / (T * m)`` at fixed ``voltage_V``."""
    momentum = math.sqrt(
        voltage_V * ELEMENTARY_CHARGE * (voltage_V * ELEMENTARY_CHARGE + 2.0 * ELECTRON_MASS * SPEED_OF_LIGHT**2)
    )
    return ELEMENTARY_CHARGE * SPEED_OF_LIGHT / momentum


@lru_cache(maxsize=16)
def jet_basis(order: int = 5, n_dirs: int | None = None, seed: int = 0):
    """Cached directional Taylor-jet basis and pseudoinverse recovery matrices in 4D phase space.

    Returns ``(directions, pinvs_by_degree, exponents_tuple, exponents_array)``.
    """
    if n_dirs is None:
        top = math.comb(order + 3, 3)
        n_dirs = max(top + 8, int(math.ceil(1.15 * top)))
    dirs = np.random.default_rng(seed).normal(size=(n_dirs, 4))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pinvs, exps = [], [np.zeros((1, 4), dtype=int)]
    for n in range(1, order + 1):
        of_deg = np.array([e for e in product(range(n + 1), repeat=4) if sum(e) == n])
        mon = np.prod(dirs[:, None, :] ** of_deg[None, :, :], axis=2)
        pinvs.append(np.linalg.pinv(mon))
        exps.append(of_deg)
    exps_cat = np.concatenate(exps, axis=0)
    exps_tuple = tuple(map(tuple, exps_cat.tolist()))
    return dirs, tuple(pinvs), exps_tuple, exps_cat


@lru_cache(maxsize=16)
def first_degree_indices(order: int) -> np.ndarray:
    """Indices of the 4 unit first-degree monomials ``(e_0, e_1, e_2, e_3)`` in :func:`jet_basis`."""
    _, _, _, exps_np = jet_basis(order)
    return np.array(
        [int(np.flatnonzero((exps_np == unit).all(axis=1))[0]) for unit in np.eye(4, dtype=int)],
        dtype=np.int32,
    )


def safe_inv_2x2(m22, eps_det: float = 1e-12) -> jnp.ndarray:
    """Smooth damped ``2x2`` adjugate inverse (exact to ``< 1e-20`` away from ``det == 0``)."""
    det = m22[0, 0] * m22[1, 1] - m22[0, 1] * m22[1, 0]
    inv_det = det / (det * det + eps_det * eps_det)
    adj = jnp.array([[m22[1, 1], -m22[0, 1]], [-m22[1, 0], m22[0, 0]]], dtype=m22.dtype)
    return adj * inv_det


def deflector_fields_T(deflector_cmd_xy, defl_gain_T, defl_rot_rad) -> jnp.ndarray:
    """Convert commanded ``(x, y)`` dipole units to laboratory ``(Bx, By)`` peak Teslas."""
    cos_r, sin_r = jnp.cos(defl_rot_rad), jnp.sin(defl_rot_rad)
    x_cmd, y_cmd = deflector_cmd_xy[:, 0], deflector_cmd_xy[:, 1]
    by = defl_gain_T * (x_cmd * cos_r - y_cmd * sin_r)
    bx = -defl_gain_T * (x_cmd * sin_r + y_cmd * cos_r)
    return jnp.stack((bx, by), axis=-1)


def axial_magnetic_coeffs(
    z,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    active_mask,
    defl_z_m,
    defl_bxy_T,
    *,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
) -> jnp.ndarray:
    """Return the 6 axial magnetic coefficients ``(B0, B1, B2, B3, Dx, Dy)`` at slice ``z``."""
    floor = 1.0 / (1.0 + tail_cutoff**2)
    peak = jnp.where(active_mask, lens_peak_T / (1.0 - floor), 0.0)
    s = z - lens_z_m
    a2 = lens_hw_m * lens_hw_m
    inv_d = 1.0 / (a2 + s * s)
    b0 = jnp.sum(peak * (a2 * inv_d - floor))
    b1 = jnp.sum(peak * (a2 * s * inv_d**2))
    b2 = -0.25 * jnp.sum(peak * a2 * (6.0 * s * s - 2.0 * a2) * inv_d**3)
    b3 = 1.5 * jnp.sum(peak * a2 * s * (a2 - s * s) * inv_d**4)

    if defl_z_m.shape[0] > 0:
        start = defl_z_m - deflector_length_m / 2.0
        end = defl_z_m + deflector_length_m / 2.0
        prof = 0.5 * (jnp.tanh((z - start) / deflector_fringe_m) - jnp.tanh((z - end) / deflector_fringe_m))
        dx = jnp.sum(defl_bxy_T[:, 0] * prof)
        dy = jnp.sum(defl_bxy_T[:, 1] * prof)
    else:
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        dx, dy = z0, z0
    return jnp.stack((b0, b1, b2, b3, dx, dy))


def axial_em_coeffs(
    z,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    active_mask,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps: jnp.ndarray | None = None,
    phi0_V: float = 0.0,
    voltage_V: float = 200e3,
    include_electrostatic: bool = True,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
) -> jnp.ndarray:
    """Return 11 axial EM coefficients ``(B0..B3, Dx, Dy, U0..U4)`` at slice ``z``."""
    floor = 1.0 / (1.0 + tail_cutoff**2)
    peak = jnp.where(active_mask, lens_peak_T / (1.0 - floor), 0.0)
    s = z - lens_z_m
    a2 = lens_hw_m * lens_hw_m
    inv_d = 1.0 / (a2 + s * s)
    b0 = jnp.sum(peak * (a2 * inv_d - floor))
    b1 = jnp.sum(peak * (a2 * s * inv_d**2))
    b2 = -0.25 * jnp.sum(peak * a2 * (6.0 * s * s - 2.0 * a2) * inv_d**3)
    b3 = 1.5 * jnp.sum(peak * a2 * s * (a2 - s * s) * inv_d**4)

    if defl_z_m.shape[0] > 0:
        start = defl_z_m - deflector_length_m / 2.0
        end = defl_z_m + deflector_length_m / 2.0
        in_d = (z >= start - 8.0 * deflector_fringe_m) & (z <= end + 8.0 * deflector_fringe_m)
        prof = jnp.where(
            in_d,
            0.5 * (jnp.tanh((z - start) / deflector_fringe_m) - jnp.tanh((z - end) / deflector_fringe_m)),
            0.0,
        )
        dx = jnp.sum(defl_bxy_T[:, 0] * prof)
        dy = jnp.sum(defl_bxy_T[:, 1] * prof)
    else:
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        dx, dy = z0, z0

    if include_electrostatic and e_steps is not None:
        e_arr = jnp.asarray(e_steps, dtype=jnp.float64)
        z_s, d_s, du_s, k_s = e_arr[:, 0], e_arr[:, 1], e_arr[:, 2], e_arr[:, 3]
        u = (z - z_s) / d_s
        in_win = jnp.abs(u) < k_s
        t_val = jnp.tanh(jnp.clip(u, -12.0, 12.0))
        s2 = jnp.where(in_win, 1.0 - t_val * t_val, 0.0)
        u0 = phi0_V + jnp.sum(jnp.where(u >= k_s, du_s, jnp.where(u <= -k_s, 0.0, du_s * 0.5 * (1.0 + t_val))))
        u1 = jnp.sum(du_s * 0.5 * s2 / d_s)
        u2 = jnp.sum(du_s * (-t_val * s2) / (d_s**2))
        u3 = jnp.sum(du_s * s2 * (3.0 * t_val * t_val - 1.0) / (d_s**3))
        u4 = jnp.sum(du_s * 4.0 * t_val * s2 * (2.0 - 3.0 * t_val * t_val) / (d_s**4))
    else:
        u0 = jnp.asarray(voltage_V, dtype=jnp.float64)
        z0 = jnp.asarray(0.0, dtype=jnp.float64)
        u1, u2, u3, u4 = z0, z0, z0, z0
    return jnp.stack((b0, b1, b2, b3, dx, dy, u0, u1, u2, u3, u4))


def _transverse_rate_poly(state4, coeffs, eta_tm: float):
    """Relativistic constant-energy transverse momentum ray ODE RHS."""
    b0, b1, b2, b3, fx, fy = coeffs[0], coeffs[1], coeffs[2], coeffs[3], coeffs[4], coeffs[5]
    x, y, px, py = state4[..., 0], state4[..., 1], state4[..., 2], state4[..., 3]
    r2 = x * x + y * y
    bz = b0 + b2 * r2
    rad = b1 + b3 * r2
    bx, by = fx + x * rad, fy + y * rad
    u = px * px + py * py
    inv_pz = 1.0 + u * (0.5 + u * (0.375 + 0.3125 * u))
    return jnp.stack(
        (
            px * inv_pz,
            py * inv_pz,
            eta_tm * (by - py * bz * inv_pz),
            eta_tm * (px * bz * inv_pz - bx),
        ),
        axis=-1,
    )


def _free_drift_poly(state4, distance):
    x, y, px, py = state4[..., 0], state4[..., 1], state4[..., 2], state4[..., 3]
    u = px * px + py * py
    inv_pz = 1.0 + u * (0.5 + u * (0.375 + 0.3125 * u))
    return jnp.stack((x + distance * px * inv_pz, y + distance * py * inv_pz, px, py), axis=-1)


def _dp5_mag_step(q, h, stage_coeffs, eta_tm: float):
    ks = []
    for s_idx in range(6):
        qs = q
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = qs + (h * a_ij) * ks[j]
        ks.append(_transverse_rate_poly(qs, stage_coeffs[s_idx], eta_tm))
    return q + h * sum(b * k for b, k in zip(DP5_B, ks) if b != 0.0)


def _slope_rate_em_soa(x, y, xp, yp, coeffs):
    """Relativistic electrostatic + magnetic kinetic-slope ray ODE RHS on separate component arrays.

    Taking and returning ``(x, y, x', y')`` as four same-shaped arrays (rather than one array with a
    trailing axis of 4) keeps every operation elementwise, so XLA fuses a Runge-Kutta stage into a
    few multi-output kernels instead of one ``concatenate`` kernel per Taylor term.
    """
    b0, b1, b2, b3, fx, fy, u0, u1, u2, u3, u4 = [coeffs[i] for i in range(11)]
    r2_raw = x * x + y * y
    # Smooth C^inf off-bore saturation: exact to <1e-12 inside r <= 6 mm, prevents overflow on wide Bragg cones.
    r2 = r2_raw / (1.0 + (r2_raw / 1e-3) ** 4)
    s2_raw = xp * xp + yp * yp
    scale_s = 1.0 / jnp.sqrt(1.0 + (s2_raw / 4.0) ** 4)
    xp_s, yp_s = xp * scale_s, yp * scale_s

    bz = b0 + b2 * r2
    rad = b1 + b3 * r2
    bx, by = fx + x * rad, fy + y * rad
    phi = u0 - 0.25 * r2 * u2 + (r2 * r2) * (u4 / 64.0)
    gr = -0.5 * u2 + r2 * (u4 / 16.0)
    px_e, py_e = x * gr, y * gr
    pz_e = u1 - 0.25 * r2 * u3

    ph = phi * (1.0 + EPS_REL * phi)
    gs = 1.0 + 2.0 * EPS_REL * phi
    rho2 = 1.0 + xp_s * xp_s + yp_s * yp_s
    rho = jnp.sqrt(rho2)
    inv_sqrt_ph = 1.0 / jnp.sqrt(ph)
    ce = rho2 * (0.5 * inv_sqrt_ph * inv_sqrt_ph) * gs
    cm = ETA_EM * rho * inv_sqrt_ph
    xpp = ce * (px_e - xp_s * pz_e) + cm * ((1.0 + xp_s * xp_s) * by - yp_s * bz - xp_s * yp_s * bx)
    ypp = ce * (py_e - yp_s * pz_e) + cm * (-(1.0 + yp_s * yp_s) * bx + xp_s * bz + xp_s * yp_s * by)
    return xp_s, yp_s, xpp, ypp


def _slope_rate_mag_soa(x, y, xp, yp, coeffs):
    """:func:`_slope_rate_em_soa` for a uniform potential (``U1..U4 == 0``), magnetic force only.

    With no axial potential gradient every electrostatic term of the full right-hand side is an exact
    zero, so this returns the same numbers from roughly half the operations. Fewer operations per
    Runge-Kutta stage mean fewer GPU kernels per step, which is what the integrator loop is bound by.
    """
    b0, b1, b2, b3, fx, fy, u0 = [coeffs[i] for i in range(7)]
    r2_raw = x * x + y * y
    r2 = r2_raw / (1.0 + (r2_raw / 1e-3) ** 4)
    s2_raw = xp * xp + yp * yp
    scale_s = 1.0 / jnp.sqrt(1.0 + (s2_raw / 4.0) ** 4)
    xp_s, yp_s = xp * scale_s, yp * scale_s

    bz = b0 + b2 * r2
    rad = b1 + b3 * r2
    bx, by = fx + x * rad, fy + y * rad
    ph = u0 * (1.0 + EPS_REL * u0)
    rho = jnp.sqrt(1.0 + xp_s * xp_s + yp_s * yp_s)
    cm = ETA_EM * rho / jnp.sqrt(ph)
    xpp = cm * ((1.0 + xp_s * xp_s) * by - yp_s * bz - xp_s * yp_s * bx)
    ypp = cm * (-(1.0 + yp_s * yp_s) * bx + xp_s * bz + xp_s * yp_s * by)
    return xp_s, yp_s, xpp, ypp


def _slope_rate_em(state4, coeffs):
    """Array-of-structs form of :func:`_slope_rate_em_soa` (``state4[..., 4]`` in, ``[..., 4]`` out)."""
    return jnp.stack(
        _slope_rate_em_soa(state4[..., 0], state4[..., 1], state4[..., 2], state4[..., 3], coeffs), axis=-1
    )


def _dp5_em_step(q, h, stage_coeffs):
    ks = []
    for s_idx in range(6):
        qs = q
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = qs + (h * a_ij) * ks[j]
        ks.append(_slope_rate_em(qs, stage_coeffs[s_idx]))
    return q + h * sum(b * k for b, k in zip(DP5_B, ks) if b != 0.0)


def _sqrt_taylor(primals_in, series_in, **_):
    """Taylor-mode rule for ``sqrt``: ``y_k = (u_k - sum_{0<j<k} y_j y_{k-j}) / (2 y_0)``.

    ``jax.experimental.jet`` derives ``sqrt`` from ``x ** 0.5``, which costs a ``pow`` and a ``log`` per
    call. The right-hand side takes several square roots per Runge-Kutta stage, and on a GPU those two
    calls outweigh the rest of the stage. This recurrence gives the same coefficients from one ``sqrt``,
    one division and a few products.
    """
    (x,), (series,) = primals_in, series_in
    u = [x, *series]
    y0 = jax.lax.sqrt(x)
    half_inv = 0.5 / y0
    v = [y0]
    for k in range(1, len(u)):
        conv = sum(v[j] * v[k - j] for j in range(1, k))
        v.append((u[k] - conv) * half_inv)
    return v[0], v[1:]


def _div_taylor(primals_in, series_in, **_):
    """Taylor-mode rule for ``x / y`` with one division: ``v_k = (u_k - sum_{j<k} v_j w_{k-j}) * (1 / w_0)``.

    JAX's rule divides by ``w_0`` once per Taylor order; a double-precision division costs many
    multiplications on a GPU and the right-hand side divides several times per Runge-Kutta stage.
    """
    (x, y), (x_terms, y_terms) = primals_in, series_in
    u, w = [x, *x_terms], [y, *y_terms]
    inv_w0 = 1.0 / y
    v = []
    for k in range(len(u)):
        conv = sum(v[j] * w[k - j] for j in range(k))
        v.append((u[k] - conv) * inv_w0)
    return v[0], v[1:]


_CHEAP_JET_RULES = {jax.lax.sqrt_p: _sqrt_taylor, jax.lax.div_p: _div_taylor}


@contextlib.contextmanager
def _cheap_jet_rules():
    """Use the cheaper ``sqrt`` and division rules while tracing inside the block, then restore JAX's own."""
    previous = {prim: _jet_module.jet_rules[prim] for prim in _CHEAP_JET_RULES}
    _jet_module.jet_rules.update(_CHEAP_JET_RULES)
    try:
        yield
    finally:
        _jet_module.jet_rules.update(previous)


def _dp5_em_step_soa(q, h, stage_coeffs, rate=_slope_rate_em_soa):
    """One Dormand-Prince step on a 4-tuple of component arrays; same arithmetic as :func:`_dp5_em_step`."""
    ks = []
    for s_idx in range(6):
        qs = list(q)
        for j, a_ij in enumerate(DP5_A[s_idx]):
            qs = [qc + (h * a_ij) * kc for qc, kc in zip(qs, ks[j])]
        ks.append(rate(*qs, stage_coeffs[s_idx]))
    return tuple(q[c] + h * sum(b * k[c] for b, k in zip(DP5_B, ks) if b != 0.0) for c in range(4))


def _integrate_in_one_kernel(integrate_scan, y0, h_flat, sc_flat, rate, order, tile: int = 32):
    """Run every integrator step inside one Pallas (Triton) kernel; derivatives use ``integrate_scan``.

    As an XLA loop the integration launches about fifteen kernels per step and stores the ray state
    between them. Here each GPU thread carries one (bundle, jet direction) pair through all steps in
    registers and only reads the per-step field coefficients. Differentiating goes through
    ``integrate_scan`` instead: a tangent kernel has to repeat the reference computation for every
    tangent, which measured slower than the loop.
    """
    p_init, d_init = y0
    shape = p_init[0].shape
    n_comp = 4 * (order + 1)
    n_el = p_init[0].size
    n_pad = -(-n_el // tile) * tile
    n_steps = h_flat.shape[0]
    n_coef = sc_flat.shape[-1]

    def pack(y):
        prim, ders = y
        return jnp.stack([pc.reshape(-1) for pc in prim] + [dk.reshape(-1) for dc in ders for dk in dc], axis=1)

    def unpack(flat):
        prim = tuple(flat[:, c].reshape(shape) for c in range(4))
        ders = tuple(tuple(flat[:, 4 + c * order + k].reshape(shape) for k in range(order)) for c in range(4))
        return prim, ders

    def kernel(s_ref, h_ref, sc_ref, out_ref):
        e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)
        st0 = tuple(s_ref[e, c] for c in range(n_comp))

        def body(i, st):
            h = h_ref[i]
            sc = [[sc_ref[(i * 6 + s_idx) * n_coef + c] for c in range(n_coef)] for s_idx in range(6)]
            ders = tuple(tuple(st[4 + c * order + k] for k in range(order)) for c in range(4))
            vals, d_outs = jet(
                lambda x, y, xp, yp: _dp5_em_step_soa((x, y, xp, yp), h, sc, rate), st[:4], ders, factorial_scaled=False
            )
            return tuple(vals) + tuple(dk for dc in d_outs for dk in dc)

        with _cheap_jet_rules():
            st = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_steps), body, st0)
        for c in range(n_comp):
            out_ref[e, c] = st[c]

    @jax.custom_jvp
    def integrate(state, h_all, sc_all):
        padded = jnp.pad(state, ((0, n_pad - n_el), (0, 0)))
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((n_pad, n_comp), jnp.float64),
            grid=(n_pad // tile,),
            compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
            name="em_dp5_scan",
        )(padded, h_all, sc_all.reshape(-1))[:n_el]

    @integrate.defjvp
    def integrate_jvp(primals, tangents):
        def via_scan(state, h_all, sc_all):
            return pack(integrate_scan(unpack(state), h_all, sc_all))

        return jax.jvp(via_scan, primals, tangents)

    return unpack(integrate(pack(y0), h_flat, sc_flat))


def _chief_trajectory(y0_arr, h_flat, sc_flat, rate, tile=32):
    """Chief-ray states before every step and after the last, ``(n_steps + 1, n_bundles, 4)``. Values only.

    Where the Pallas GPU backend works this is one kernel whose threads each carry a single ray through
    all steps; elsewhere a scan.
    """
    n_bundles = y0_arr.shape[0]
    n_steps, n_coef = h_flat.shape[0], sc_flat.shape[-1]
    if not (jax.default_backend() != "cpu" and _plgpu is not None and gpu_kernel_available()):

        def step(state, xs):
            new = _dp5_em_step_soa(tuple(state[:, c] for c in range(4)), xs[0], xs[1], rate)
            return jnp.stack(new, axis=-1), state

        end, before = jax.lax.scan(step, y0_arr, (h_flat, sc_flat))
        return jnp.concatenate([before, end[None]], axis=0)

    n_pad = -(-n_bundles // tile) * tile

    def kernel(s_ref, h_ref, sc_ref, out_ref):
        e = pl.program_id(0) * tile + jnp.arange(tile, dtype=jnp.int32)

        def body(i, st):
            for c in range(4):
                out_ref[i * n_pad + e, c] = st[c]
            sc = [[sc_ref[(i * 6 + s_idx) * n_coef + c] for c in range(n_coef)] for s_idx in range(6)]
            return _dp5_em_step_soa(st, h_ref[i], sc, rate)

        st = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_steps), body, tuple(s_ref[e, c] for c in range(4)))
        for c in range(4):
            out_ref[n_steps * n_pad + e, c] = st[c]

    flat = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(((n_steps + 1) * n_pad, 4), jnp.float64),
        grid=(n_pad // tile,),
        compiler_params=_plgpu.CompilerParams(num_warps=1, num_stages=1),
        name="em_dp5_chief",
    )(jnp.pad(y0_arr, ((0, n_pad - n_bundles), (0, 0))), h_flat, sc_flat.reshape(-1))
    return flat.reshape(n_steps + 1, n_pad, 4)[:, :n_bundles]


# Length unit of the variables in which per-step maps are composed (slopes stay as they are). With the
# caller's scales (a source half-width against a half-angle) a drift step has entries far above one,
# and recovering the step map from its directional derivatives then loses digits to cancellation.
_COMPOSITION_LENGTH_M = 0.1


@lru_cache(maxsize=16)
def _carleman_tables(exps_tuple):
    """Static index tables for truncated products of 4-variable polynomials without constant term.

    ``exps_tuple`` is the exponent list of :func:`jet_basis` (constant term first, which is dropped).
    """
    mono = np.asarray(exps_tuple)[1:]
    index = {tuple(e): m for m, e in enumerate(mono.tolist())}
    top = int(mono.sum(axis=1).max())
    pairs = [
        (a, b, index[tuple((ea + eb).tolist())])
        for a, ea in enumerate(mono)
        for b, eb in enumerate(mono)
        if ea.sum() + eb.sum() <= top
    ]
    left = np.array([pr[0] for pr in pairs], dtype=int)
    right = np.array([pr[1] for pr in pairs], dtype=int)
    collect = np.zeros((len(pairs), mono.shape[0]))
    collect[np.arange(len(pairs)), [pr[2] for pr in pairs]] = 1.0
    variables = tuple(tuple(i for i in range(4) for _ in range(int(e[i]))) for e in mono)
    unit = tuple(index[tuple(np.eye(4, dtype=int)[c].tolist())] for c in range(4))
    return mono, left, right, collect, variables, unit


def _carleman_matrix(coeffs, exps_tuple):
    """Truncated Carleman matrix of a polynomial map ``A`` without constant term.

    ``coeffs[..., m, i]`` is the coefficient of monomial ``m`` in component ``A_i``. Entry ``[..., e, m]``
    of the result is the coefficient of monomial ``m`` in ``prod_i A_i ** e_i``, up to the top degree of
    the basis. The matrix of a composition ``G(F(u))`` is the product ``carleman(G) @ carleman(F)``,
    exactly, because terms above the top degree never feed back into lower ones.
    """
    _, left, right, collect, variables, _ = _carleman_tables(exps_tuple)
    collect = jnp.asarray(collect)
    cache = {(i,): coeffs[..., i] for i in range(4)}

    def power(vs):
        if vs not in cache:
            head, last = power(vs[:-1]), cache[(vs[-1],)]
            cache[vs] = (head[..., left] * last[..., right]) @ collect
        return cache[vs]

    return jnp.stack([power(vs) for vs in variables], axis=-2)


def _jvp_flat(fn, *args):
    """``jax.jvp`` of a four-argument function with primals and tangents passed as eight arguments."""
    return jax.jvp(fn, args[:4], args[4:])


def _compose_maps(maps, scales, exps_tuple):
    """Compose consecutive maps ``(n, B, terms, 4)`` (term 0: chief ray) into one, ``(B, terms, 4)``.

    The maps take and return the composition variables (positions over ``_COMPOSITION_LENGTH_M``,
    slopes); the result gives positions and slopes as functions of inputs scaled by ``scales``.
    """
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)
    phi = _carleman_matrix(maps[:, :, 1:, :] / cs, exps_tuple)  # (n, B, monomials, monomials)
    while phi.shape[0] > 1:
        n_even = phi.shape[0] // 2 * 2
        paired = phi[1:n_even:2] @ phi[0:n_even:2]  # the later map acts on the result of the earlier one
        phi = paired if n_even == phi.shape[0] else jnp.concatenate([paired, phi[n_even:]], axis=0)
    to_scaled = jnp.prod((scales / cs)[None, :] ** jnp.asarray(mono, dtype=jnp.float64), axis=1)
    poly = jnp.stack([phi[0][:, unit[c], :] * to_scaled[None, :] * cs[c] for c in range(4)], axis=-1)
    return jnp.concatenate([maps[-1][:, :1, :], poly], axis=1)


def _map_by_composition(rate, order, dirs, pinvs, exps_tuple, y0_arr, h_flat, sc_flat, scales):
    """Taylor map of the whole integration as the composition of the Taylor maps of its steps. Values only.

    Carrying the Taylor terms through the steps one after the other is bound by the length of that
    chain. Here only the chief rays go through it (:func:`_chief_trajectory`). The map of every step
    around its chief-ray state is then expanded for all steps at once, and the maps are composed by a
    tree of batched products of their Carleman matrices. The work after the chief rays grows with
    bundles times steps, so this suits long integrations of few bundles.
    """
    n_bundles, n_dirs = y0_arr.shape[0], dirs.shape[0]
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    identity = np.zeros((mono.shape[0], 4))
    identity[list(unit), np.arange(4)] = 1.0
    recover = [jnp.asarray(pinvs[n - 1]).T for n in range(1, order + 1)]
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)
    chief = _chief_trajectory(y0_arr, h_flat, sc_flat, rate)

    zeros = jnp.zeros((n_bundles, n_dirs), dtype=jnp.float64)
    seed = tuple(tuple(zeros + dirs[None, :, c] * cs[c] if k == 0 else zeros for k in range(order)) for c in range(4))

    def step_map(state, end, h, sc):
        def increment(x, y, xp, yp):
            # The step without its identity part, which is added exactly below: recovering the
            # full, near-identity map would round the small terms against the ones.
            ks = []
            for s_idx in range(6):
                qs = [x, y, xp, yp]
                for j, a_ij in enumerate(DP5_A[s_idx]):
                    qs = [qc + (h * a_ij) * kc for qc, kc in zip(qs, ks[j])]
                ks.append(rate(*qs, sc[s_idx]))
            return tuple(h * sum(b * k[c] for b, k in zip(DP5_B, ks) if b != 0.0) for c in range(4))

        start = tuple(jnp.broadcast_to(state[:, c, None], (n_bundles, n_dirs)) for c in range(4))
        _, ders = jet(increment, start, seed, factorial_scaled=False)
        delta = [jnp.concatenate([ders[c][n] @ recover[n] for n in range(order)], axis=-1) for c in range(4)]
        return jnp.concatenate([end[:, None, :], jnp.stack(delta, axis=-1) + identity * cs], axis=1)

    with _cheap_jet_rules():
        step_maps = jax.vmap(step_map)(chief[:-1], chief[1:], h_flat, sc_flat)  # (steps, B, terms, 4)
    return _compose_maps(step_maps, scales, exps_tuple)


def _chunked_tangent_rule(chunk_map, rate, exps_tuple, n_chunks, n_active):
    """Tangent rule ``(*primals, *tangents) -> (map, tangent of the map)`` over chunks of steps side by side.

    A parameter reaches a chunk of steps in two ways: directly, through the step sizes and field
    coefficients of that chunk, and through the chief ray the chunk starts from. Few parameters act
    directly on any one chunk. Under ``vmap`` over tangents (``jacfwd``) each chunk therefore carries
    only the ``n_active`` tangents that are non-zero there, chosen at run time, plus four directions
    for its starting chief ray, which all parameters share; the chunk maps and their tangents are then
    composed. If more than ``n_active`` parameters act on a chunk, the tangents are NaN.

    ``chunk_map(chiefs, h, sc, seed_scales)`` integrates a run of steps and returns ``(B, terms, 4)``.
    """
    cs = jnp.asarray([_COMPOSITION_LENGTH_M, _COMPOSITION_LENGTH_M, 1.0, 1.0], dtype=jnp.float64)

    def all_tangents(chiefs, h_all, sc_all, scales, d_chiefs, dh_all, dsc_all, d_scales):
        n_tan, n_st, n_cf = dh_all.shape[0], h_all.shape[0], sc_all.shape[-1]
        n_ch = min(n_chunks, n_st)
        chunk_len = -(-n_st // n_ch)
        extra = n_ch * chunk_len - n_st  # padded with zero-length steps, which leave the rays alone
        m = min(n_active, n_tan)
        k_idx = np.arange(n_ch)

        def split_h(a):
            return jnp.pad(a, (0, extra)).reshape(n_ch, chunk_len)

        def split_sc(a, mode):
            return jnp.pad(a, ((0, extra), (0, 0), (0, 0)), mode=mode).reshape(n_ch, chunk_len, 6, n_cf)

        h_c, sc_c = split_h(h_all), split_sc(sc_all, "edge")
        dh_c = jax.vmap(split_h)(dh_all)  # (tangents, chunks, steps)
        dsc_c = jax.vmap(lambda a: split_sc(a, "constant"))(dsc_all)
        starts = _chief_trajectory(chiefs, h_all, sc_all, rate)[k_idx * chunk_len]

        active = ((jnp.abs(dh_c).max(axis=2) > 0) | (jnp.abs(dsc_c).max(axis=(2, 3, 4)) > 0)).T  # (chunks, tangents)
        chosen = jnp.argsort(~active, axis=1, stable=True)[:, :m]  # active ones first
        chosen_active = jnp.take_along_axis(active, chosen, axis=1)
        overflow = jnp.max(jnp.sum(active, axis=1)) > m
        dh_sel = dh_c[chosen, k_idx[:, None]]  # (chunks, m, steps)
        dsc_sel = dsc_c[chosen, k_idx[:, None]]

        def per_chunk(c0, hh, ss, dhs, dscs):
            t_c = jnp.concatenate(
                [jnp.broadcast_to(jnp.eye(4, dtype=c0.dtype)[:, None, :], (4, *c0.shape)), jnp.zeros((m, *c0.shape), c0.dtype)]
            )
            t_h = jnp.concatenate([jnp.zeros((4, *hh.shape), hh.dtype), dhs])
            t_s = jnp.concatenate([jnp.zeros((4, *ss.shape), ss.dtype), dscs])
            prim, tan = jax.vmap(
                lambda a, b, c: jax.jvp(lambda x, y, z: chunk_map(x, y, z, cs), (c0, hh, ss), (a, b, c))
            )(t_c, t_h, t_s)
            return prim[0], tan[:4], tan[4:]

        # base (chunks, B, terms, 4); its sensitivity to the starting chief ray (chunks, 4, B, terms, 4)
        # and to the chosen parameters (chunks, m, B, terms, 4).
        base, sens, d_sel = jax.vmap(per_chunk)(starts, h_c, sc_c, dh_sel, dsc_sel)
        d_sel = d_sel * chosen_active[:, :, None, None, None]
        d_base = jnp.zeros((n_ch, n_tan, *base.shape[1:]), base.dtype).at[k_idx[:, None], chosen].add(d_sel)

        # The chief ray a chunk starts from is the end of the previous chunk (term 0 of its map).
        delta, d_maps = d_chiefs, []
        for k in range(n_ch):
            d_k = d_base[k] + jnp.einsum("jbtc,nbj->nbtc", sens[k], delta)
            d_maps.append(d_k)
            delta = d_k[:, :, 0, :]
        d_maps = jnp.stack(d_maps, axis=1)  # (tangents, chunks, B, terms, 4)

        prim, tan = jax.vmap(
            lambda dm, dsca: jax.jvp(lambda mp, sca: _compose_maps(mp, sca, exps_tuple), (base, scales), (dm, dsca))
        )(d_maps, d_scales)
        return prim[0], jnp.where(overflow, jnp.nan, tan)

    @jax.custom_batching.custom_vmap
    def rule(chiefs, h_all, sc_all, scales, d_chiefs, dh_all, dsc_all, d_scales):
        prim, tan = all_tangents(chiefs, h_all, sc_all, scales, d_chiefs[None], dh_all[None], dsc_all[None], d_scales[None])
        return prim, tan[0]

    @rule.def_vmap
    def rule_vmap(axis_size, in_batched, *args):
        if any(in_batched[:4]):
            # The primals are batched as well (not the jacfwd pattern): one tangent per element.
            out = jax.vmap(
                lambda *a: all_tangents(*a[:4], *(t[None] for t in a[4:])), in_axes=[0 if b else None for b in in_batched]
            )(*args)
            return (out[0], out[1][:, 0]), (True, True)
        tangents = [t if b else jnp.broadcast_to(t, (axis_size, *t.shape)) for t, b in zip(args[4:], in_batched[4:])]
        return all_tangents(*args[:4], *tangents), (False, True)

    return rule


def section_ray_map(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    object_half_width: float = 1.2e-6,
    half_angle: float = 12e-3,
    order: int = 5,
    steps_per_piece: int = 6,
    voltage: float = 200e3,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
) -> RayMap:
    """Build a :class:`~temgym_core.ray_map.RayMap` across ``[z_start, z_end]`` via single-ray ``jax.jet``."""
    require_x64("section_ray_map")
    dirs, pinvs, exps_tuple, _ = jet_basis(order=order)
    n_dirs = dirs.shape[0]
    eta_tm = eta_per_tesla_metre(voltage)
    scales = jnp.array([object_half_width, object_half_width, half_angle, half_angle], dtype=jnp.float64)

    lens_z_m = jnp.asarray(lens_z_m, dtype=jnp.float64)
    lens_hw_m = jnp.asarray(lens_hw_m, dtype=jnp.float64)
    lens_peak_T = jnp.asarray(lens_peak_T, dtype=jnp.float64)
    defl_z_m = jnp.asarray(defl_z_m, dtype=jnp.float64)
    defl_bxy_T = jnp.asarray(defl_bxy_T, dtype=jnp.float64)

    cutoffs = jnp.concatenate((lens_z_m - tail_cutoff * lens_hw_m, lens_z_m + tail_cutoff * lens_hw_m))
    offsets = jnp.array([-5.0, -2.0, -0.8, 0.0, 0.8, 2.0, 5.0])
    lens_knots = (lens_z_m[:, None] + offsets[None, :] * lens_hw_m[:, None]).ravel()

    if defl_z_m.shape[0] > 0:
        defl_offsets = jnp.array([-0.009, -0.004, 0.0, 0.004, 0.009])
        defl_knots = (defl_z_m[:, None] + defl_offsets[None, :]).ravel()
        last_defl_z = jnp.max(defl_z_m + deflector_length_m / 2.0 + 8.0 * deflector_fringe_m)
        raw_knots = jnp.concatenate((cutoffs, lens_knots, defl_knots))
    else:
        last_defl_z = jnp.asarray(z_start, dtype=jnp.float64)
        raw_knots = jnp.concatenate((cutoffs, lens_knots))

    last_field_z = jnp.maximum(jnp.max(lens_z_m + tail_cutoff * lens_hw_m), last_defl_z)
    z_active_end = jnp.clip(last_field_z, z_start, z_end)
    knots = jnp.sort(jnp.clip(raw_knots, z_start, z_active_end))
    ends = jnp.concatenate((jnp.asarray(z_start, dtype=jnp.float64)[None], knots))
    mid = 0.5 * (ends[:-1] + ends[1:])
    active = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]

    p_h = (ends[1:] - ends[:-1]) / steps_per_piece
    z0_flat = (ends[:-1, None] + jnp.arange(steps_per_piece)[None, :] * p_h[:, None]).ravel()
    h_flat = jnp.repeat(p_h, steps_per_piece)
    act_flat = jnp.repeat(active, steps_per_piece, axis=0)

    z_stages = z0_flat[:, None] + h_flat[:, None] * DP5_C[None, :]
    all_coeffs = jax.vmap(
        lambda zs, act: jax.vmap(
            lambda z: axial_magnetic_coeffs(
                z,
                lens_z_m,
                lens_hw_m,
                lens_peak_T,
                act,
                defl_z_m,
                defl_bxy_T,
                tail_cutoff=tail_cutoff,
                deflector_length_m=deflector_length_m,
                deflector_fringe_m=deflector_fringe_m,
            )
        )(zs)
    )(z_stages, act_flat)

    y0 = (
        jnp.zeros(4, dtype=jnp.float64),
        jnp.zeros((n_dirs, order, 4), dtype=jnp.float64).at[:, 0, :].set(jnp.asarray(dirs) * scales),
    )

    def step_fn(carry, xs):
        p0, d0 = carry
        h, sc = xs
        p_b = jnp.broadcast_to(p0, (n_dirs, 4))
        vals, d_outs = jet(
            lambda qb: _dp5_mag_step(qb, h, sc, eta_tm),
            (p_b,),
            (tuple(d0[:, k, :] for k in range(order)),),
            factorial_scaled=False,
        )
        return (vals[0], jnp.stack(d_outs, axis=1)), None

    (prim_mid, ders_mid), _ = jax.lax.scan(step_fn, y0, (h_flat, all_coeffs))
    drift_dist = z_end - z_active_end
    p_b = jnp.broadcast_to(prim_mid, (n_dirs, 4))
    v_end, d_end = jet(
        lambda qb: _free_drift_poly(qb, drift_dist),
        (p_b,),
        (tuple(ders_mid[:, k, :] for k in range(order)),),
        factorial_scaled=False,
    )
    prim_end, ders_end = v_end[0], jnp.stack(d_end, axis=1)
    coeffs4 = jnp.concatenate(
        [prim_end[None, :]] + [jnp.asarray(pinvs[n - 1]) @ ders_end[:, n - 1, :] for n in range(1, order + 1)],
        axis=0,
    )
    return RayMap(
        coefficients=jnp.pad(coeffs4, ((0, 0), (0, 1))),
        exponents=exps_tuple,
        object_half_width=object_half_width,
        half_angle=half_angle,
        voltage=voltage,
        frame_angle=0.0,
    )


def _em_knot_ends(
    z_start, z_end, lens_z_m, lens_hw_m, defl_z_m, e_steps, include_electrostatic: bool, tail_cutoff: float
):
    """Sorted piece boundaries ``ends`` (``n_pieces + 1``) of the graded integration mesh on ``[z_start, z_end]``."""
    cutoffs = jnp.concatenate((lens_z_m - tail_cutoff * lens_hw_m, lens_z_m + tail_cutoff * lens_hw_m))
    lens_offsets = jnp.array([-5.0, -2.0, -0.7, 0.0, 0.7, 2.0, 5.0])
    lens_knots = (lens_z_m[:, None] + lens_offsets[None, :] * lens_hw_m[:, None]).ravel()
    knot_parts = [cutoffs, lens_knots]

    if defl_z_m.shape[0] > 0:
        defl_offsets = jnp.array([-0.011, -0.004, 0.0, 0.004, 0.011])
        knot_parts.append((defl_z_m[:, None] + defl_offsets[None, :]).ravel())

    if include_electrostatic and e_steps is not None:
        e_arr = jnp.asarray(e_steps, dtype=jnp.float64)
        e_offsets = jnp.array([-6.0, -1.8, 0.0, 1.8, 6.0])
        knot_parts.append((e_arr[:, 0:1] + e_offsets[None, :] * e_arr[:, 1:2]).ravel())

    knots = jnp.sort(jnp.clip(jnp.concatenate(knot_parts), z_start, z_end))
    return jnp.concatenate(
        (jnp.asarray(z_start, dtype=jnp.float64)[None], knots, jnp.asarray(z_end, dtype=jnp.float64)[None])
    )


def _em_piece_steps(
    ends,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    e_steps,
    include_electrostatic: bool,
    steps_per_piece: int,
    tail_cutoff: float,
    deflector_length_m: float,
    deflector_fringe_m: float,
    drift_unenergised: bool,
):
    """Integer steps each mesh piece needs: 0 if zero-length, 1 if exactly field-free, else ``steps_per_piece``.

    A field-free piece is a straight line in kinetic-slope coordinates, which one Runge-Kutta step
    integrates exactly. "Field-free" uses the same hard windows as :func:`axial_em_coeffs` (lens
    ``tail_cutoff``, deflector ``+- 8`` fringes, electrostatic ``+- k`` widths), tested on the whole piece.
    """
    lo, hi = ends[:-1, None], ends[1:, None]

    def overlaps(win_lo, win_hi):
        return (lo < win_hi[None, :]) & (hi > win_lo[None, :])

    lens_on = overlaps(lens_z_m - tail_cutoff * lens_hw_m, lens_z_m + tail_cutoff * lens_hw_m)
    if drift_unenergised:
        lens_on = lens_on & (lens_peak_T != 0.0)[None, :]
    has_field = jnp.any(lens_on, axis=1)
    if defl_z_m.shape[0] > 0:
        reach = deflector_length_m / 2.0 + 8.0 * deflector_fringe_m
        defl_on = overlaps(defl_z_m - reach, defl_z_m + reach)
        if drift_unenergised:
            defl_on = defl_on & jnp.any(defl_bxy_T != 0.0, axis=1)[None, :]
        has_field = has_field | jnp.any(defl_on, axis=1)
    if include_electrostatic and e_steps is not None:
        e_arr = jnp.asarray(e_steps, dtype=jnp.float64)
        reach = e_arr[:, 3] * e_arr[:, 1]
        has_field = has_field | jnp.any(overlaps(e_arr[:, 0] - reach, e_arr[:, 0] + reach), axis=1)
    return jnp.where(ends[1:] > ends[:-1], jnp.where(has_field, steps_per_piece, 1), 0).astype(jnp.int32)


def em_step_budget(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps: jnp.ndarray | None = None,
    steps_per_piece: int = 8,
    include_electrostatic: bool = True,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
    drift_unenergised: bool = False,
):
    """Number of integrator steps :func:`em_multi_ray_map` needs on ``[z_start, z_end]`` with no wasted steps.

    Passing this value (or the maximum over a batch of settings) as ``n_steps`` reproduces the default
    mesh exactly, minus its zero-length pieces and with field-free pieces taken in a single step.
    Returns a scalar integer array, so it can be ``vmap``-ed over settings; convert with ``int(...)``
    outside ``jit`` because ``n_steps`` sets a static loop length.
    """
    lens_z_m = jnp.asarray(lens_z_m, dtype=jnp.float64)
    lens_hw_m = jnp.asarray(lens_hw_m, dtype=jnp.float64)
    lens_peak_T = jnp.asarray(lens_peak_T, dtype=jnp.float64)
    defl_z_m = jnp.asarray(defl_z_m, dtype=jnp.float64)
    defl_bxy_T = jnp.asarray(defl_bxy_T, dtype=jnp.float64)
    ends = _em_knot_ends(z_start, z_end, lens_z_m, lens_hw_m, defl_z_m, e_steps, include_electrostatic, tail_cutoff)
    return jnp.sum(
        _em_piece_steps(
            ends, lens_z_m, lens_hw_m, lens_peak_T, defl_z_m, defl_bxy_T, e_steps, include_electrostatic,
            steps_per_piece, tail_cutoff, deflector_length_m, deflector_fringe_m, drift_unenergised,
        )
    )


def em_multi_ray_map(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    y0_chiefs,
    *,
    e_steps: jnp.ndarray | None = None,
    phi0_V: float = 0.0,
    voltage_V: float = 200e3,
    object_half_width: float = 1.2e-6,
    half_angle: float = 3e-3,
    order: int = 3,
    steps_per_piece: int = 8,
    include_electrostatic: bool = True,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
    n_steps: int | None = None,
    drift_unenergised: bool = False,
    n_dirs: int | None = None,
    compose_steps: bool = False,
    tangent_chunks: tuple[int, int] | None = None,
) -> jnp.ndarray:
    """Expand ``B`` chief rays ``y0_chiefs`` (shape ``(B, 4)``) across ``[z_start, z_end]`` simultaneously.

    All ``B`` bundles and ``n_dirs`` Taylor-jet directions share one axial field evaluation per
    Dormand-Prince RK5 stage. Returns polynomial coefficient tensor of shape ``(B, N_terms, 4)`` in
    kinetic-slope coordinates ``(x, y, dx/dz, dy/dz)``.

    Parameters
    ----------
    n_steps : int, optional
        Static total number of integrator steps. ``None`` (default) takes ``steps_per_piece`` steps on
        every mesh piece, including the zero-length pieces left by knots clipped to the interval. With
        a value, steps go only where they are needed: none on zero-length pieces, one on field-free
        pieces, ``steps_per_piece`` elsewhere. If ``n_steps`` equals :func:`em_step_budget` the default
        mesh is reproduced without the wasted steps. Other values scale the number of steps per piece
        proportionally (rounded to whole steps, so steps still end on the mesh knots): more steps
        than the budget refine the mesh, fewer coarsen it. The interval is always covered in full.
    drift_unenergised : bool
        Only with ``n_steps``. Also treat lenses with ``lens_peak_T == 0`` and deflectors with zero
        field as absent when deciding which pieces are field-free. Their fields are exactly zero, but
        a derivative with respect to the peak field of such an element is then integrated on the
        single-step drift mesh and can be wrong at the percent level, so leave this off when
        differentiating through an excitation at zero.
    n_dirs : int, optional
        Number of Taylor-jet directions the map is recovered from. By default :func:`jet_basis`
        oversamples (28 directions for the 20 third-degree monomials) and fits by least squares.
        Any value down to ``comb(order + 3, 3)``, where the fit is exactly determined, gives the same
        map up to rounding at proportionally lower cost; the recovery matrices are then somewhat worse
        conditioned (about 4e2 instead of 4e1 at order 3 with the minimum of 20).
    compose_steps : bool
        Build the map as the composition of the Taylor maps of the individual steps instead of carrying
        the Taylor terms through the steps one after the other. Only the chief rays are then integrated
        step by step; the step maps are expanded for all steps at once and composed by a tree of matrix
        products. Same map up to rounding (agreement to about 1e-12 of the largest coefficient
        measured). Applies to values where the Pallas GPU backend is available and is ignored
        elsewhere; derivatives always use the step loop. The default takes a time that hardly depends
        on the number of bundles, whereas the work here grows with bundles times steps, including any
        batch added by an outer ``vmap``, which this function cannot see. So it is for long
        integrations of few bundles; measure before using it on many.
    tangent_chunks : (int, int), optional
        ``(n_chunks, n_active)``: how first derivatives are taken. By default every tangent is carried
        through all steps one after the other. With this the steps are split into ``n_chunks`` chunks
        that are integrated side by side and whose maps are then composed. A parameter acts on a chunk
        directly, through the step sizes and field coefficients there, or through the chief ray the
        chunk starts from; under ``jacfwd`` each chunk carries only the ``n_active`` tangents that act
        on it directly (chosen at run time) plus four chief-ray directions shared by all parameters.
        The derivatives agree with the default to rounding (about 1e-12 of the largest entry measured).
        **If more than** ``n_active`` **parameters act on one chunk the derivatives are NaN**, never
        silently wrong: raise ``n_active`` or ``n_chunks`` then. More chunks shorten the chain of
        steps and need fewer active tangents each, but multiply the work per step; what is fastest
        depends on the column and the batch, so measure. First derivatives in forward mode only.
    """
    require_x64("em_multi_ray_map")
    if tangent_chunks is not None and not (len(tangent_chunks) == 2 and min(tangent_chunks) >= 1):
        raise ValueError(f"tangent_chunks={tangent_chunks!r} must be (n_chunks, n_active), both at least 1")
    if n_dirs is not None and n_dirs < math.comb(order + 3, 3):
        raise ValueError(f"n_dirs={n_dirs} is below the {math.comb(order + 3, 3)} needed at order {order}")
    dirs, pinvs, exps_tuple, _ = jet_basis(order=order, n_dirs=n_dirs)
    n_dirs = dirs.shape[0]
    y0_arr = jnp.asarray(y0_chiefs, dtype=jnp.float64)
    n_bundles = y0_arr.shape[0]
    scales = jnp.array([object_half_width, object_half_width, half_angle, half_angle], dtype=jnp.float64)

    lens_z_m = jnp.asarray(lens_z_m, dtype=jnp.float64)
    lens_hw_m = jnp.asarray(lens_hw_m, dtype=jnp.float64)
    lens_peak_T = jnp.asarray(lens_peak_T, dtype=jnp.float64)
    defl_z_m = jnp.asarray(defl_z_m, dtype=jnp.float64)
    defl_bxy_T = jnp.asarray(defl_bxy_T, dtype=jnp.float64)

    ends = _em_knot_ends(z_start, z_end, lens_z_m, lens_hw_m, defl_z_m, e_steps, include_electrostatic, tail_cutoff)
    if n_steps is None:
        mid = 0.5 * (ends[:-1] + ends[1:])
        active = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]
        p_h = (ends[1:] - ends[:-1]) / steps_per_piece
        z0_flat = (ends[:-1, None] + jnp.arange(steps_per_piece)[None, :] * p_h[:, None]).ravel()
        h_flat = jnp.repeat(p_h, steps_per_piece)
        act_flat = jnp.repeat(active, steps_per_piece, axis=0)
    else:
        # Spend a static budget of n_steps where the mesh needs them. Each piece gets a whole number of
        # equal steps (cumulative rounding of its share of the budget, in integer arithmetic), so steps
        # always end on the knots: lens cut-offs switch the field off discontinuously in its higher
        # axial derivatives, and a step straddling one costs orders of magnitude in accuracy.
        want = _em_piece_steps(
            ends, lens_z_m, lens_hw_m, lens_peak_T, defl_z_m, defl_bxy_T, e_steps, include_electrostatic,
            steps_per_piece, tail_cutoff, deflector_length_m, deflector_fringe_m, drift_unenergised,
        )
        n_total = int(n_steps)
        cum_want = jnp.concatenate((jnp.zeros(1, dtype=jnp.int64), jnp.cumsum(want.astype(jnp.int64))))
        total = cum_want[-1]
        cum = (cum_want * n_total + total // 2) // jnp.maximum(total, 1)
        s_idx = jnp.arange(n_total + 1, dtype=jnp.int64)
        piece = jnp.clip(jnp.searchsorted(cum, s_idx, side="right") - 1, 0, want.shape[0] - 1)
        in_piece = jnp.maximum(cum[piece + 1] - cum[piece], 1)
        frac = jnp.clip((s_idx - cum[piece]).astype(jnp.float64) / in_piece.astype(jnp.float64), 0.0, 1.0)
        # Skipped pieces are absorbed by their neighbours. Pinning both end nodes to the interval ends
        # matters for derivatives: a clipped knot has the same value as the interval end it was clipped
        # to but not the same tangent with respect to the element positions.
        nodes = (ends[piece] + frac * (ends[piece + 1] - ends[piece])).at[0].set(ends[0]).at[-1].set(ends[-1])
        z0_flat = nodes[:-1]
        h_flat = nodes[1:] - nodes[:-1]
        mid = 0.5 * (nodes[:-1] + nodes[1:])
        act_flat = jnp.abs(mid[:, None] - lens_z_m[None, :]) < tail_cutoff * lens_hw_m[None, :]

    # On GPU the scan carry is struct-of-arrays (4 chief components (B,), 4 x order Taylor terms
    # (B, n_dirs)): XLA then fuses a step into about half as many kernels. On CPU the same layout makes
    # XLA's fusion and simplifier passes blow up at compile time, so the array-of-structs carry is kept.
    soa = jax.default_backend() != "cpu"
    uniform_potential = not (include_electrostatic and e_steps is not None)
    rate_soa = _slope_rate_mag_soa if uniform_potential else _slope_rate_em_soa
    dirs_j = jnp.asarray(dirs)

    def initial_state(chiefs, scales):
        if soa:
            zeros = jnp.zeros((n_bundles, n_dirs), dtype=jnp.float64)
            p_init = tuple(jnp.broadcast_to(chiefs[:, c, None], (n_bundles, n_dirs)) for c in range(4))
            d_init = tuple(
                tuple(zeros + dirs_j[None, :, c] * scales[c] if k == 0 else zeros for k in range(order))
                for c in range(4)
            )
            return p_init, d_init
        d_init = (
            jnp.zeros((n_bundles, n_dirs, order, 4), dtype=jnp.float64)
            .at[:, :, 0, :]
            .set(dirs_j[None, :, :] * scales[None, None, :])
        )
        return chiefs, d_init

    def stage_coeffs(z0_s, h, act):
        return jax.vmap(
            lambda z: axial_em_coeffs(
                z,
                lens_z_m,
                lens_hw_m,
                lens_peak_T,
                act,
                defl_z_m,
                defl_bxy_T,
                e_steps=e_steps,
                phi0_V=phi0_V,
                voltage_V=voltage_V,
                include_electrostatic=include_electrostatic,
                tail_cutoff=tail_cutoff,
                deflector_length_m=deflector_length_m,
                deflector_fringe_m=deflector_fringe_m,
            )
        )(z0_s + h * DP5_C)

    # The axial field does not depend on the ray state: evaluate the (n_steps, 6 stages, 11) table for
    # every step in one batched pass instead of as several small kernels inside each loop iteration.
    sc_flat = jax.vmap(stage_coeffs)(z0_flat, h_flat, act_flat)

    def step_fn(carry, xs):
        p0, d0 = carry
        h, sc = xs
        if soa:
            # The reference ray is carried already broadcast over the jet directions: slicing it back to
            # (B,) each step costs extra kernels and carry copies, and the loop is bound by kernel count.
            vals, d_outs = jet(
                lambda x, y, xp, yp: _dp5_em_step_soa((x, y, xp, yp), h, sc, rate_soa),
                p0,
                tuple(tuple(dc) for dc in d0),
                factorial_scaled=False,
            )
            return (tuple(vals), tuple(tuple(dc) for dc in d_outs)), None
        p_b = jnp.broadcast_to(p0[:, None, :], (n_bundles, n_dirs, 4)).reshape(n_bundles * n_dirs, 4)
        d_flat = d0.reshape(n_bundles * n_dirs, order, 4)
        vals, d_outs = jet(
            lambda qb: _dp5_em_step(qb, h, sc),
            (p_b,),
            (tuple(d_flat[:, k, :] for k in range(order)),),
            factorial_scaled=False,
        )
        p_next = vals.reshape(n_bundles, n_dirs, 4)[:, 0, :]
        d_next = jnp.stack(d_outs, axis=1).reshape(n_bundles, n_dirs, order, 4)
        return (p_next, d_next), None

    def integrate_scan(y_init, h_all, sc_all):
        with _cheap_jet_rules():
            return jax.lax.scan(step_fn, y_init, (h_all, sc_all))[0]

    def coefficients(state_end):
        prim_end, ders_end = state_end
        if soa:
            prim_end = jnp.stack([pc[:, 0] for pc in prim_end], axis=-1)
            ders_end = jnp.stack([jnp.stack(dc, axis=-1) for dc in ders_end], axis=-1)
        return jnp.concatenate(
            [prim_end[:, None, :]]
            + [
                jnp.einsum("md,bdj->bmj", jnp.asarray(pinvs[n - 1]), ders_end[:, :, n - 1, :])
                for n in range(1, order + 1)
            ],
            axis=1,
        )

    # Values come from hand-written kernels where the Pallas GPU backend works; the CPU and any other
    # backend use the loop. Derivatives use the loop, or the chunked rule with ``tangent_chunks``.
    kernels = soa and _plgpu is not None and gpu_kernel_available()

    def map_via_loop(chiefs, h_all, sc_all, scales_a):
        return coefficients(integrate_scan(initial_state(chiefs, scales_a), h_all, sc_all))

    def map_via_kernels(chiefs, h_all, sc_all, scales_a):
        if compose_steps:
            return _map_by_composition(rate_soa, order, dirs_j, pinvs, exps_tuple, chiefs, h_all, sc_all, scales_a)
        state = initial_state(chiefs, scales_a)
        return coefficients(_integrate_in_one_kernel(integrate_scan, state, h_all, sc_all, rate_soa, order))

    if tangent_chunks is None and not (kernels and compose_steps):
        if kernels:
            return map_via_kernels(y0_arr, h_flat, sc_flat, scales)  # has its own tangent rule (the loop)
        return map_via_loop(y0_arr, h_flat, sc_flat, scales)

    if tangent_chunks is None:
        tangent_rule = partial(_jvp_flat, map_via_loop)
    else:
        tangent_rule = _chunked_tangent_rule(map_via_loop, rate_soa, exps_tuple, *tangent_chunks)

    @jax.custom_jvp
    def ray_map(chiefs, h_all, sc_all, scales_a):
        return (map_via_kernels if kernels else map_via_loop)(chiefs, h_all, sc_all, scales_a)

    @ray_map.defjvp
    def ray_map_jvp(primals, tangents):
        return tangent_rule(*primals, *tangents)

    return ray_map(y0_arr, h_flat, sc_flat, scales)


def aperture_pupil_and_specimen_map(
    z_source,
    z_aperture,
    z_specimen,
    aperture_radius_m: float,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    e_steps: jnp.ndarray | None = None,
    phi0_V: float = 0.0,
    voltage_V: float = 200e3,
    source_half_width: float = 30e-9,
    source_half_angle: float = 2e-3,
    order_upper: int = 3,
    steps_per_piece: int = 8,
    n_steps_aperture: int | None = None,
    n_steps_specimen: int | None = None,
    drift_unenergised: bool = False,
    compose_steps: bool = False,
    n_dirs_specimen: int | None = None,
    tangent_chunks: tuple[int, int] | None = None,
):
    """Expand source -> limiting aperture -> specimen and return ``(log_omega, m_ap, c_sp, m_sp)``.

    ``n_steps_aperture`` / ``n_steps_specimen`` and ``drift_unenergised`` are forwarded as ``n_steps`` /
    ``drift_unenergised`` to the source -> aperture and source -> specimen :func:`em_multi_ray_map` calls,
    ``compose_steps`` and ``tangent_chunks`` to both, and ``n_dirs_specimen`` as ``n_dirs`` to the
    source -> specimen call.
    """
    ap_scales = jnp.array([source_half_width, source_half_width, 1e-4, 1e-4], dtype=jnp.float64)
    c_ap = em_multi_ray_map(
        z_source,
        z_aperture,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        jnp.zeros((1, 4), dtype=jnp.float64),
        e_steps=e_steps,
        phi0_V=phi0_V,
        voltage_V=voltage_V,
        object_half_width=source_half_width,
        half_angle=1e-4,
        order=1,
        steps_per_piece=steps_per_piece,
        include_electrostatic=e_steps is not None,
        n_steps=n_steps_aperture,
        drift_unenergised=drift_unenergised,
        compose_steps=compose_steps,
        tangent_chunks=tangent_chunks,
    )[0]
    fidx1 = jnp.asarray(first_degree_indices(1))
    ref_ap = c_ap[0]
    m_ap = c_ap[fidx1].T / ap_scales[None, :]
    det_mab = jnp.abs(m_ap[0, 2] * m_ap[1, 3] - m_ap[0, 3] * m_ap[1, 2])
    log_omega = math.log(math.pi * aperture_radius_m**2) - jnp.log(jnp.maximum(det_mab, 1e-30))

    t0_chief = -(safe_inv_2x2(m_ap[:2, 2:]) @ ref_ap[:2])
    y0_chief = jnp.array([[0.0, 0.0, t0_chief[0], t0_chief[1]]], dtype=jnp.float64)

    sp_scales = jnp.array([source_half_width, source_half_width, source_half_angle, source_half_angle], dtype=jnp.float64)
    c_sp = em_multi_ray_map(
        z_source,
        z_specimen,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        y0_chief,
        e_steps=e_steps,
        phi0_V=phi0_V,
        voltage_V=voltage_V,
        object_half_width=source_half_width,
        half_angle=source_half_angle,
        order=order_upper,
        steps_per_piece=steps_per_piece,
        include_electrostatic=e_steps is not None,
        n_steps=n_steps_specimen,
        drift_unenergised=drift_unenergised,
        compose_steps=compose_steps,
        n_dirs=n_dirs_specimen,
        tangent_chunks=tangent_chunks,
    )[0]
    fidx_u = jnp.asarray(first_degree_indices(order_upper))
    m_sp = c_sp[fidx_u].T / sp_scales[None, :]
    return log_omega, m_ap, c_sp, m_sp


def tilted_bundle_ray_maps(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    y0_base,
    slope_kicks_xy=None,
    *,
    voltage_V: float = 200e3,
    object_half_width: float = 25e-6,
    half_angle: float = 3e-3,
    order: int = 3,
    steps_per_piece: int = 8,
    tail_cutoff: float = 20.0,
    deflector_length_m: float = 0.010,
    deflector_fringe_m: float = 0.002,
    n_steps: int | None = None,
    drift_unenergised: bool = False,
    n_dirs: int | None = None,
    compose_steps: bool = False,
    tangent_chunks: tuple[int, int] | None = None,
) -> jnp.ndarray:
    """Expand ``B`` local Taylor maps around ``y0_base`` tilted by arbitrary angular kicks ``slope_kicks_xy``.

    Parameters
    ----------
    y0_base : array_like, shape ``(4,)``
        Base chief-ray state ``(x0, y0, dx0/dz, dy0/dz)`` at ``z_start``.
    slope_kicks_xy : array_like, shape ``(B, 2)``, optional
        Angular kicks ``(dx/dz, dy/dz)`` added to ``y0_base`` for each bundle (e.g. ``(0, 0)``
        plus diffracted reflections from :class:`~temgym_core.components.BraggSample`). If ``None``,
        expands a single bundle at ``y0_base``.
    n_steps, drift_unenergised
        Forwarded to :func:`em_multi_ray_map`; see there and :func:`em_step_budget`.
    n_dirs : int, optional
        Number of Taylor-jet directions; see :func:`em_multi_ray_map`.
    """
    base = jnp.asarray(y0_base, dtype=jnp.float64)
    if slope_kicks_xy is None:
        y0_chiefs = base[None, :]
    else:
        kicks_2d = jnp.asarray(slope_kicks_xy, dtype=jnp.float64)
        kicks_4d = jnp.pad(kicks_2d, ((0, 0), (2, 0)))
        y0_chiefs = base[None, :] + kicks_4d

    return em_multi_ray_map(
        z_start,
        z_end,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        y0_chiefs,
        voltage_V=voltage_V,
        object_half_width=object_half_width,
        half_angle=half_angle,
        order=order,
        steps_per_piece=steps_per_piece,
        include_electrostatic=False,
        tail_cutoff=tail_cutoff,
        deflector_length_m=deflector_length_m,
        deflector_fringe_m=deflector_fringe_m,
        n_steps=n_steps,
        drift_unenergised=drift_unenergised,
        n_dirs=n_dirs,
        compose_steps=compose_steps,
        tangent_chunks=tangent_chunks,
    )


@lru_cache(maxsize=16)
def aperture_source_quadrature(aperture_points: int, source_nodes: int):
    """Cached ``(u_all, s_all, base_weights, du)`` quadrature arrays on unit disk x 2D Gauss-Hermite source."""
    side = np.linspace(-1.0, 1.0, int(aperture_points))
    du = float(side[1] - side[0])
    uu, vv = np.meshgrid(side, side)
    inside = uu**2 + vv**2 <= 1.0
    ap_grid = np.c_[uu[inside], vv[inside]]

    if int(source_nodes) <= 1:
        src_grid = np.zeros((1, 2), dtype=np.float64)
        src_w = np.ones(1, dtype=np.float64)
    else:
        nodes, nw = np.polynomial.hermite_e.hermegauss(int(source_nodes))
        sx, sy = np.meshgrid(nodes, nodes)
        src_grid = np.c_[sx.ravel(), sy.ravel()]
        src_w = np.outer(nw, nw).ravel() / (2.0 * math.pi)

    u_all = np.repeat(ap_grid, len(src_grid), axis=0).astype(np.float64)
    s_all = np.tile(src_grid, (len(ap_grid), 1)).astype(np.float64)
    base_w = (np.tile(src_w, len(ap_grid)) / len(ap_grid)).astype(np.float64)
    return u_all, s_all, base_w, du


def periodic_grating_transmission_1d(u, sigma, period_m: float, hole_fraction: float, offset_m: float = 0.0):
    """All-scale 1D periodic square-bar grating open-hole probability for a Gaussian beamlet footprint.

    Smoothly blends an exact 5-period ``erf`` window (for sharp resolved bars) into the 2-harmonic
    periodic Fourier series (for wide multi-period beamlets), preserving average open fraction
    ``hole_fraction`` everywhere.
    """
    h_half = 0.5 * hole_fraction * period_m
    u_mod = jnp.mod(u - offset_m + 0.5 * period_m, period_m) - 0.5 * period_m
    sig = jnp.maximum(sigma, 1e-12)
    erf_5 = (
        normal_interval_probability((-h_half - u_mod) / sig, (h_half - u_mod) / sig)
        + normal_interval_probability((-h_half - (u_mod - period_m)) / sig, (h_half - (u_mod - period_m)) / sig)
        + normal_interval_probability((-h_half - (u_mod + period_m)) / sig, (h_half - (u_mod + period_m)) / sig)
        + normal_interval_probability((-h_half - (u_mod - 2.0 * period_m)) / sig, (h_half - (u_mod - 2.0 * period_m)) / sig)
        + normal_interval_probability((-h_half - (u_mod + 2.0 * period_m)) / sig, (h_half - (u_mod + 2.0 * period_m)) / sig)
    )
    s_rel = sig / period_m
    fourier_2 = (
        hole_fraction
        + (2.0 * jnp.sin(math.pi * hole_fraction) / math.pi)
        * jnp.exp(-2.0 * (math.pi * s_rel) ** 2)
        * jnp.cos(2.0 * math.pi * u_mod / period_m)
        + (jnp.sin(2.0 * math.pi * hole_fraction) / math.pi)
        * jnp.exp(-8.0 * (math.pi * s_rel) ** 2)
        * jnp.cos(4.0 * math.pi * u_mod / period_m)
    )
    w_wide = jax.nn.sigmoid((s_rel - 0.32) / 0.04)
    return (1.0 - w_wide) * erf_5 + w_wide * fourier_2


def fast_gaussian_splat(
    centres,
    variance,
    weights,
    dose: float = 1.0,
    background: float = 0.0,
    *,
    shape_yx: tuple[int, int],
    stencil_half: int = 4,
) -> jnp.ndarray:
    """Local-stencil pixel-box Gaussian integrator matching :func:`~temgym_core.evaluate.gaussian_intensity_image`."""
    ny, nx = shape_yx
    k = 2 * stencil_half + 1
    width = jnp.sqrt(jnp.maximum(variance, 1e-12))
    cx = centres[:, 0] + nx / 2.0
    cy = centres[:, 1] + ny / 2.0

    ix0 = jnp.clip(jnp.floor(jax.lax.stop_gradient(cx)).astype(jnp.int32) - stencil_half, 0, nx - k)
    iy0 = jnp.clip(jnp.floor(jax.lax.stop_gradient(cy)).astype(jnp.int32) - stencil_half, 0, ny - k)
    offsets = jnp.arange(k + 1, dtype=jnp.float64)[None, :]
    xe = ix0[:, None] + offsets
    ye = iy0[:, None] + offsets

    px = normal_interval_probability((xe[:, :-1] - cx[:, None]) / width, (xe[:, 1:] - cx[:, None]) / width)
    py = normal_interval_probability((ye[:, :-1] - cy[:, None]) / width, (ye[:, 1:] - cy[:, None]) / width)
    patches = (dose * weights)[:, None, None] * (py[:, :, None] * px[:, None, :])

    rr = iy0[:, None, None] + jnp.arange(k, dtype=jnp.int32)[None, :, None]
    cc = ix0[:, None, None] + jnp.arange(k, dtype=jnp.int32)[None, None, :]
    flat_idx = (rr * nx + cc).ravel()
    img = jnp.zeros(ny * nx, dtype=jnp.float64).at[flat_idx].add(patches.ravel()).reshape(ny, nx)
    return img + background


__all__ = [
    "aperture_pupil_and_specimen_map",
    "aperture_source_quadrature",
    "axial_em_coeffs",
    "axial_magnetic_coeffs",
    "deflector_fields_T",
    "em_multi_ray_map",
    "em_step_budget",
    "eta_per_tesla_metre",
    "fast_gaussian_splat",
    "first_degree_indices",
    "jet_basis",
    "periodic_grating_transmission_1d",
    "safe_inv_2x2",
    "section_ray_map",
    "tilted_bundle_ray_maps",
]
