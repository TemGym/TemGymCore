"""Whether each Gaussian beamlet resolves the thin components it meets.

A thin component updates a beamlet with the value, gradient and Hessian of its optical path and
log transmission at the beamlet centre. This is exact when both are quadratic over the beamlet.
The diagnostic measures what the quadratic model leaves out over the support of each beamlet,
and how much narrower the beamlets would have to be.

Ported from jax-gaussian-optics (``gaussian_corrections``). TemGym names the optical path of a
component ``phase_shift``.
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .gaussian import GaussianBeam, taylor_expand


class QuadraticResidual(NamedTuple):
    """What a quadratic model leaves out of a function over the support of one beamlet.

    ``max_abs`` and ``rms`` summarise ``residuals``, the scaled differences at ``points`` (metres).
    """

    max_abs: jnp.ndarray
    rms: jnp.ndarray
    points: jnp.ndarray
    residuals: jnp.ndarray


class GaussianActionSamplingDiagnostic(NamedTuple):
    """Per beamlet: whether it resolves a component, and how much narrower it would have to be.

    Phase residuals are in radians and amplitude residuals in units of log amplitude. A width
    scale below 1 is the factor by which the beamlet width would have to shrink.
    """

    needs_refinement: jnp.ndarray
    phase_max_abs: jnp.ndarray
    phase_rms: jnp.ndarray
    amplitude_max_abs: jnp.ndarray
    amplitude_rms: jnp.ndarray
    phase_width_scale: jnp.ndarray
    amplitude_width_scale: jnp.ndarray
    recommended_width_scale: jnp.ndarray


def _as_single_gaussian(ray: GaussianBeam) -> GaussianBeam:
    if jnp.asarray(ray.r_xy).ndim > 1:
        raise ValueError("Expected a single Gaussian beam, got a batched bundle.")
    return ray


def _as_gaussian_bundle(ray: GaussianBeam) -> GaussianBeam:
    return ray.to_vector()


def _gaussian_bundle_size(ray: GaussianBeam) -> int:
    return int(jnp.asarray(ray.x).shape[0])


def _gaussian_bundle_d_xy(ray: GaussianBeam) -> jnp.ndarray:
    return jnp.stack((jnp.asarray(ray.dx), jnp.asarray(ray.dy)), axis=-1)


def _gaussian_at(ray: GaussianBeam, index: int) -> GaussianBeam:
    ray = _as_gaussian_bundle(ray)
    n = _gaussian_bundle_size(ray)

    def take(value):
        if value is None or isinstance(value, str):
            return value
        arr = jnp.asarray(value)
        if arr.ndim > 0 and arr.shape[0] == n:
            return arr[index]
        return arr

    return jax.tree.map(take, ray)


def _symmetrize_real(matrix: jnp.ndarray) -> jnp.ndarray:
    matrix = jnp.real(matrix)
    return 0.5 * (matrix + matrix.T)


def _symmetric_eigh_2x2(matrix: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    matrix = _symmetrize_real(matrix)
    a = matrix[0, 0]
    b = matrix[0, 1]
    d = matrix[1, 1]
    delta = jnp.sqrt((a - d) ** 2 + 4.0 * b * b)
    eigvals = jnp.array((0.5 * (a + d - delta), 0.5 * (a + d + delta)), dtype=matrix.dtype)
    theta = 0.5 * jnp.atan2(2.0 * b, a - d)
    cos_t = jnp.cos(theta)
    sin_t = jnp.sin(theta)
    eigvec_small = jnp.array((-sin_t, cos_t), dtype=matrix.dtype)
    eigvec_large = jnp.array((cos_t, sin_t), dtype=matrix.dtype)
    return eigvals, jnp.stack((eigvec_small, eigvec_large), axis=1)


def gaussian_envelope_precision(ray: GaussianBeam) -> jnp.ndarray:
    """Return k Im(Q_inv) of one beamlet: the 2 by 2 matrix of its envelope, in 1/m^2."""
    ray = _as_single_gaussian(ray)
    return ray.k * _symmetrize_real(jnp.imag(ray.Q_inv))


def _support_frame(ray: GaussianBeam, *, floor: float = 1e-300):
    precision = gaussian_envelope_precision(ray)
    eigvals, eigvecs = _symmetric_eigh_2x2(precision)
    eigvals = jnp.maximum(eigvals, floor)
    radii = jnp.sqrt(2.0 / eigvals)
    return precision, eigvals, eigvecs, radii


def gaussian_1e_radii(ray: GaussianBeam, *, floor: float = 1e-300) -> jnp.ndarray:
    """Return the two principal 1/e amplitude radii of one beamlet, in metres."""
    _, _, _, radii = _support_frame(ray, floor=floor)
    return radii


def _default_support_directions(dtype):
    dirs = jnp.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [1.0, 1.0],
            [1.0, -1.0],
            [-1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=dtype,
    )
    return dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)


def gaussian_support_offsets(
    ray: GaussianBeam,
    *,
    support_radius: float = 1.0,
    directions: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return offsets (metres) from the beamlet centre at ``support_radius`` times its 1/e radii.

    The offsets point along ``directions``, given in the principal frame of the envelope.
    """
    ray = _as_single_gaussian(ray)
    _, _, eigvecs, radii = _support_frame(ray)
    radii = support_radius * radii
    if directions is None:
        directions = _default_support_directions(radii.dtype)
    directions = jnp.asarray(directions, dtype=radii.dtype)
    return (directions * radii[None, :]) @ eigvecs.T


def _bundle_support_offsets(
    ray: GaussianBeam,
    *,
    support_radius: float = 1.0,
    directions: jnp.ndarray | None = None,
):
    ray = _as_gaussian_bundle(ray)
    precision = ray.k[..., None, None] * jnp.imag(ray.Q_inv)
    eigvals, eigvecs = jax.vmap(_symmetric_eigh_2x2)(precision)
    eigvals = jnp.maximum(eigvals, 1e-300)
    radii = support_radius * jnp.sqrt(2.0 / eigvals)
    if directions is None:
        directions = _default_support_directions(radii.dtype)
    directions = jnp.asarray(directions, dtype=radii.dtype)
    scaled = directions[None, :, :] * radii[:, None, :]
    return jnp.einsum("ndi,nji->ndj", scaled, eigvecs)


def quadratic_residual_on_beam(
    fn: Callable[..., jnp.ndarray],
    ray: GaussianBeam,
    *args,
    scale: float | jnp.ndarray | None = None,
    support_radius: float = 1.0,
    directions: jnp.ndarray | None = None,
    complex_valued: bool = False,
) -> QuadraticResidual:
    """Compare ``fn`` with its quadratic Taylor model about one beamlet centre, over its support.

    The differences are multiplied by ``scale``, for example the wavenumber for an optical path.
    """
    ray = _as_single_gaussian(ray)
    xy_ref = ray.r_xy
    offsets = gaussian_support_offsets(
        ray,
        support_radius=support_radius,
        directions=directions,
    )
    points = xy_ref[None, :] + offsets
    if complex_valued:
        d0, d1, d2 = taylor_expand(fn, xy_ref, *args)
    else:
        def scalar_fn(xy, *fn_args):
            return jnp.real(fn(xy, *fn_args))

        d0 = scalar_fn(xy_ref, *args)
        d1 = jax.grad(scalar_fn)(xy_ref, *args)
        d2 = jax.hessian(scalar_fn)(xy_ref, *args)

    if scale is None:
        scale = 1.0

    def residual_at(offset, point):
        model = d0 + jnp.dot(d1, offset) + 0.5 * jnp.dot(offset, d2 @ offset)
        return scale * (fn(point, *args) - model)

    residuals = jax.vmap(residual_at)(offsets, points)
    abs_residuals = jnp.abs(residuals)
    return QuadraticResidual(
        max_abs=jnp.max(abs_residuals),
        rms=jnp.sqrt(jnp.mean(abs_residuals**2)),
        points=points,
        residuals=residuals,
    )


def estimate_width_scale_for_residual(
    residual: float | jnp.ndarray,
    *,
    target: float = 0.25,
    order: int = 3,
    min_scale: float = 0.1,
    max_scale: float = 1.0,
) -> jnp.ndarray:
    """Return the width scale that brings a residual of order ``order`` down to ``target``.

    A residual of cubic order falls with the cube of the beamlet width. The scale is clipped to
    ``min_scale`` and ``max_scale``.
    """
    residual = jnp.asarray(residual)
    safe = jnp.maximum(residual, 1e-300)
    scale = (target / safe) ** (1.0 / order)
    scale = jnp.where(residual <= target, max_scale, scale)
    return jnp.clip(scale, min_scale, max_scale)


def _zero_bundle_metrics(ray: GaussianBeam):
    n = _gaussian_bundle_size(_as_gaussian_bundle(ray))
    zeros = jnp.zeros((n,), dtype=jnp.float64)
    ones = jnp.ones((n,), dtype=jnp.float64)
    return zeros, zeros, ones


def _bundle_quadratic_residuals(
    fn: Callable[..., jnp.ndarray],
    ray: GaussianBeam,
    *,
    fn_args: tuple[jnp.ndarray, ...] = (),
    derivative_fn: Callable[..., tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]] | None = None,
    scale: jnp.ndarray | float = 1.0,
    support_radius: float = 1.0,
    directions: jnp.ndarray | None = None,
    target: float = 0.25,
    min_width_scale: float = 0.1,
):
    ray = _as_gaussian_bundle(ray)
    x, y = jnp.broadcast_arrays(jnp.asarray(ray.x), jnp.asarray(ray.y))
    xy_ref = jnp.stack((x, y), axis=-1)
    offsets = _bundle_support_offsets(
        ray,
        support_radius=support_radius,
        directions=directions,
    )
    points = xy_ref[:, None, :] + offsets

    if derivative_fn is None:
        def scalar_fn(xy, *args):
            return jnp.real(fn(xy, *args))

        d0 = jax.vmap(scalar_fn)(xy_ref, *fn_args)
        d1 = jax.vmap(jax.grad(scalar_fn))(xy_ref, *fn_args)
        d2 = jax.vmap(jax.hessian(scalar_fn))(xy_ref, *fn_args)
    else:
        d0, d1, d2 = derivative_fn(xy_ref, *fn_args)
    model = (
        d0[:, None]
        + jnp.einsum("ni,ndi->nd", d1, offsets)
        + 0.5 * jnp.einsum("ndi,nij,ndj->nd", offsets, d2, offsets)
    )
    scale = jnp.asarray(scale)
    if scale.ndim == 0:
        scale = jnp.broadcast_to(scale, (xy_ref.shape[0],))
    def fn_on_beam(beam_points, *beam_args):
        return jax.vmap(lambda point: fn(point, *beam_args))(beam_points)

    fn_points = jax.vmap(fn_on_beam)(points, *fn_args)
    residuals = scale[:, None] * (fn_points - model)
    abs_residuals = jnp.abs(residuals)
    max_abs = jnp.max(abs_residuals, axis=1)
    rms = jnp.sqrt(jnp.mean(abs_residuals**2, axis=1))
    width_scale = estimate_width_scale_for_residual(
        max_abs,
        target=target,
        min_scale=min_width_scale,
    )
    return max_abs, rms, width_scale


def _path_needs_slope(component) -> bool:
    """Return whether the optical path of the component also takes the beam slope (SeidelLens)."""
    import inspect

    return hasattr(component, "phase_shift") and len(
        inspect.signature(component.phase_shift).parameters
    ) == 2


def diagnose_gaussian_action_sampling(
    component,
    ray: GaussianBeam,
    *,
    phase_tol: float = 0.25,
    amplitude_tol: float = 0.05,
    support_radius: float = 1.0,
    directions: jnp.ndarray | None = None,
    min_width_scale: float = 0.1,
    log_floor: float = -50.0,
    check_phase: bool = True,
    check_amplitude: bool = True,
) -> GaussianActionSamplingDiagnostic:
    """Estimate whether a component is locally resolved by each Gaussian.

    The diagnostic compares the component's pathlength and log-transmission
    against their local quadratic Taylor models over each beam's Gaussian
    support. Phase residuals are reported in radians, while amplitude residuals
    are reported in log-amplitude units.
    """

    ray = _as_gaussian_bundle(ray)

    if check_phase and _path_needs_slope(component):
        phase_max_abs, phase_rms, phase_width_scale = _bundle_quadratic_residuals(
            component.phase_shift,
            ray,
            fn_args=(_gaussian_bundle_d_xy(ray),),
            scale=ray.k,
            support_radius=support_radius,
            directions=directions,
            target=phase_tol,
            min_width_scale=min_width_scale,
        )
    elif check_phase and hasattr(component, "phase_shift"):
        phase_max_abs, phase_rms, phase_width_scale = _bundle_quadratic_residuals(
            lambda xy: jnp.real(component.phase_shift(xy)),
            ray,
            derivative_fn=getattr(component, "pathlength_value_grad_hessian", None),
            scale=ray.k,
            support_radius=support_radius,
            directions=directions,
            target=phase_tol,
            min_width_scale=min_width_scale,
        )
    else:
        phase_max_abs, phase_rms, phase_width_scale = _zero_bundle_metrics(ray)

    if check_amplitude and hasattr(component, "log_transmission"):
        def log_transmission(xy):
            return jnp.real(jnp.logaddexp(component.log_transmission(xy), log_floor))

        amplitude_max_abs, amplitude_rms, amplitude_width_scale = _bundle_quadratic_residuals(
            log_transmission,
            ray,
            derivative_fn=getattr(component, "log_transmission_value_grad_hessian", None),
            support_radius=support_radius,
            directions=directions,
            target=amplitude_tol,
            min_width_scale=min_width_scale,
        )
    else:
        amplitude_max_abs, amplitude_rms, amplitude_width_scale = _zero_bundle_metrics(ray)

    needs_refinement = (phase_max_abs > phase_tol) | (amplitude_max_abs > amplitude_tol)
    recommended_width_scale = jnp.minimum(phase_width_scale, amplitude_width_scale)
    return GaussianActionSamplingDiagnostic(
        needs_refinement=needs_refinement,
        phase_max_abs=phase_max_abs,
        phase_rms=phase_rms,
        amplitude_max_abs=amplitude_max_abs,
        amplitude_rms=amplitude_rms,
        phase_width_scale=phase_width_scale,
        amplitude_width_scale=amplitude_width_scale,
        recommended_width_scale=recommended_width_scale,
    )
