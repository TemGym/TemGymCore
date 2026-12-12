"""Lenses, matrix transport, solenoids and electromagnetic lenses."""


from __future__ import annotations

import dataclasses
import warnings


from functools import partial

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
from jax import lax

from .. import Degrees
from ..gaussian import (
    FreeSpacePropagator,
    GaussianBeam,
    _matvec,
    _pupil_action_to_spatial,
    apply_action_delta,
    taylor_expand,
)
from ..aberrations import (
    KrivanekCoeffs,
    SeidelCoeffs,
    Seidel_object_pos_aperture_pos,
    W_krivanek_cartesian,
)
from ..constants import (
    VACUUM_PERMEABILITY,
    compute_Rc_from_voltage,
    effective_accelerating_potential,
)
from ..ray import Ray



from ._base import (
    Component,
    GaussianActionComponent,
    _call_single_or_batched_gaussian,
    _matmat,
    _rotate_quadratic_form,
    _uses_default_log_transmission,
)
from .deflection import Rotator


# Lenses and matrix transport

@jdc.pytree_dataclass
class Lens(GaussianActionComponent):
    """Thin round lens; focal_length, x0 and y0 use the beam length unit."""

    z: float
    focal_length: float
    x0: float = 0.0
    y0: float = 0.0

    def _call_ray(self, ray: Ray):
        f = self.focal_length
        x = ray.x - self.x0 * ray._one
        y = ray.y - self.y0 * ray._one
        dx, dy = ray.dx, ray.dy
        new_dx = -x / f + dx
        new_dy = -y / f + dy
        pathlength = ray.pathlength - (x**2 + y**2) / (2 * f)
        return ray.derive(dx=new_dx, dy=new_dy, pathlength=pathlength)

    def _call_gaussian(self, ray: GaussianBeam):
        if (
            type(self).phase_shift is not Lens.phase_shift
            or not _uses_default_log_transmission(self)
        ):
            return GaussianActionComponent._call_gaussian(self, ray)

        x = ray.x - self.x0 * ray._one
        y = ray.y - self.y0 * ray._one
        focal_length = jnp.asarray(self.focal_length, dtype=jnp.float64)
        q_delta = (-1.0 / focal_length)[..., None, None] * jnp.eye(
            2, dtype=jnp.asarray(ray.Q_inv).dtype
        )
        return ray.derive(
            dx=ray.dx - x / focal_length,
            dy=ray.dy - y / focal_length,
            pathlength=ray.pathlength
            - (x * x + y * y) / (2.0 * focal_length),
            Q_inv=ray.Q_inv + q_delta,
        )

    def phase_shift(self, xy: jnp.ndarray):  # type: ignore # noqa
        x, y = xy[..., 0] - self.x0, xy[..., 1] - self.y0
        rho2 = x * x + y * y
        return -0.5 * rho2 / self.focal_length


@jdc.pytree_dataclass
class Stigmator(GaussianActionComponent):
    """Anisotropic thin lens with independent focal lengths in x and y."""

    z: float
    focal_length_x: float
    focal_length_y: float
    x0: float = 0.0
    y0: float = 0.0

    def _call_ray(self, ray: Ray):
        fx = self.focal_length_x
        fy = self.focal_length_y
        x = ray.x - self.x0 * ray._one
        y = ray.y - self.y0 * ray._one
        dx, dy = ray.dx, ray.dy

        new_dx = -x / fx + dx
        new_dy = -y / fy + dy
        pathlength = ray.pathlength - (x**2) / (2 * fx) - (y**2) / (2 * fy)
        return ray.derive(dx=new_dx, dy=new_dy, pathlength=pathlength)

    def _call_gaussian(self, ray: GaussianBeam):
        if (
            type(self).phase_shift is not Stigmator.phase_shift
            or not _uses_default_log_transmission(self)
        ):
            return GaussianActionComponent._call_gaussian(self, ray)

        x = ray.x - self.x0 * ray._one
        y = ray.y - self.y0 * ray._one
        focal_length_x = jnp.asarray(self.focal_length_x, dtype=jnp.float64)
        focal_length_y = jnp.asarray(self.focal_length_y, dtype=jnp.float64)
        powers = jnp.stack((-1.0 / focal_length_x, -1.0 / focal_length_y), axis=-1)
        q_delta = powers[..., :, None].astype(jnp.asarray(ray.Q_inv).dtype) * jnp.eye(
            2, dtype=jnp.asarray(ray.Q_inv).dtype
        )
        return ray.derive(
            dx=ray.dx - x / focal_length_x,
            dy=ray.dy - y / focal_length_y,
            pathlength=ray.pathlength
            - x * x / (2.0 * focal_length_x)
            - y * y / (2.0 * focal_length_y),
            Q_inv=ray.Q_inv + q_delta,
        )

    def phase_shift(self, xy: jnp.ndarray):
        x = xy[..., 0] - self.x0
        y = xy[..., 1] - self.y0
        return -0.5 * (x * x / self.focal_length_x + y * y / self.focal_length_y)


@jdc.pytree_dataclass
class KrivanekLens(Lens):
    """Thin lens with Krivanek aberrations.

    Rays and Gaussian beamlets take the same local optical action, ``phase_shift``: the ideal
    lens path plus the aberration function of the aperture position. The aberration function
    is written in x and y, so its derivatives of every order exist on the axis.

    The aberration angle is the position on the lens divided by the focal length. It equals
    the angle of a ray at the object only when the object stands in the front focal plane.
    There the coefficients have their textbook meaning. For another object distance
    the same lens also gives aberrations that depend on the object position. Use
    :func:`temgym_core.ray_map.ray_map` to read the aberrations that a column has at a plane.
    """

    coeffs: KrivanekCoeffs = dataclasses.field(default_factory=KrivanekCoeffs)

    def _call_gaussian(self, ray: GaussianBeam):
        # The aberration needs the generic local-action expansion rather than
        # Lens's exact quadratic fast path.
        return GaussianActionComponent._call_gaussian(self, ray)

    def _call_ray(self, ray: Ray):
        return GaussianActionComponent._call_ray(self, ray)

    def phase_shift(self, xy: jnp.ndarray):
        x = xy[..., 0] - self.x0
        y = xy[..., 1] - self.y0
        f = self.focal_length
        return -0.5 * (x * x + y * y) / f - W_krivanek_cartesian(x / f, y / f, self.coeffs)


@jdc.pytree_dataclass
class AberratedLensKrivanek(KrivanekLens):
    def __post_init__(self):
        warnings.warn(
            "`AberratedLensKrivanek` is deprecated; use `KrivanekLens`.",
            DeprecationWarning,
            stacklevel=2,
        )


@jdc.pytree_dataclass
class SeidelLens(Lens):
    """Local Gaussian approximation to the Seidel object-to-pupil kernel.

    Position, slope, and object_plane_dist determine the reference object
    coordinate internally. A joint quadratic expansion about the aberrated
    central ray is integrated analytically, retaining its positive decay
    curvature explicitly. The kernel uses the Fresnel amplitude and
    exp(-ik W); field-dependent pupil apodization is not included.

    The central-ray solve assumes a smooth branch near the ideal ray, and
    beam widths must resolve the omitted higher-order terms. ``object_xy``
    optionally selects the prescribed point-object pupil phase instead.
    """

    object_plane_dist: float = 0.0
    coeffs: SeidelCoeffs = dataclasses.field(default_factory=SeidelCoeffs)
    object_xy: tuple[float, float] | None = None

    def _call_ray(self, ray: Ray):
        raise NotImplementedError(
            "SeidelLens is not implemented for singular rays. Use ray_family='gaussian'."
        )

    def log_transmission(self, xy):
        return 0.0

    def _seidel_coefficients(self):
        return self.coeffs

    def _phase_shift_at_object(self, xy, object_xy):
        xy = jnp.asarray(xy)
        x_a, y_a = xy[..., 0], xy[..., 1]
        rho2 = (x_a - self.x0) ** 2 + (y_a - self.y0) ** 2
        aberration = Seidel_object_pos_aperture_pos(
            object_xy[..., 0], object_xy[..., 1], x_a, y_a,
            self._seidel_coefficients(),
        )
        return -0.5 * rho2 / self.focal_length - aberration

    def phase_shift(self, xy, dxy):
        object_xy = (
            jnp.asarray(self.object_xy)
            if self.object_xy is not None
            else jnp.asarray(xy) - self.object_plane_dist * jnp.asarray(dxy)
        )
        return self._phase_shift_at_object(xy, object_xy)

    def complex_action(self, xy: jnp.ndarray, dxy: jnp.ndarray, k: float) -> complex:
        logA = self.log_transmission(xy)
        L = jnp.logaddexp(logA, -50)
        return self.phase_shift(xy, dxy) - 1j * (L / k)

    def _call_gaussian(self, ray: GaussianBeam) -> GaussianBeam:
        return _call_single_or_batched_gaussian(ray, self._call_gaussian_single)

    def _call_gaussian_single(self, ray: GaussianBeam) -> GaussianBeam:
        if self.object_xy is None:
            return self._joint_gaussian(ray)
        else:
            def action_at_object(xy):
                log_amplitude = jnp.logaddexp(self.log_transmission(xy), -50.0)
                return self._phase_shift_at_object(
                    xy, jnp.asarray(self.object_xy)
                ) - 1j * log_amplitude / ray.k

            terms = taylor_expand(action_at_object, ray.r_xy)

        r_xy, d_xy, amplitude, pathlength, Q_new = apply_action_delta(ray, *terms)
        return ray.derive(
            x=r_xy[..., 0], y=r_xy[..., 1], dx=d_xy[..., 0], dy=d_xy[..., 1],
            z=ray.z, amplitude=amplitude, pathlength=pathlength, Q_inv=Q_new,
        )

    def _joint_gaussian(self, ray: GaussianBeam):
        distance = self.object_plane_dist
        # This is the same reparameterization as W(aperture, slope). Object
        # coordinates are internal integration variables, not extra inputs.
        object_xy = ray.r_xy - distance * ray.d_xy

        def phase(endpoints):
            return self._phase_shift_at_object(endpoints[2:], endpoints[:2])

        def central_ray_step(_, aperture_xy):
            endpoints = jnp.concatenate((object_xy, aperture_xy))
            gradient = jax.grad(phase)(endpoints)
            hessian = jax.hessian(phase)(endpoints)
            residual = aperture_xy - ray.r_xy - distance * gradient[:2]
            jacobian = jnp.eye(2) - distance * hessian[:2, 2:]
            return aperture_xy - jnp.linalg.solve(jacobian, residual)

        aperture_xy = lax.fori_loop(0, 6, central_ray_step, ray.r_xy)

        endpoints = jnp.concatenate((object_xy, aperture_xy))
        value, gradient, hessian = map(jnp.real, taylor_expand(phase, endpoints))
        go, ga = gradient[:2], gradient[2:]
        hoo, hoa = hessian[:2, :2], hessian[:2, 2:]
        eye = jnp.eye(2, dtype=ray.Q_inv.dtype)
        t = eye - distance * ray.Q_inv
        jacobian = eye - distance * hoa

        # For a real joint action, the output imaginary curvature is a
        # congruence of the incoming positive imaginary curvature. Computing
        # it as Im(Q + delta_Q) loses that positivity near a distortion fold.
        # U = inv(I + d*t*Hoo); Im(Q_out) = J.T U Im(Q) U.H J.
        mapped = jnp.linalg.solve((eye + distance*t @ hoo).conj().T, jacobian)
        imaginary_q = jnp.real(mapped.conj().T @ jnp.imag(ray.Q_inv) @ mapped)
        prefactor, _, delta_q = _pupil_action_to_spatial(
            ray, distance, 0., jnp.zeros(4), hessian)
        real_q = jnp.real(ray.Q_inv + delta_q)
        q = real_q + 1j*imaginary_q
        q = .5*(q+q.T)

        # Evaluate at the stationary centre rather than re-expanding about
        # the old pupil position and cancelling large imaginary path terms.
        # This also works at d=0: the slope includes both endpoint gradients.
        output = ray.derive(
            x=aperture_xy[0], y=aperture_xy[1],
            dx=ray.dx+go[0]+ga[0], dy=ray.dy+go[1]+ga[1],
            amplitude=ray.amplitude*jnp.exp(-ray.k*jnp.imag(prefactor)),
            pathlength=ray.pathlength+value+distance*(ray.d_xy @ go+.5*(go @ go))
            +jnp.real(prefactor), Q_inv=q,
        )
        # Pupil transmission is a spatial action after the real joint kernel.
        # Retain it for subclasses; the native Seidel/DistortedLens is lossless.
        terms = taylor_expand(lambda xy: -1j*jnp.logaddexp(
            self.log_transmission(xy), -50.)/ray.k, output.r_xy)
        xy, slope, amplitude, pathlength, curvature = apply_action_delta(output, *terms)
        return output.derive(x=xy[0], y=xy[1], dx=slope[0], dy=slope[1],
                             amplitude=amplitude, pathlength=pathlength, Q_inv=curvature)


@jdc.pytree_dataclass
class DistortedLens(SeidelLens):
    """Radial and tangential terms of the Seidel wave aberration."""

    IsoDist: float = 0.0
    AnisoDist: float = 0.0

    def _seidel_coefficients(self):
        return SeidelCoeffs(E=self.IsoDist, e=self.AnisoDist)


@jdc.pytree_dataclass(kw_only=True)
class ABCDTransfer(Component):
    """Linear 4D map with 2×2 A, B, C, D blocks in [x, y, dx, dy] order.

    Transports positions, slopes and Gaussian curvature. This primitive does
    not add optical path or the coherent amplitude factor; physical wrappers
    such as HardEdgeSolenoid supply them.

    With ``length`` (metres) the map spans a region of the column: it takes a
    ray at its entrance ``z`` to its exit ``z + length``, and the legacy plot
    draws the region as a rectangle. With ``length = 0`` the map acts at ``z``.
    """

    A: jnp.ndarray
    B: jnp.ndarray
    C: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.zeros((2, 2), dtype=jnp.float64)
    )
    D: jnp.ndarray = dataclasses.field(
        default_factory=lambda: jnp.eye(2, dtype=jnp.float64)
    )
    z: float = 0.0
    length: float = 0.0

    def _call_ray(self, ray: Ray):
        A = jnp.asarray(self.A, dtype=jnp.float64)
        B = jnp.asarray(self.B, dtype=jnp.float64)
        C = jnp.asarray(self.C, dtype=jnp.float64)
        D = jnp.asarray(self.D, dtype=jnp.float64)
        r_xy_new = _matvec(A, ray.r_xy) + _matvec(B, ray.d_xy)
        d_xy_new = _matvec(C, ray.r_xy) + _matvec(D, ray.d_xy)

        return ray.derive(
            x=r_xy_new[..., 0],
            y=r_xy_new[..., 1],
            dx=d_xy_new[..., 0],
            dy=d_xy_new[..., 1],
            z=ray.z + self.length,
        )

    def _call_gaussian(self, ray: GaussianBeam) -> GaussianBeam:
        A = jnp.asarray(self.A, dtype=jnp.float64)
        B = jnp.asarray(self.B, dtype=jnp.float64)
        C = jnp.asarray(self.C, dtype=jnp.float64)
        D = jnp.asarray(self.D, dtype=jnp.float64)

        r_xy_new = _matvec(A, ray.r_xy) + _matvec(B, ray.d_xy)
        d_xy_new = _matvec(C, ray.r_xy) + _matvec(D, ray.d_xy)

        Q = ray.Q_inv
        denom = A + _matmat(B, Q)
        numer = C + _matmat(D, Q)
        def complex_denominator(_):
            # Solve the transposed system for numer @ inv(denom), retaining
            # any leading bundle axes.
            return jnp.swapaxes(jnp.linalg.solve(
                jnp.swapaxes(denom, -1, -2),
                jnp.swapaxes(numer, -1, -2)), -1, -2)

        def real_denominator(_):
            # With B=0, a complex solve can contaminate tiny decay curvature
            # with roundoff from the real curvature after a Seidel fold.
            real = jnp.swapaxes(jnp.linalg.solve(
                jnp.swapaxes(A, -1, -2),
                jnp.swapaxes(jnp.real(numer), -1, -2)), -1, -2)
            imag = jnp.swapaxes(jnp.linalg.solve(
                jnp.swapaxes(A, -1, -2),
                jnp.swapaxes(_matmat(D, jnp.imag(Q)), -1, -2)), -1, -2)
            return real + 1j*imag

        Q_new = jax.lax.cond(jnp.all(B == 0), real_denominator,
                             complex_denominator, operand=None)

        return ray.derive(
            x=r_xy_new[..., 0],
            y=r_xy_new[..., 1],
            dx=d_xy_new[..., 0],
            dy=d_xy_new[..., 1],
            Q_inv=Q_new,
            z=ray.z + self.length,
        )


@jdc.pytree_dataclass
class ThickLens(Component):
    """Ray-only principal-plane approximation, with separate object/image planes."""

    z_po: float
    z_pi: float
    focal_length: float

    def _call_ray(self, ray: Ray):
        f = self.focal_length
        x, y, dx, dy = ray.x, ray.y, ray.dx, ray.dy

        new_dx = -x / f + dx
        new_dy = -y / f + dy
        pathlength = ray.pathlength - (x**2 + y**2) / (2 * f)
        new_z = ray.z - (self.z_po - self.z_pi)

        return ray.derive(dx=new_dx, dy=new_dy, pathlength=pathlength, z=new_z)

    def _call_gaussian(self, ray: GaussianBeam):
        raise NotImplementedError(
            "ThickLens is not implemented for gaussian beams."
        )

    @property
    def z(self):
        return self.z_po


@jdc.pytree_dataclass(kw_only=True)
class HardEdgeSolenoid(Component):
    """Entrance at ``z``, body length in metres, signed Larmor integral ``q``.

    Includes both edges and propagation through the body. Rotation is -q;
    q is proportional to current / relativistic momentum. This ideal uniform
    field is distinct from the principal-plane ``ThickLens`` approximation.
    Rays and Gaussian beamlets accumulate the same quadratic action; coherent
    transport adds the Gouy factor. The coherent branch covers the first radial
    half-period, abs(q) < pi; longer fields must be split into shorter bodies to
    continue the phase.
    """

    z: float
    length: float
    q: float

    @property
    def matrix(self):
        q, length = jnp.asarray(self.q), jnp.asarray(self.length)
        cosine, sine = jnp.cos(q), jnp.sin(q)
        rotation = jnp.array([[cosine, sine], [-sine, cosine]])
        drift = length * jnp.sinc(q / jnp.pi)
        power = -q * sine / length
        return jnp.block([
            [cosine * rotation, drift * rotation],
            [power * rotation, cosine * rotation],
        ])

    @staticmethod
    def _action(ray_in, ray_out):
        """Homogeneous quadratic canonical action, including magnetic rotation."""
        return .5 * (jnp.sum(ray_out.r_xy * ray_out.d_xy, axis=-1)
                     - jnp.sum(ray_in.r_xy * ray_in.d_xy, axis=-1))

    def _call_ray(self, ray):
        m = self.matrix
        out = ABCDTransfer(A=m[:2, :2], B=m[:2, 2:],
                           C=m[2:, :2], D=m[2:, 2:])(ray)
        return out.derive(z=ray.z + self.length,
                          pathlength=ray.pathlength + self._action(ray, out))

    def _call_gaussian(self, ray):
        m = self.matrix
        out = ABCDTransfer(A=m[:2, :2], B=m[:2, 2:],
                           C=m[2:, :2], D=m[2:, 2:])(ray)
        # The solenoid is symplectic: preserve its positive decay curvature
        # by congruence. Extracting Im(Q) from the complex quotient can turn
        # nearly collapsed Seidel beamlets into growing Gaussians.
        transport = m[:2, :2] + m[:2, 2:] @ ray.Q_inv
        inverse = jnp.linalg.solve(transport, jnp.broadcast_to(
            jnp.eye(2, dtype=transport.dtype), transport.shape))
        decay = jnp.real(jnp.swapaxes(inverse.conj(), -1, -2)
                         @ jnp.imag(ray.Q_inv) @ inverse)
        curvature = jnp.real(out.Q_inv) + 1j*decay
        out = out.derive(Q_inv=.5*(curvature+jnp.swapaxes(curvature, -1, -2)))
        # Remove the real rotation from A+BQ before following its phase.
        # For |q|<pi, b>0 and both modal factors lie in the upper half-plane.
        b = self.length * jnp.sinc(self.q / jnp.pi)
        denominator = jnp.cos(self.q) * jnp.eye(2) + b * ray.Q_inv
        determinant = jnp.linalg.det(denominator)
        root = jnp.sqrt(determinant)
        root = jnp.where(jnp.imag(determinant) < 0., -root, root)
        valid = (jnp.abs(self.q) < jnp.pi) & (self.length > 0)
        return out.derive(
            z=ray.z + self.length,
            pathlength=ray.pathlength + self._action(ray, out),
            amplitude=jnp.where(valid, ray.amplitude / root, jnp.nan + 0j),
        )


@jdc.pytree_dataclass
class RotatingLens(Component):
    """A rotation in degrees followed by a thin round lens."""

    z: float
    focal_length: float
    rotation: Degrees
    x0: float = 0.0
    y0: float = 0.0

    def _call_ray(self, ray: Ray):
        rotated_ray = Rotator(z=self.z, angle=self.rotation)(ray)
        return Lens(z=self.z, focal_length=self.focal_length, x0=self.x0, y0=self.y0)(
            rotated_ray
        )

    def _call_series(self, series):
        return Lens(z=self.z, focal_length=self.focal_length, x0=self.x0, y0=self.y0)(
            series.with_frame_turned(jnp.deg2rad(self.rotation))
        )

    def _call_gaussian(self, ray: GaussianBeam):
        return self._call_ray(ray)


@jdc.pytree_dataclass
class ElectromagneticLens(Component):
    """Current-controlled focus, optional body drift, then magnetic rotation.

    Focal length varies inversely with excitation squared; rotation is linear
    in excitation, with relativistic voltage factors. Nonzero Tc represents
    the body as two half-strength lenses separated by a drift.

    A lens that sits off the optical axis (x0, y0, in the beam length unit)
    focuses and rotates about its own axis, for rays and Gaussian beams alike:
    a ray on the optical axis is then deflected, differently at each excitation.
    """

    z: float
    turns: float
    current: float
    Gc: float  # Voltage / (ampere-turns squared × beam length unit)
    Tc: float = 0.0  # Beam length unit / ampere-turn
    x0: float = 0.0
    y0: float = 0.0
    stigmator_strength_x: float = 0.0
    stigmator_strength_y: float = 0.0
    stigmator_eps: float = 1e-6

    @property
    def excitation(self) -> float:
        return self.turns * self.current

    @property
    def I0(self) -> float:
        """Backward-compatible alias for ampere-turn excitation."""
        return self.excitation

    def focal_length(self, voltage: float) -> float:
        V_star = effective_accelerating_potential(voltage)
        denom = jnp.asarray(self.Gc) * jnp.asarray(self.excitation) ** 2
        return jnp.where(denom == 0.0, jnp.inf, V_star / denom)

    def focal_length_at(self, voltage: float) -> float:
        """Convenience alias for focal_length(voltage)."""
        return self.focal_length(voltage)

    def rotation_angle(self, voltage: float) -> float:
        return compute_Rc_from_voltage(voltage) * self.excitation

    @property
    def thickness(self) -> float:
        return jnp.maximum(self.Tc, 0.0) * jnp.abs(self.excitation)

    def phase_shift(self, xy: jnp.ndarray, voltage: float) -> float:
        x, y = xy[..., 0] - self.x0, xy[..., 1] - self.y0
        rho2 = x * x + y * y
        return -0.5 * rho2 / self.focal_length(voltage)

    def _effective_stigmator_strengths(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        min_strength = -1.0 + jnp.abs(self.stigmator_eps)
        sx = jnp.clip(jnp.asarray(self.stigmator_strength_x), min_strength, jnp.inf)
        sy = jnp.clip(jnp.asarray(self.stigmator_strength_y), min_strength, jnp.inf)
        return sx, sy

    def _stigmator_is_active(self) -> jnp.ndarray:
        sx, sy = self._effective_stigmator_strengths()
        eps = jnp.asarray(self.stigmator_eps)
        return jnp.logical_or(jnp.abs(sx) > eps, jnp.abs(sy) > eps)

    def _stigmator_focal_lengths(self, voltage: float) -> tuple[jnp.ndarray, jnp.ndarray]:
        f = self.focal_length(voltage)
        sx, sy = self._effective_stigmator_strengths()
        return f / (1.0 + sx), f / (1.0 + sy)

    def _apply_thin_stigmator(self, ray: Ray | GaussianBeam, fx, fy):
        stig = Stigmator(
            z=self.z,
            focal_length_x=fx,
            focal_length_y=fy,
            x0=self.x0,
            y0=self.y0,
        )
        return stig(ray)

    def _apply_thin_lens_ray(self, ray: Ray, focal_length: float) -> Ray:
        x, y, dx, dy = ray.x - self.x0 * ray._one, ray.y - self.y0 * ray._one, ray.dx, ray.dy

        new_dx = -x / focal_length + dx
        new_dy = -y / focal_length + dy
        pathlength = ray.pathlength - (x**2 + y**2) / (2.0 * focal_length)

        return ray.derive(
            dx=new_dx,
            dy=new_dy,
            pathlength=pathlength,
        )

    def _apply_rotation_ray(self, ray: Ray, angle: float) -> Ray:
        x0, y0 = self.x0 * ray._one, self.y0 * ray._one      # the rotation is about the lens's own axis
        x, y, dx, dy = ray.x - x0, ray.y - y0, ray.dx, ray.dy
        cos_a = jnp.cos(angle)
        sin_a = jnp.sin(angle)

        rot_x = x0 + cos_a * x - sin_a * y
        rot_y = y0 + sin_a * x + cos_a * y
        rot_dx = cos_a * dx - sin_a * dy
        rot_dy = sin_a * dx + cos_a * dy

        return ray.derive(
            x=rot_x,
            y=rot_y,
            dx=rot_dx,
            dy=rot_dy,
        )

    def _focus(self, ray, thin_lens, propagate):
        """Apply one thin kick, or two half-strength kicks around a body drift."""
        focal_length = self.focal_length(ray.voltage)
        fx, fy = self._stigmator_focal_lengths(ray.voltage)
        thickness = self.thickness

        def kick(beam, focal_scale):
            return lax.cond(
                self._stigmator_is_active(),
                lambda b: self._apply_thin_stigmator(b, focal_scale * fx, focal_scale * fy),
                lambda b: thin_lens(b, focal_scale * focal_length),
                beam,
            )

        def through_body(_):
            out = kick(ray, 2.0)
            out = propagate(out, thickness)
            return kick(out, 2.0)

        return lax.cond(thickness > 0.0, through_body, lambda _: kick(ray, 1.0), None)

    def _call_ray(self, ray: Ray) -> Ray:
        from ..propagator import FreeSpaceParaxial

        out = self._focus(ray, self._apply_thin_lens_ray, FreeSpaceParaxial())
        return self._apply_rotation_ray(out, self.rotation_angle(ray.voltage))

    def _focus_ray_without_choices(self, ray):
        """Focus a ray as ``_focus`` does, without ``lax.cond``.

        ``jax.experimental.jet`` has no rule for ``lax.cond``. A stigmator at rest is a
        stigmator with equal focal lengths in x and y. A lens without thickness is two kicks
        of half strength around a drift of length zero.
        """
        from ..propagator import FreeSpaceParaxial

        focal_length = self.focal_length(ray.voltage)
        fx, fy = self._stigmator_focal_lengths(ray.voltage)
        stigmator_is_active = self._stigmator_is_active()
        fx = jnp.where(stigmator_is_active, fx, focal_length)
        fy = jnp.where(stigmator_is_active, fy, focal_length)

        half_kicked = self._apply_thin_stigmator(ray, 2.0 * fx, 2.0 * fy)
        after_body = FreeSpaceParaxial()(half_kicked, self.thickness)
        return self._apply_thin_stigmator(after_body, 2.0 * fx, 2.0 * fy)

    def _call_series(self, series):
        angle = self.rotation_angle(series.voltage)
        cos_a, sin_a = jnp.cos(angle), jnp.sin(angle)

        def focus_about_the_lens_axis(ray):
            # The frame of the series ray turns by the image rotation after this step. The
            # axis of the lens is written in the turned frame, so it stays where it is.
            focused = self._focus_ray_without_choices(ray)
            return focused.derive(
                x=focused.x - self.x0 + cos_a * self.x0 + sin_a * self.y0,
                y=focused.y - self.y0 - sin_a * self.x0 + cos_a * self.y0,
            )

        return series.through_in_laboratory(focus_about_the_lens_axis).with_frame_turned(angle)

    def _apply_thin_lens_gaussian(self, ray, focal_length):
        return Lens(
            z=self.z, focal_length=focal_length, x0=self.x0, y0=self.y0
        )(ray)

    def _call_gaussian(self, ray: GaussianBeam) -> GaussianBeam:
        out = self._focus(ray, self._apply_thin_lens_gaussian, FreeSpacePropagator())

        angle = self.rotation_angle(ray.voltage)
        cos_a = jnp.cos(angle)
        sin_a = jnp.sin(angle)
        R = jnp.stack(
            (
                jnp.stack((cos_a, -sin_a), axis=-1),
                jnp.stack((sin_a, cos_a), axis=-1),
            ),
            axis=-2,
        ).astype(jnp.float64)

        centre = jnp.stack((jnp.asarray(self.x0, float), jnp.asarray(self.y0, float)), axis=-1)
        r_xy_rot = centre + _matvec(R, out.r_xy - centre)    # about the lens's own axis
        d_xy_rot = _matvec(R, out.d_xy)
        Q_rot = _rotate_quadratic_form(R, out.Q_inv)

        return out.derive(
            x=r_xy_rot[..., 0],
            y=r_xy_rot[..., 1],
            dx=d_xy_rot[..., 0],
            dy=d_xy_rot[..., 1],
            Q_inv=Q_rot,
        )


#: The constant of Lenz's tanh model of a pole-piece field. Each pole edge has a width of about
#: bore_radius / LENZ_WIDTH. This value is in the model as the NEOARM work used it. Its literature
#: source is not yet checked.
LENZ_WIDTH = 1.318
#: Fourth-order Runge-Kutta steps across a pole-piece field. At 3 rad of rotation the error of the
#: transfer matrix is about 1e-6.
POLE_PIECE_STEPS = 200


@jdc.pytree_dataclass
class PolePieceLens(Component):
    """A magnetic lens with the field of two iron pole pieces (Lenz's model).

    The axial field of a gap ``S`` between two bores of radius ``R`` is

    .. math::

        B(z) = \\frac{\\mu_0 NI}{2S}\\left[\\tanh\\frac{1.318\\,(z + S/2)}{R}
               - \\tanh\\frac{1.318\\,(z - S/2)}{R}\\right].

    Its integral along the axis is exactly :math:`\\mu_0 NI` (Ampere's law), so the image
    rotation is ``Rc * NI``, as for :class:`ElectromagneticLens`. The gap and the bore set
    how strongly the lens focuses, so the lens needs no strength constant. The lens is not
    thin. A strong lens can focus less than a thin lens with the same field, and its
    principal planes move.

    The component acts at its centre plane ``z``. It maps the straight-line asymptotes of a
    ray before the field to those after it, from a fourth-order Runge-Kutta integration of
    the paraxial ray equation. Rays outside the field are exact. Inside the field they are
    the asymptotes, as for :class:`ThickLens`. The lens accepts rays only.

    Parameters
    ----------
    z : float
        Centre of the gap, in the beam length unit.
    turns : float
        Number of turns of the coil.
    current : float
        Coil current in amperes. ``turns * current`` is the excitation in ampere-turns.
    gap : float
        Distance between the pole faces, in the beam length unit.
    bore_radius : float
        Radius of the bores, in the beam length unit.
    x0, y0 : float
        Axis of the lens, in the beam length unit. A lens off the optical axis focuses and
        rotates about its own axis.
    """

    z: float
    turns: float
    current: float
    gap: float
    bore_radius: float
    x0: float = 0.0
    y0: float = 0.0

    @property
    def excitation(self) -> float:
        """The excitation NI in ampere-turns."""
        return self.turns * self.current

    def rotation_angle(self, voltage: float) -> float:
        """Image rotation in radians: ``Rc * NI``."""
        return compute_Rc_from_voltage(voltage) * self.excitation

    def field_shape(self, z: jnp.ndarray) -> jnp.ndarray:
        """Return B(z) / (mu0 NI) at distance ``z`` from the centre, per beam length unit.

        The shape integrates to 1 along the axis.
        """
        S, R = self.gap, self.bore_radius
        return (jnp.tanh(LENZ_WIDTH * (z + S / 2) / R)
                - jnp.tanh(LENZ_WIDTH * (z - S / 2) / R)) / (2 * S)

    def transfer_matrix(self, voltage: float) -> jnp.ndarray:
        """The 2x2 matrix from centre plane to centre plane, in the rotating frame.

        It acts on (r, r') and holds the focusing alone. Entries broadcast over ``voltage``.
        The ``[1, 0]`` entry is ``-1 / f``.
        """
        # One compiled integration: run op by op it took about 0.18 s a call (2026-11-22).
        return _pole_piece_transfer(jnp.asarray(self.rotation_angle(voltage)), self.gap,
                                    self.bore_radius, POLE_PIECE_STEPS)

    def principal_planes(self, voltage: float) -> tuple[jnp.ndarray, jnp.ndarray]:
        """The positions along the axis of the two principal planes, in the beam length unit.

        A ray that follows its straight line in to the first plane leaves the second plane at the
        same distance from the lens's axis, along its straight line out. So the lens acts as a
        thin lens split across the two planes. For a strong lens the second plane can lie before
        the first. With the matrix ``[[A, B], [C, D]]`` of :meth:`transfer_matrix`, the planes
        lie at ``z + (D - 1) / C`` and ``z + (1 - A) / C``. At zero excitation ``C`` is zero, and
        both planes are the centre plane.
        """
        m = self.transfer_matrix(voltage)
        a, c, d = m[0, 0], m[1, 0], m[1, 1]
        no_power = c == 0
        safe_c = jnp.where(no_power, 1.0, c)
        return (jnp.where(no_power, self.z, self.z + (d - 1) / safe_c),
                jnp.where(no_power, self.z, self.z + (1 - a) / safe_c))

    def _focus_ray(self, ray: Ray) -> Ray:
        """Return the ray after the focusing alone, with its position measured from the lens's axis."""
        m = self.transfer_matrix(ray.voltage)
        x, y = ray.x - self.x0 * ray._one, ray.y - self.y0 * ray._one
        dx, dy = ray.dx, ray.dy
        fx, fy = m[0, 0] * x + m[0, 1] * dx, m[0, 0] * y + m[0, 1] * dy
        fdx, fdy = m[1, 0] * x + m[1, 1] * dx, m[1, 0] * y + m[1, 1] * dy
        # The excess optical path of a linear map is half the change of r . r'.
        pathlength = ray.pathlength + 0.5 * (fx * fdx + fy * fdy - x * dx - y * dy)
        return ray.derive(x=fx, y=fy, dx=fdx, dy=fdy, pathlength=pathlength)

    def _call_ray(self, ray: Ray) -> Ray:
        focused = self._focus_ray(ray)
        angle = self.rotation_angle(ray.voltage)
        cos_a, sin_a = jnp.cos(angle), jnp.sin(angle)
        return focused.derive(
            x=self.x0 * ray._one + cos_a * focused.x - sin_a * focused.y,
            y=self.y0 * ray._one + sin_a * focused.x + cos_a * focused.y,
            dx=cos_a * focused.dx - sin_a * focused.dy,
            dy=sin_a * focused.dx + cos_a * focused.dy,
        )

    def _call_series(self, series):
        angle = self.rotation_angle(series.voltage)
        cos_a, sin_a = jnp.cos(angle), jnp.sin(angle)

        def focus_about_the_lens_axis(ray):
            # The frame of the series ray turns by the image rotation after this step. The
            # axis of the lens is written in the turned frame, so it stays where it is.
            focused = self._focus_ray(ray)
            return focused.derive(
                x=focused.x + cos_a * self.x0 + sin_a * self.y0,
                y=focused.y - sin_a * self.x0 + cos_a * self.y0,
            )

        return series.through_in_laboratory(focus_about_the_lens_axis).with_frame_turned(angle)

    def _call_gaussian(self, ray: GaussianBeam):
        """The same linear map for Gaussian beamlets, about the lens's centre.

        The centre, slope and path of each beamlet follow the ray map (``_call_ray``). Its
        curvature follows the ABCD law ``Q' = (C + D Q)(A + B Q)^-1``. The blocks are those of
        the radial transfer, followed by the Larmor rotation. The method carries the decay matrix
        by congruence, as :class:`HardEdgeSolenoid` does, so that it stays positive. The amplitude
        takes the coherent factor ``1 / sqrt(det(A + B Q))``. The bundle has one voltage, the
        voltage of the first beamlet.
        """
        voltage = jnp.ravel(jnp.asarray(ray.voltage, dtype=jnp.float64))[0]
        m = self.transfer_matrix(voltage)
        angle = self.rotation_angle(voltage)
        cos_a, sin_a = jnp.cos(angle), jnp.sin(angle)
        rotation = jnp.array([[cos_a, -sin_a], [sin_a, cos_a]])
        A, B = rotation * m[0, 0], rotation * m[0, 1]
        C, D = rotation * m[1, 0], rotation * m[1, 1]
        centred = ray.derive(x=ray.x - self.x0 * ray._one, y=ray.y - self.y0 * ray._one)
        out = ABCDTransfer(A=A, B=B, C=C, D=D, z=self.z)(centred)
        transport = A + _matmat(B, ray.Q_inv)
        inverse = jnp.linalg.solve(transport, jnp.broadcast_to(
            jnp.eye(2, dtype=transport.dtype), transport.shape))
        decay = jnp.real(jnp.swapaxes(inverse.conj(), -1, -2) @ jnp.imag(ray.Q_inv) @ inverse)
        curvature = jnp.real(out.Q_inv) + 1j * decay
        # The rotation has determinant one, so the coherent factor is that of the radial map.
        determinant = jnp.linalg.det(m[0, 0] * jnp.eye(2) + m[0, 1] * ray.Q_inv)
        root = jnp.sqrt(determinant)
        root = jnp.where(jnp.imag(determinant) < 0., -root, root)
        chief = self._call_ray(ray)
        return chief.derive(
            Q_inv=0.5 * (curvature + jnp.swapaxes(curvature, -1, -2)),
            amplitude=ray.amplitude / root,
        )


@partial(jax.jit, static_argnames=("steps",))
def _pole_piece_transfer(larmor, gap, bore_radius, steps):
    """The 2x2 transfer of :class:`PolePieceLens`, centre plane to centre plane, rotating frame."""
    half_width = gap / 2 + 6 * bore_radius / LENZ_WIDTH   # tanh(6) = 1 - 1.2e-5
    h = 2 * half_width / steps

    def field_shape(z):
        return (jnp.tanh(LENZ_WIDTH * (z + gap / 2) / bore_radius)
                - jnp.tanh(LENZ_WIDTH * (z - gap / 2) / bore_radius)) / (2 * gap)

    def slope(z, m):
        r, dr = m
        return jnp.stack([dr, -(larmor * field_shape(z)) ** 2 * r])

    def rk4(m, i):
        z = -half_width + i * h
        k1 = slope(z, m)
        k2 = slope(z + h / 2, m + h / 2 * k1)
        k3 = slope(z + h / 2, m + h / 2 * k2)
        k4 = slope(z + h, m + h * k3)
        return m + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    one, zero = jnp.ones_like(larmor), jnp.zeros_like(larmor)
    start = jnp.stack([jnp.stack([one, zero]), jnp.stack([zero, one])], axis=1)   # (r, r') x two rays
    m, _ = lax.scan(rk4, start, jnp.arange(steps))
    back = jnp.array([[1.0, -half_width], [0.0, 1.0]])           # from the field's ends to the centre
    return jnp.einsum("ij,jk...,kl->il...", back, m, back)


@jdc.pytree_dataclass
class GlaserLens(Component):
    """A magnetic lens with Glaser's bell-shaped field.

    The axial field has a half-width ``a`` at half its peak:

    .. math::

        B(z) = \\frac{\\mu_0 NI}{\\pi a}\\,\\frac{1}{1 + (z/a)^2}.

    Its integral along the axis is exactly :math:`\\mu_0 NI` (Ampere's law), so the image
    rotation is ``Rc * NI``, as for :class:`ElectromagneticLens` and :class:`PolePieceLens`.

    The paraxial ray equation of this field has an exact solution (Glaser 1941). With the
    rotation angle :math:`\\theta` and :math:`\\omega = \\sqrt{1 + s\\,\\theta^2 / \\pi^2}`, the
    map of the straight-line asymptotes from centre plane to centre plane is

    .. math::

        \\begin{pmatrix} -\\cos\\pi\\omega & -a\\,\\omega\\sin\\pi\\omega \\\\
        \\sin\\pi\\omega / (a\\,\\omega) & -\\cos\\pi\\omega \\end{pmatrix}.

    The map is exact at any excitation. The lens is not thin, and its principal planes move with
    the excitation. No integration is needed, so the lens is fast.

    ``focusing`` is the factor :math:`s`. The value 1 is Glaser's bell. Another value keeps the
    rotation and scales the focusing strength. It stands for a field whose shape differs from
    the bell. In the field of iron pole pieces, for example, the focusing and the rotation have
    another ratio. Fits to :class:`PolePieceLens` fields give factors above 1.

    The component acts at its centre plane ``z``. Inside the field, rays are the asymptotes,
    as for :class:`PolePieceLens`. The lens accepts rays and Gaussian beams.

    Parameters
    ----------
    z : float
        Centre of the field, in the beam length unit.
    turns : float
        Number of turns of the coil.
    current : float
        Coil current in amperes. ``turns * current`` is the excitation in ampere-turns.
    half_width : float
        Half-width ``a`` of the field at half its peak, in the beam length unit.
    focusing : float
        Factor ``s`` on the focusing strength. It has no unit. The default 1 is Glaser's bell.
    x0, y0 : float
        Axis of the lens, in the beam length unit. A lens off the optical axis focuses and
        rotates about its own axis.
    """

    z: float
    turns: float
    current: float
    half_width: float
    focusing: float = 1.0
    x0: float = 0.0
    y0: float = 0.0

    @property
    def excitation(self) -> float:
        """The excitation NI in ampere-turns."""
        return self.turns * self.current

    def rotation_angle(self, voltage: float) -> float:
        """Image rotation in radians: ``Rc * NI``."""
        return compute_Rc_from_voltage(voltage) * self.excitation

    def field_shape(self, z: jnp.ndarray) -> jnp.ndarray:
        """Return B(z) / (mu0 NI) at distance ``z`` from the centre, per beam length unit.

        The shape integrates to 1 along the axis.
        """
        return 1 / (jnp.pi * self.half_width * (1 + (z / self.half_width) ** 2))

    def transfer_matrix(self, voltage: float) -> jnp.ndarray:
        """The 2x2 matrix from centre plane to centre plane, in the rotating frame.

        It acts on (r, r') and holds the focusing alone. Entries broadcast over ``voltage``.
        The ``[1, 0]`` entry is ``-1 / f``.
        """
        rotation = jnp.asarray(self.rotation_angle(voltage))
        omega = jnp.sqrt(1 + self.focusing * rotation**2 / jnp.pi**2)
        cos, sin = jnp.cos(jnp.pi * omega), jnp.sin(jnp.pi * omega)
        reach = self.half_width * omega
        return jnp.stack([jnp.stack([-cos, -reach * sin]), jnp.stack([sin / reach, -cos])])

    # The ray map, the Gaussian-beam map and the principal planes need only transfer_matrix,
    # rotation_angle and the axis of the lens, so they are those of PolePieceLens.
    _focus_ray = PolePieceLens._focus_ray
    _call_ray = PolePieceLens._call_ray
    _call_series = PolePieceLens._call_series
    _call_gaussian = PolePieceLens._call_gaussian
    principal_planes = PolePieceLens.principal_planes


@jdc.pytree_dataclass
class AxialFieldLens(Component):
    """Magnetic lenses given by their field on the axis, sampled at equal steps.

    The field may be any sum of lenses, with overlapping or cut-off fields, as a measured or
    computed field is. The component spans the column from ``z`` to ``z + length``. It maps a ray
    at its entrance to the ray at its exit, from a fourth-order Runge-Kutta integration of the
    paraxial ray equation in the rotating (Larmor) frame. Each step spans two samples, so the
    integration needs no interpolation. The image rotation is the integral of the field times
    ``Rc / mu0``, so it has the sign of :class:`GlaserLens` for a positive field.

    The entrance and the exit may lie inside the field, for example at a specimen inside the
    objective lens. There the slopes in and out are the canonical slopes: the slopes in the
    rotating frame, turned into the laboratory frame. Outside the field they are the directions of
    flight. A phase gradient of a specimen changes the canonical slope. The lens accepts rays and
    series rays. A Gaussian beam can pass more than one crossover in a long field, so the lens does
    not accept it.

    Parameters
    ----------
    z : float
        Position of the first sample and of the entrance, in metres.
    field : jnp.ndarray
        Axial field in tesla at ``z``, ``z + spacing``, ``z + 2 spacing`` and so on. The number of
        samples is odd and at least three.
    spacing : float
        Distance between samples, in metres. It must resolve the narrowest lens.
    x0, y0 : float
        Axis of the field, in metres. A field off the optical axis focuses and rotates about its
        own axis.
    """

    z: float
    field: jnp.ndarray
    spacing: float
    x0: float = 0.0
    y0: float = 0.0

    @property
    def length(self) -> float:
        """Distance from the entrance to the exit, in metres."""
        return self.spacing * (jnp.shape(self.field)[0] - 1)

    def rotation_angle(self, voltage: float) -> float:
        """Image rotation in radians from entrance to exit, by Simpson's rule on the samples."""
        b = jnp.asarray(self.field)
        integral = self.spacing / 3 * jnp.sum(b[:-2:2] + 4 * b[1:-1:2] + b[2::2])
        return compute_Rc_from_voltage(voltage) / VACUUM_PERMEABILITY * integral

    def transfer_matrix(self, voltage: float) -> jnp.ndarray:
        """The 2x2 matrix from entrance to exit, in the rotating frame.

        It acts on (r, r') and holds the focusing alone. Entries broadcast over ``voltage``.
        """
        samples = jnp.shape(self.field)[0]
        if samples < 3 or samples % 2 == 0:
            raise ValueError(
                f"AxialFieldLens needs an odd number of samples, at least 3, not {samples}."
            )
        larmor_per_tesla = jnp.asarray(compute_Rc_from_voltage(voltage)) / VACUUM_PERMEABILITY
        return _axial_field_transfer(larmor_per_tesla, jnp.asarray(self.field), self.spacing)

    def _focus_ray(self, ray: Ray) -> Ray:
        """Return the ray at the exit after the focusing alone, about the field's axis."""
        return PolePieceLens._focus_ray(self, ray).derive(z=ray.z + self.length)

    # The ray and series maps need only _focus_ray, rotation_angle and the axis of the field.
    _call_ray = PolePieceLens._call_ray
    _call_series = PolePieceLens._call_series

    def _call_gaussian(self, ray: GaussianBeam) -> GaussianBeam:
        raise NotImplementedError(
            "AxialFieldLens follows rays only. Its coherent factor would need the Gouy phase of "
            "every crossover in the field."
        )


@jax.jit
def _axial_field_transfer(larmor_per_tesla, field, spacing):
    """The 2x2 transfer of :class:`AxialFieldLens`, entrance to exit, rotating frame."""
    step = 2 * spacing

    def slope(b, m):
        r, dr = m
        return jnp.stack([dr, -(larmor_per_tesla * b) ** 2 * r])

    def rk4(m, b):
        start, middle, end = b
        k1 = slope(start, m)
        k2 = slope(middle, m + step / 2 * k1)
        k3 = slope(middle, m + step / 2 * k2)
        k4 = slope(end, m + step * k3)
        return m + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    one, zero = jnp.ones_like(larmor_per_tesla), jnp.zeros_like(larmor_per_tesla)
    start = jnp.stack([jnp.stack([one, zero]), jnp.stack([zero, one])], axis=1)
    triples = jnp.stack([field[:-2:2], field[1:-1:2], field[2::2]], axis=1)
    m, _ = lax.scan(rk4, start, triples)
    return m


@jdc.pytree_dataclass(kw_only=True)
class FourierTransform:
    """Explicit drift(f) → lens(f) → drift(f) for rays or Gaussians."""

    f: float | jnp.ndarray
    x0: float = 0.0
    y0: float = 0.0

    def __call__(self, ray: Ray) -> Ray:
        family = getattr(ray, "ray_family", "ray")

        if family == "series":
            return ray.through_in_laboratory(self)
        if family == "gaussian":
            fs = FreeSpacePropagator()
        else:
            from ..propagator import FreeSpaceParaxial

            fs = FreeSpaceParaxial()

        ray = fs(ray, self.f)
        lens = Lens(z=ray.z, focal_length=self.f, x0=self.x0, y0=self.y0)
        ray = lens(ray)
        ray = fs(ray, self.f)
        return ray
