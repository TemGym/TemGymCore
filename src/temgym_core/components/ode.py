"""Components whose rays obey a differential equation along the axis."""

import jax
import jax.numpy as jnp
from jax.experimental.jet import jet

from ..ray import Ray
from ..series import SeriesRay
from ._base import Component


class ODEComponent(Component):
    """A component of finite length that integrates each ray along z with diffrax.

    A subclass is a ``jdc.pytree_dataclass`` with the fields ``z`` (entrance, metres) and
    ``length`` (metres), and with the method ``rate(z_along, state)``. ``state`` is the array
    (x, y, dx, dy, pathlength) of one ray, with ``dx`` and ``dy`` the transverse momenta,
    and ``rate`` returns its derivative with respect to z. The pathlength is the excess
    optical path, as in :class:`temgym_core.ray.Ray`. ``rate`` is written in laboratory
    coordinates.

    Notes
    -----
    A :class:`~temgym_core.series.SeriesRay` is integrated together with its derivatives.
    Each derivative is then under the step control of the solver. Differentiating the
    solution of an adaptive solver gives wrong derivatives for a ray on the axis: that ray
    is zero everywhere, the solver sees no error, and it takes steps that are too long for
    the derivatives.

    Requires ``diffrax`` (``pip install temgym-core[ode]``).
    """

    relative_tolerance: float = 1e-12
    absolute_tolerance: float = 1e-14
    max_steps: int = 4096

    def rate(self, z_along, state):
        """Return d/dz of (x, y, dx, dy, pathlength) for one ray at ``z_along`` (metres)."""
        raise NotImplementedError(f"{type(self).__name__} must define rate(z_along, state).")

    def _solve(self, rate, start):
        import diffrax

        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(lambda z_along, state, _: rate(z_along, state)),
            diffrax.Dopri8(),
            t0=self.z,
            t1=self.z + self.length,
            dt0=None,
            y0=start,
            stepsize_controller=diffrax.PIDController(
                rtol=self.relative_tolerance, atol=self.absolute_tolerance
            ),
            max_steps=self.max_steps,
        )
        return solution.ys[0]

    def _call_ray(self, ray: Ray) -> Ray:
        start = jnp.stack([
            jnp.asarray(value, dtype=jnp.float64)
            for value in (ray.x, ray.y, ray.dx, ray.dy, ray.pathlength)
        ])
        x, y, dx, dy, pathlength = self._solve(self.rate, start)
        return ray.derive(
            x=x, y=y, dx=dx, dy=dy, pathlength=pathlength, z=ray.z + self.length
        )

    def _call_series(self, series: SeriesRay) -> SeriesRay:
        def rate_of_terms(z_along, terms):
            value, derivatives = jet(
                lambda state: self.rate(z_along, state), (terms[0],), (tuple(terms[1:]),)
            )
            return jnp.stack((value, *derivatives))

        in_laboratory = series.turned(series.frame_angle)
        end = self._solve(rate_of_terms, in_laboratory.terms())
        return series.with_terms(end, series.z + self.length).turned(-series.frame_angle)


class RefractiveIndexLens(ODEComponent):
    """A lens given by a refractive index n(x, y, z), with the full equations of motion.

    A subclass is a ``jdc.pytree_dataclass`` with the fields ``z`` and ``length`` (metres)
    and with the method ``index_squared(x, y, z_along)``. For an electrostatic lens the
    square of the index is the potential that accelerates the electron, relativistically
    corrected, divided by its value at the entrance. The index must be 1 on the axis at the
    entrance and at the exit.

    Notes
    -----
    The rays obey Hamilton's equations for H = -sqrt(n**2 - p**2), where p is the transverse
    momentum (``dx``, ``dy``). With w = sqrt(n**2 - p**2)::

        x' = p_x / w,    p_x' = d(n**2)/dx / (2 w),    pathlength' = n**2 / w - n_axis

    and the same for y. This is Fermat's principle without a small-angle approximation.
    It agrees with the paraxial wave equation to first order: focal length and image plane
    are the same. The two differ in the aberrations.

    Use :class:`temgym_core.propagator.FreeSpaceExact` between components, or the pathlength
    does not belong to the positions beyond second order. A lens with a magnetic field needs
    a vector potential and is not covered.
    """

    def index_squared(self, x, y, z_along):
        """Return the square of the refractive index at (x, y) and ``z_along``, in metres."""
        raise NotImplementedError(
            f"{type(self).__name__} must define index_squared(x, y, z_along)."
        )

    def rate(self, z_along, state):
        """Return d/dz of (x, y, dx, dy, pathlength) from Hamilton's equations."""
        x, y, px, py, _ = state
        index_squared = self.index_squared(x, y, z_along)
        by_x, by_y = jax.grad(self.index_squared, argnums=(0, 1))(x, y, z_along)
        w = jnp.sqrt(index_squared - px * px - py * py)
        pathlength_rate = index_squared / w - jnp.sqrt(self.index_squared(0.0, 0.0, z_along))
        return jnp.stack([px / w, py / w, by_x / (2 * w), by_y / (2 * w), pathlength_rate])
