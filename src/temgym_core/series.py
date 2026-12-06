"""A ray together with the terms of its Taylor series: the third kind of beam.

A :class:`SeriesRay` goes through the same components and the same runner as a
:class:`~temgym_core.ray.Ray` and a :class:`~temgym_core.gaussian.GaussianBeam`. It answers
how the column treats all rays near one ray, to a chosen order.
"""

import jax.numpy as jnp
import jax_dataclasses as jdc
from jax.experimental.jet import jet

from .propagator import BasePropagator, FreeSpaceParaxial
from .ray import Ray
from .tree_utils import HasParamsMixin


@jdc.pytree_dataclass
class SeriesRay(HasParamsMixin):
    """One ray and the derivatives of that ray along one direction of start values.

    Think of a family of rays that start at ``t * direction`` for a small number ``t``, where
    ``direction`` holds (x, y, dx, dy). Entry 0 of each field is the ray at ``t = 0``. Entry
    ``n`` is the ``n``-th derivative with respect to ``t``. The Taylor series of the family is
    the sum of ``entry[n] * t**n / n!``.

    Parameters
    ----------
    x, y : jnp.ndarray, shape (order + 1,)
        Position in metres and its derivatives.
    dx, dy : jnp.ndarray, shape (order + 1,)
        Transverse momentum (see :class:`temgym_core.ray.Ray`) and its derivatives.
    pathlength : jnp.ndarray, shape (order + 1,)
        Excess optical path in metres and its derivatives. See :class:`temgym_core.ray.Ray`.
    z : float
        Axial position in metres. All rays of the family share it.
    voltage : float
        Accelerating voltage in volts.
    frame_angle : float
        Angle in radians by which the x and y axes of this ray are turned against the
        laboratory. A magnetic lens or a Rotator adds its image rotation to this angle and
        leaves x, y, dx and dy as they are.

    Notes
    -----
    A thin component needs no code for a series ray: the base class applies
    ``jax.experimental.jet`` to the ray code of the component. A component that solves an ODE
    integrates the derivatives together with the ray.

    A series ray lives in rotating coordinates. A round lens then never mixes x and y. A
    component that is fixed in the laboratory, such as a deflector or a lens off the axis,
    acts on the ray in laboratory coordinates: the base class turns the ray by
    ``frame_angle``, applies the component and turns the ray back. Use
    :meth:`in_laboratory_frame` to read laboratory coordinates.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> series = SeriesRay.along(jnp.array([1e-6, 0.0, 1e-3, 0.0]), order=3)
    >>> series.order
    3
    """

    x: jnp.ndarray
    y: jnp.ndarray
    dx: jnp.ndarray
    dy: jnp.ndarray
    pathlength: jnp.ndarray
    z: float
    voltage: float = 200e3
    frame_angle: float = 0.0

    @property
    def ray_family(self) -> str:
        """Return ``"series"``, the name by which components choose their code for this beam."""
        return "series"

    @property
    def order(self) -> int:
        """Return the highest derivative that this series ray carries."""
        return self.x.shape[0] - 1

    @classmethod
    def along(cls, direction, order, *, z=0.0, voltage=200e3):
        """Create the family of rays that start on the axis and vary along ``direction``.

        Parameters
        ----------
        direction : array-like, shape (4,)
            Change of (x, y, dx, dy) per unit of the family parameter: metres, metres, and
            two transverse momenta.
        order : int
            Highest derivative to carry.
        z : float, default 0.0
            Axial start position in metres.
        voltage : float, default 200e3
            Accelerating voltage in volts.

        Returns
        -------
        series : SeriesRay
            The axis ray with first derivative ``direction`` and no higher derivatives.
        """
        direction = jnp.asarray(direction, dtype=jnp.float64)
        fields = jnp.zeros((4, order + 1)).at[:, 1].set(direction)
        return cls(
            x=fields[0], y=fields[1], dx=fields[2], dy=fields[3],
            pathlength=jnp.zeros(order + 1), z=z, voltage=voltage,
        )

    @property
    def ray(self) -> Ray:
        """Return the ray of the family at parameter zero, without its derivatives."""
        return Ray(
            x=self.x[0], y=self.y[0], dx=self.dx[0], dy=self.dy[0],
            z=self.z, pathlength=self.pathlength[0], voltage=self.voltage,
        )

    def terms(self) -> jnp.ndarray:
        """Return (x, y, dx, dy, pathlength) as one array of shape (order + 1, 5)."""
        return jnp.stack([self.x, self.y, self.dx, self.dy, self.pathlength], axis=1)

    def with_terms(self, terms, z) -> "SeriesRay":
        """Return a series ray at ``z`` (metres) from an array of shape (order + 1, 5)."""
        return SeriesRay(
            x=terms[:, 0], y=terms[:, 1], dx=terms[:, 2], dy=terms[:, 3],
            pathlength=terms[:, 4], z=z, voltage=self.voltage, frame_angle=self.frame_angle,
        )

    def turned(self, angle) -> "SeriesRay":
        """Return this ray with positions and momenta turned by ``angle`` (radians) about z.

        The frame angle stays as it is.
        """
        cos, sin = jnp.cos(angle), jnp.sin(angle)
        return SeriesRay(
            x=cos * self.x - sin * self.y, y=sin * self.x + cos * self.y,
            dx=cos * self.dx - sin * self.dy, dy=sin * self.dx + cos * self.dy,
            pathlength=self.pathlength, z=self.z, voltage=self.voltage,
            frame_angle=self.frame_angle,
        )

    def with_frame_turned(self, angle) -> "SeriesRay":
        """Return this ray with ``angle`` (radians) added to its frame angle.

        Positions and momenta stay as they are. An image rotation does this to the ray.
        """
        return SeriesRay(
            x=self.x, y=self.y, dx=self.dx, dy=self.dy, pathlength=self.pathlength,
            z=self.z, voltage=self.voltage, frame_angle=self.frame_angle + angle,
        )

    def in_laboratory_frame(self) -> "SeriesRay":
        """Return this ray in laboratory coordinates, with frame angle zero."""
        turned = self.turned(self.frame_angle)
        return turned.with_frame_turned(-self.frame_angle)

    def through_in_laboratory(self, ray_step) -> "SeriesRay":
        """Apply a function from Ray to Ray that is written in laboratory coordinates.

        The ray is turned into the laboratory frame, the step is applied as in
        :meth:`through`, and the ray is turned back.
        """
        return self.turned(self.frame_angle).through(ray_step).turned(-self.frame_angle)

    def through(self, ray_step) -> "SeriesRay":
        """Apply a function from Ray to Ray to the ray and to all its derivatives.

        Parameters
        ----------
        ray_step : callable
            Maps a :class:`~temgym_core.ray.Ray` to a Ray, for example the ray code of a
            thin component or a drift.

        Returns
        -------
        series : SeriesRay
            The series ray after the step, from ``jax.experimental.jet``.
        """

        def step(state):
            out = ray_step(self._ray_of(state))
            return jnp.stack([
                jnp.asarray(value, dtype=jnp.float64).reshape(())
                for value in (out.x, out.y, out.dx, out.dy, out.pathlength)
            ])

        terms = self.terms()
        value, derivatives = jet(step, (terms[0],), (tuple(terms[1:]),))
        return self.with_terms(jnp.stack((value, *derivatives)), ray_step(self.ray).z)

    def _ray_of(self, state) -> Ray:
        return Ray(
            x=state[0], y=state[1], dx=state[2], dy=state[3],
            z=self.z, pathlength=state[4], voltage=self.voltage,
        )


class SeriesFreeSpace(BasePropagator):
    """Free space for a :class:`SeriesRay`: the drift of a Ray, applied to the series.

    Parameters
    ----------
    ray_propagator : BasePropagator, optional
        The propagator of a single Ray. The default is :class:`FreeSpaceParaxial`.
    """

    def __init__(self, ray_propagator=None):
        self.ray_propagator = FreeSpaceParaxial() if ray_propagator is None else ray_propagator

    def __call__(self, ray: SeriesRay, distance: float) -> SeriesRay:
        return ray.through(lambda single: self.ray_propagator(single, distance))
