"""The ray map of a column as polynomials, made from series rays."""

from itertools import product
from math import comb, factorial

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np

from .run import run_to_end
from .series import SeriesRay

DIRECTIONS_PER_COEFFICIENT = 2
DIRECTION_SEED = 0


@jdc.pytree_dataclass
class RayMap:
    """How a column maps the start values of a ray to its end values, as polynomials.

    Parameters
    ----------
    coefficients : jnp.ndarray, shape (terms, 5)
        Coefficients of x, y (metres), dx, dy (transverse momenta) and pathlength (metres) at
        the end of the column, for the monomials ``exponents`` in the scaled start values
        (x, y) / ``object_half_width`` and (dx, dy) / ``half_angle``. The first monomial is the
        constant, which is the end of the axis ray.
    exponents : numpy.ndarray, shape (terms, 4)
        Powers of the four scaled start values in each monomial.
    object_half_width : float
        Half the width of the object that the map was made for, metres.
    half_angle : float
        Largest angle between a start ray and the axis that the map was made for, radians.
    voltage : float
        Accelerating voltage in volts.
    frame_angle : float
        Image rotation of the column in radians. The end values are in coordinates that are
        turned by this angle against the laboratory, so a round column never mixes x and y.

    Notes
    -----
    Positions and momenta are correct to ``order``. The pathlength is correct to
    ``order + 1``, which a wave calculation needs.
    """

    coefficients: jnp.ndarray
    exponents: jdc.Static[tuple]
    object_half_width: float
    half_angle: float
    voltage: float
    frame_angle: float = 0.0

    def __call__(self, start):
        """Return (x, y, dx, dy, pathlength) at the end for start values (x, y, dx, dy)."""
        exponents = np.array(self.exponents)
        scales = jnp.array(
            [self.object_half_width, self.object_half_width, self.half_angle, self.half_angle]
        )
        scaled = jnp.asarray(start) / scales
        powers = jnp.stack([scaled**n for n in range(exponents.max() + 1)])
        monomials = jnp.prod(powers[exponents, jnp.arange(4)[None, :]], axis=1)
        return monomials @ self.coefficients

    @property
    def matrix(self):
        """Return d(x, y, dx, dy at the end)/d(x, y, dx, dy at the start) on the axis."""
        exponents = np.array(self.exponents)
        scales = jnp.array(
            [self.object_half_width, self.object_half_width, self.half_angle, self.half_angle]
        )
        first_degree = [int(np.flatnonzero((exponents == unit).all(axis=1))[0])
                        for unit in np.eye(4, dtype=int)]
        return self.coefficients[jnp.array(first_degree), :4].T / scales[None, :]


def ray_map(components, *, object_half_width, half_angle, order=5, source_z=0.0, voltage=200e3,
            propagator=None):
    """Expand a column about its axis ray into polynomials of the start values.

    Parameters
    ----------
    components : sequence of Component
        The column, ordered along z.
    object_half_width : float
        Half the width of the object or field of view at the start plane, metres. For a
        200 nm field of view give 100e-9.
    half_angle : float
        Largest angle between a start ray and the axis, radians: the half angle of the
        aperture, or the largest scattering angle of interest. For 10 mrad give 10e-3.
    order : int, default 5
        Order of the ray aberrations to keep.
    source_z : float, default 0.0
        Axial position where the rays start, metres.
    voltage : float, default 200e3
        Accelerating voltage in volts.
    propagator : BasePropagator, optional
        Free-space propagation of a single Ray between components. The default is
        :class:`~temgym_core.propagator.FreeSpaceParaxial`. Use
        :class:`~temgym_core.propagator.FreeSpaceExact` with a component that follows the
        full equations of motion.

    Returns
    -------
    ray_map : RayMap
        Polynomials for position, momentum and pathlength at the end of the column.

    Notes
    -----
    The two sizes tell the fit which start values belong together, so that a term which
    matters over the object and aperture is not lost beside a term which does not. Rough
    values are enough. Only their ratio counts, and a ratio wrong by a factor of 100 changed
    the test column by less than 1e-9. An object given 1000 times too small lost accuracy.

    One :class:`~temgym_core.series.SeriesRay` runs through the column for each of a set
    of directions in the four start values. A series ray gives the derivatives along its
    direction. A linear fit turns the derivatives along all directions into the
    coefficients of every monomial.
    """
    series_order = order + 1
    scales = jnp.array([object_half_width, object_half_width, half_angle, half_angle])
    directions = np.random.default_rng(DIRECTION_SEED).normal(
        size=(DIRECTIONS_PER_COEFFICIENT * comb(series_order + 3, 3), 4)
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def derivatives_along(direction):
        series = SeriesRay.along(direction * scales, series_order, z=source_z, voltage=voltage)
        at_end = run_to_end(series, components, propagator=propagator)
        return at_end.terms(), at_end.frame_angle

    terms, frame_angles = jax.vmap(derivatives_along)(jnp.array(directions))
    axis_ray_end, derivatives = terms[0, 0], terms[:, 1:]

    exponents, coefficients = [np.zeros((1, 4), dtype=int)], [axis_ray_end[None, :]]
    for n in range(1, series_order + 1):
        of_degree = np.array([e for e in product(range(n + 1), repeat=4) if sum(e) == n])
        monomials = np.prod(directions[:, None, :] ** of_degree[None, :, :], axis=2)
        coefficients.append(jnp.array(np.linalg.pinv(monomials)) @ derivatives[:, n - 1, :]
                            / factorial(n))
        exponents.append(of_degree)
    return RayMap(
        coefficients=jnp.concatenate(coefficients),
        exponents=tuple(map(tuple, np.concatenate(exponents).tolist())),
        object_half_width=object_half_width,
        half_angle=half_angle,
        voltage=voltage,
        frame_angle=jnp.asarray(frame_angles)[0],
    )
