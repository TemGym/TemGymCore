"""A SeriesRay runs through the runner and the components like a Ray or a GaussianBeam."""
import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import numpy as np
import pytest
from jax.experimental.jet import jet

from temgym_core.aberrations import KrivanekCoeffs
from temgym_core.components import (
    RegularPolygonAperture, SigmoidAperture,
    Deflector, ElectromagneticLens, GlaserLens, KrivanekLens, Lens, ODEComponent, Plane,
    PolePieceLens, RefractiveIndexLens, Rotator, RotatingLens,
)
from temgym_core.propagator import FreeSpaceExact
from temgym_core.ray import Ray
from temgym_core.ray_map import ray_map
from temgym_core.run import column_matrix, run_to_end
from temgym_core.series import SeriesRay

OBJECT_HALF_WIDTH = 2e-6
HALF_ANGLE = 5e-3
ORDER = 6
DIRECTION = np.array([0.7 * OBJECT_HALF_WIDTH, -0.3 * OBJECT_HALF_WIDTH, 0.4 * HALF_ANGLE, 0.9 * HALF_ANGLE])


def aberrated_column():
    coeffs = KrivanekCoeffs(C12=3e-7, phi12=0.4, C21=2e-5, phi21=1.1, C30=1e-3, C50=0.2)
    return [
        Lens(z=0.01, focal_length=0.02),
        Rotator(z=0.02, angle=25.0),
        Deflector(z=0.03, def_x=1e-4, def_y=-2e-4),
        KrivanekLens(z=0.05, focal_length=0.015, coeffs=coeffs),
        Plane(z=0.09),
    ]


def end_values(ray):
    return jnp.stack([ray.x, ray.y, ray.dx, ray.dy, ray.pathlength])


def turn_to_laboratory(values, frame_angle):
    """Turn (x, y, dx, dy, pathlength) from rotating coordinates into the laboratory frame."""
    cos, sin = np.cos(frame_angle), np.sin(frame_angle)
    turn = np.array([[cos, -sin], [sin, cos]])
    values = np.array(values)
    return np.concatenate([turn @ values[:2], turn @ values[2:4], values[4:]])


def jet_of_the_ray_trace(column):
    def trace(t):
        x, y, dx, dy = t * DIRECTION
        return end_values(run_to_end(Ray.origin().derive(x=x, y=y, dx=dx, dy=dy), column))

    zero = jnp.array(0.0)
    value, derivatives = jet(trace, (zero,), ((jnp.array(1.0),) + (zero,) * (ORDER - 1),))
    return np.array(jnp.stack((value, *derivatives)))


def test_series_ray_equals_jet_of_the_ray_trace():
    column = aberrated_column()
    series = run_to_end(SeriesRay.along(DIRECTION, ORDER), column)

    assert series.ray_family == "series" and series.order == ORDER
    np.testing.assert_allclose(series.z, 0.09)
    np.testing.assert_allclose(series.frame_angle, np.deg2rad(25.0))
    expected = jet_of_the_ray_trace(column)
    np.testing.assert_allclose(
        series.in_laboratory_frame().terms(), expected,
        rtol=1e-10, atol=1e-12 * np.abs(expected).max(),
    )


def test_a_rotation_turns_the_frame_and_leaves_the_coordinates():
    lens = KrivanekLens(z=0.02, focal_length=0.015, coeffs=KrivanekCoeffs(C30=1e-3))
    without = run_to_end(SeriesRay.along(DIRECTION, ORDER), [lens, Plane(z=0.05)])
    turned = run_to_end(
        SeriesRay.along(DIRECTION, ORDER), [lens, Rotator(z=0.03, angle=205.0), Plane(z=0.05)]
    )
    np.testing.assert_allclose(turned.terms(), without.terms(), rtol=1e-13, atol=0)
    np.testing.assert_allclose(turned.frame_angle, np.deg2rad(205.0))


@pytest.mark.parametrize("lens", [
    RotatingLens(z=0.02, focal_length=0.015, rotation=40.0, x0=3e-7, y0=-2e-7),
    ElectromagneticLens(z=0.02, turns=1000.0, current=1.2, Gc=2.0, Tc=5e-6, x0=3e-7),
    ElectromagneticLens(z=0.02, turns=1000.0, current=1.2, Gc=2.0, Tc=0.0, y0=-2e-7,
                        stigmator_strength_x=0.02, stigmator_strength_y=-0.01),
    PolePieceLens(z=0.02, turns=1000.0, current=3.0, gap=4e-3, bore_radius=2e-3,
                  x0=3e-7, y0=-2e-7),
    GlaserLens(z=0.02, turns=1000.0, current=3.0, half_width=3e-3, x0=3e-7, y0=-2e-7),
])
def test_magnetic_lenses_in_rotating_coordinates_match_the_laboratory_trace(lens):
    column = [Deflector(z=0.01, def_x=1e-4, def_y=-2e-4), lens,
              Deflector(z=0.03, def_x=-2e-4, def_y=1e-4), Plane(z=0.05)]
    series = run_to_end(SeriesRay.along(DIRECTION, 3), column)
    assert abs(float(series.frame_angle)) > 0.1

    # ElectromagneticLens uses lax.cond, which jet cannot expand, so the laboratory trace is
    # differentiated with nested jacfwd.
    def trace(t):
        x, y, dx, dy = t * DIRECTION
        return end_values(run_to_end(Ray.origin().derive(x=x, y=y, dx=dx, dy=dy), column))

    expected = np.array([
        trace(0.0), jax.jacfwd(trace)(0.0), jax.jacfwd(jax.jacfwd(trace))(0.0),
        jax.jacfwd(jax.jacfwd(jax.jacfwd(trace)))(0.0),
    ])
    np.testing.assert_allclose(
        series.in_laboratory_frame().terms(), expected,
        rtol=1e-10, atol=1e-12 * np.abs(expected).max(),
    )


def test_electromagnetic_lens_compiles_for_a_series_ray_with_traced_settings():
    def end_terms(current, thickness_coefficient, stigmator_strength):
        lens = ElectromagneticLens(
            z=0.02, turns=1000.0, current=current, Gc=2.0, Tc=thickness_coefficient,
            stigmator_strength_x=stigmator_strength,
        )
        return run_to_end(SeriesRay.along(DIRECTION, 5), [lens, Plane(z=0.05)]).terms()

    for settings in ((1.2, 5e-6, 0.02), (1.2, 0.0, 0.0), (0.7, 5e-6, 0.0)):
        np.testing.assert_allclose(
            jax.jit(end_terms)(*settings), end_terms(*settings), rtol=1e-12, atol=0.0
        )

    by_current = jax.jacfwd(end_terms)(1.2, 5e-6, 0.02)
    step = 1e-6
    central = (end_terms(1.2 + step, 5e-6, 0.02) - end_terms(1.2 - step, 5e-6, 0.02)) / (2 * step)
    np.testing.assert_allclose(by_current, central, rtol=1e-5, atol=1e-9 * np.abs(central).max())


def test_ray_map_reproduces_traced_rays_and_the_column_matrix():
    column = aberrated_column()
    mapping = ray_map(column, object_half_width=OBJECT_HALF_WIDTH, half_angle=HALF_ANGLE, order=5)

    cos, sin = np.cos(mapping.frame_angle), np.sin(mapping.frame_angle)
    turn = np.kron(np.eye(2), np.array([[cos, -sin], [sin, cos]]))
    np.testing.assert_allclose(
        turn @ mapping.matrix, column_matrix(column)[:4, :4], rtol=1e-9, atol=1e-12
    )

    start = np.array([0.6 * OBJECT_HALF_WIDTH, -0.8 * OBJECT_HALF_WIDTH, -0.5 * HALF_ANGLE, 0.7 * HALF_ANGLE])
    axis = end_values(run_to_end(Ray.origin(), column))
    traced = end_values(run_to_end(
        Ray.origin().derive(x=start[0], y=start[1], dx=start[2], dy=start[3]), column
    ))
    np.testing.assert_allclose(
        turn_to_laboratory(mapping(start), mapping.frame_angle), traced, rtol=1e-7, atol=1e-13
    )
    np.testing.assert_allclose(
        turn_to_laboratory(mapping(np.zeros(4)), mapping.frame_angle), axis, atol=1e-15
    )


@jdc.pytree_dataclass
class BellLens(ODEComponent):
    """Thick lens whose focusing strength follows a bell curve along the axis."""

    z: float
    length: float
    peak_focusing: float
    peak_quartic: float

    def index_change(self, x, y, z_along):
        half_width = self.length / 12
        bell = 1 / (1 + ((z_along - self.z - self.length / 2) / half_width) ** 2) ** 2
        r2 = x * x + y * y
        return -(self.peak_focusing * r2 / 2 + self.peak_quartic * r2 * r2 / 4) * bell

    def rate(self, z_along, state):
        x, y, dx, dy, _ = state
        kick_x, kick_y = jax.grad(self.index_change, argnums=(0, 1))(x, y, z_along)
        return jnp.stack(
            [dx, dy, kick_x, kick_y, (dx * dx + dy * dy) / 2 + self.index_change(x, y, z_along)]
        )


def test_ode_component_series_and_ray_map_match_traced_rays():
    pytest.importorskip("diffrax")
    lens = BellLens(z=0.01, length=0.012, peak_focusing=4e4, peak_quartic=2e11)
    column = [lens, Plane(z=0.05)]

    series = run_to_end(SeriesRay.along(DIRECTION, 2), column)
    np.testing.assert_allclose(series.z, 0.05)

    mapping = ray_map(column, object_half_width=OBJECT_HALF_WIDTH, half_angle=HALF_ANGLE, order=5)
    start = np.array([0.6 * OBJECT_HALF_WIDTH, -0.8 * OBJECT_HALF_WIDTH, -0.5 * HALF_ANGLE, 0.7 * HALF_ANGLE])

    def difference_from_traced_ray(start):
        traced = end_values(run_to_end(
            Ray.origin().derive(x=start[0], y=start[1], dx=start[2], dy=start[3]), column
        ))
        return np.abs(np.array(mapping(start) - traced)), np.abs(np.array(traced))

    full, traced = difference_from_traced_ray(start)
    half, _ = difference_from_traced_ray(start / 2)
    np.testing.assert_array_less(full[:4], 1e-5 * traced[:4])
    np.testing.assert_array_less(full[4], 1e-4 * traced[4])
    # Positions and slopes are correct to fifth order and the pathlength to sixth order.
    # Half the start values must then give 2**7 and 2**8 times less difference.
    assert full[0] / half[0] > 100 and full[2] / half[2] > 100
    assert full[4] / half[4] > 200


@jdc.pytree_dataclass
class BellIndexLens(RefractiveIndexLens):
    """Lens whose index falls with the square of the distance from the axis, in a bell along z."""

    z: float
    length: float
    peak_strength: float

    def index_squared(self, x, y, z_along):
        half_width = self.length / 12
        bell = 1 / (1 + ((z_along - self.z - self.length / 2) / half_width) ** 2) ** 2
        return 1 - self.peak_strength * (x * x + y * y) * bell


def pathlength_from_positions(mapping, start):
    """Integrate momentum times displacement at the end minus at the start, from the axis.

    For the rays of one wave this equals the pathlength.
    """
    nodes, weights = np.polynomial.legendre.leggauss(12)
    total = 0.0
    for node, weight in zip((nodes + 1) / 2, weights / 2):
        at = node * start
        end = np.array(mapping(at))
        end_per_start = np.array(jax.jacfwd(mapping)(jnp.array(at)))
        change = end_per_start[:2].T @ end[2:4] - np.concatenate([at[2:], [0.0, 0.0]])
        total += weight * (change @ start)
    return total


@pytest.mark.parametrize("drift", [None, FreeSpaceExact()], ids=["paraxial", "exact"])
def test_pathlength_belongs_to_positions_for_any_drift(drift):
    # With momenta in dx and dy every step is a canonical map. The pathlength then belongs
    # to the positions for the full lens with either drift, even at 50 mrad.
    pytest.importorskip("diffrax")
    column = [BellIndexLens(z=0.01, length=0.012, peak_strength=2e3), Plane(z=0.05)]
    start = np.array([6e-5, -8e-5, -0.025, 0.035])
    mapping = ray_map(column, object_half_width=1e-4, half_angle=0.05, propagator=drift)
    pathlength = float(mapping(start)[4])
    mismatch = abs(pathlength_from_positions(mapping, start) - pathlength)
    assert mismatch < 1e-6 * abs(pathlength)


@pytest.mark.parametrize("aperture", [
    SigmoidAperture(z=0.02, radius=1e-6, edge_width=2e-7, x0=1e-7),
    RegularPolygonAperture(z=0.02, sides=6, radius=1e-6, edge_width=2e-7),
])
def test_an_aperture_leaves_a_series_ray_as_it_is(aperture):
    lens = KrivanekLens(z=0.01, focal_length=0.015, coeffs=KrivanekCoeffs(C30=1e-3))
    without = run_to_end(SeriesRay.along(DIRECTION, ORDER), [lens, Plane(z=0.05)])
    through = run_to_end(SeriesRay.along(DIRECTION, ORDER), [lens, aperture, Plane(z=0.05)])
    np.testing.assert_allclose(through.terms(), without.terms(), rtol=1e-13, atol=0)
