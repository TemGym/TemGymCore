"""GlaserLens: the closed-form map of Glaser's bell-shaped field, with its focusing factor."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from temgym_core.components import ElectromagneticLens, GlaserLens, Plane
from temgym_core.components.lenses import compute_Rc_from_voltage
from temgym_core.gaussian import make_gaussian
from temgym_core.ray import Ray
from temgym_core.run import column_matrix

VOLTAGE = 200e3
RC = float(compute_Rc_from_voltage(VOLTAGE))


def lens(rotation, half_width=0.005, **kwargs):
    """A lens that turns the image by ``rotation`` radians at 200 kV."""
    return GlaserLens(z=0.0, turns=1.0, current=rotation / RC, half_width=half_width, **kwargs)


def test_transfer_matrix_matches_an_independent_ray_integration():
    # The independent check is a Stormer-Verlet integration of the paraxial ray equation in the
    # bell field, with fixed steps of a hundredth of the half-width. The bell has long tails. A
    # ray that leaves the integration at a distance z is still a / z away from its asymptote. So
    # the check integrates out to 2000 and to 4000 half-widths, and removes that error from the
    # two results (Richardson). The last case has a focusing factor, which multiplies the field
    # squared.
    cases = jnp.array([(0.3, 0.005, 1.0), (1.0, 0.005, 1.0), (2.0, 0.002, 1.0),
                       (3.0, 0.01, 1.0), (1.5, 0.005, 1.3)])

    def both(rotation, half_width, focusing):
        component = lens(rotation, half_width, focusing=focusing)
        h = half_width / 100

        def kick_drift_kick(rays, z):
            r, slope = rays
            slope = slope - h / 2 * focusing * (rotation * component.field_shape(z)) ** 2 * r
            r = r + h * slope
            slope = slope - h / 2 * focusing * (rotation * component.field_shape(z + h)) ** 2 * r
            return (r, slope), None

        def integrated(reach):
            ends = reach * half_width
            to_ends = jnp.array([[1.0, -ends], [0.0, 1.0]])
            (r, slope), _ = jax.lax.scan(kick_drift_kick, (to_ends[0], to_ends[1]),
                                         -ends + h * jnp.arange(200 * reach))
            return to_ends @ jnp.stack([r, slope])

        return component.transfer_matrix(VOLTAGE), 2 * integrated(4000) - integrated(2000)

    actual, expected = jax.jit(jax.vmap(both))(*cases.T)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_rotation_is_the_same_as_an_electromagnetic_lens_with_the_same_excitation():
    glaser = GlaserLens(z=0.1, turns=500.0, current=3.0, half_width=0.004)
    electromagnetic = ElectromagneticLens(z=0.1, turns=500.0, current=3.0, Gc=1.0)
    assert float(glaser.rotation_angle(VOLTAGE)) == pytest.approx(
        float(electromagnetic.rotation_angle(VOLTAGE)), rel=1e-14)


def test_a_weak_lens_has_the_thin_lens_power():
    # The integral of the bell's shape squared is 1 / (2 pi a).
    component = lens(0.02)
    thin_power = 0.02**2 / (2 * np.pi * 0.005)
    assert -float(component.transfer_matrix(VOLTAGE)[1, 0]) == pytest.approx(thin_power, rel=1e-3)


def test_field_shape_integrates_to_one_and_zero_current_does_nothing():
    component = lens(1.0)
    # The bell has long tails. Beyond z the integral lacks a / (pi z) on each side.
    z = np.linspace(-50.0, 50.0, 2_000_001)
    integral = np.trapezoid(np.asarray(component.field_shape(z)), z) + 2 * 0.005 / (np.pi * 50.0)
    assert integral == pytest.approx(1.0, rel=1e-6)
    np.testing.assert_allclose(lens(0.0).transfer_matrix(VOLTAGE), np.eye(2), atol=1e-12)


def test_matrix_has_determinant_one_and_broadcasts_over_voltage():
    m = lens(1.7, focusing=1.25).transfer_matrix(jnp.array([100e3, 200e3, 300e3]))
    assert m.shape == (2, 2, 3)
    np.testing.assert_allclose(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0], 1.0, atol=1e-12)


def test_column_rotates_focuses_and_differentiates():
    component = GlaserLens(z=0.05, turns=1.0, current=1.5 / RC, half_width=0.005)
    m = column_matrix([component, Plane(z=0.2)], voltage=VOLTAGE)
    focus = np.asarray(component.transfer_matrix(VOLTAGE))
    rotation = np.array([[np.cos(1.5), -np.sin(1.5)], [np.sin(1.5), np.cos(1.5)]])
    drift = np.array([[1.0, 0.15], [0.0, 1.0]]) @ focus @ np.array([[1.0, 0.05], [0.0, 1.0]])
    np.testing.assert_allclose(m[:2, :2], drift[0, 0] * rotation, atol=1e-12)
    np.testing.assert_allclose(m[:2, 2:4], drift[0, 1] * rotation, atol=1e-12)
    for name in ("half_width", "focusing"):
        values = dict(half_width=0.005, focusing=1.0)

        def first_entry(value, name=name, values=values):
            changed = GlaserLens(z=0.05, turns=1.0, current=1.5 / RC, **(values | {name: value}))
            return column_matrix([changed, Plane(z=0.2)], voltage=VOLTAGE)[0, 0]

        derivative = jax.grad(first_entry)(values[name])
        assert np.isfinite(derivative) and derivative != 0.0


def test_lens_off_the_axis_acts_about_its_own_axis():
    on_axis, off_axis = lens(1.0), lens(1.0, x0=2e-4, y0=-1e-4)
    ray = Ray(x=3e-4, y=1e-4, dx=1e-3, dy=-2e-3, z=0.0, pathlength=0.0, voltage=VOLTAGE)
    shifted = Ray(x=1e-4, y=2e-4, dx=1e-3, dy=-2e-3, z=0.0, pathlength=0.0, voltage=VOLTAGE)
    a, b = off_axis(ray), on_axis(shifted)
    np.testing.assert_allclose([a.x - 2e-4, a.y + 1e-4, a.dx, a.dy], [b.x, b.y, b.dx, b.dy], atol=1e-15)


def test_gaussian_beams_pass():
    out = lens(1.0)(make_gaussian(x=0.0, y=0.0, dx=0.0, dy=0.0, waist_x=1e-8, waist_y=1e-8, voltage=VOLTAGE))
    assert jnp.all(jnp.isfinite(out.Q_inv))


def test_legacy_plot_draws_the_lens_and_follows_its_rotation():
    import matplotlib
    matplotlib.use("Agg")
    from temgym_core.plotting import _compute_cumulative_rotation, plot_model

    component = GlaserLens(z=0.05, turns=1.0, current=1.2 / RC, half_width=0.005)
    angles = _compute_cumulative_rotation([component, Plane(z=0.2)], voltage=VOLTAGE)
    assert angles[-1] == pytest.approx(1.2)
    rays = Ray(x=jnp.array([0.0, 1e-4]), y=jnp.zeros(2), dx=jnp.zeros(2), dy=jnp.zeros(2),
               z=jnp.zeros(2), pathlength=jnp.zeros(2), voltage=jnp.full(2, VOLTAGE))
    plot_model([component, Plane(z=0.2)], rays=rays, ray_coordinate="x_rot")
