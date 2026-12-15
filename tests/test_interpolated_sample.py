"""Physical sample interpolation, Gaussian interaction and JAX derivatives."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussian_sampling import sampling_error

from temgym_core.components import InterpolatedSample2D
from temgym_core.gaussian import make_gaussian


def _maps(path, log_amplitude, x, y):
    return dict(pathlength_yx_m=path, log_amplitude_yx=log_amplitude,
                x_coords_m=x, y_coords_m=y)


def _linear_maps():
    x, y = np.linspace(-1.2, 1.2, 9), np.linspace(-0.6, 0.6, 7)
    xx, yy = np.meshgrid(x, y)
    return _maps(3 * xx + 5 * yy, -0.2 + 0.1 * xx - 0.05 * yy, x, y)


def _constant_maps(pathlength=2e-12, log_amplitude=np.log(0.7)):
    x = (np.arange(10) - 4.5) * 0.15e-6
    y = (np.arange(8) - 3.5) * 0.2e-6
    return _maps(np.full((8, 10), pathlength), np.full((8, 10), log_amplitude), x, y)


def test_off_grid_quadratic_values_gradients_and_hessians_are_exact():
    x = np.linspace(-1.1, 1.3, 13)
    y = np.linspace(-0.9, 1.1, 11)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    pathlength = 0.7 + 2.0 * xx - 3.0 * yy + 1.5 * xx**2 + 0.8 * xx * yy - 0.4 * yy**2
    log_amplitude = -0.2 + 0.3 * xx + 0.5 * yy - 0.2 * xx**2 + 0.6 * xx * yy + 0.9 * yy**2
    view = InterpolatedSample2D.from_action_maps(**
        _maps(pathlength, log_amplitude, x, y)
    )
    qx, qy = 0.137, -0.224
    jet = view.action_jet(jnp.asarray((qx, qy)))

    expected_path = 0.7 + 2 * qx - 3 * qy + 1.5 * qx**2 + 0.8 * qx * qy - 0.4 * qy**2
    expected_log = -0.2 + 0.3 * qx + 0.5 * qy - 0.2 * qx**2 + 0.6 * qx * qy + 0.9 * qy**2
    np.testing.assert_allclose(
        (jet.pathlength.value, jet.log_amplitude.value),
        (expected_path, expected_log),
        atol=2e-11,
    )
    np.testing.assert_allclose(
        jet.pathlength.gradient_xy,
        (2 + 3 * qx + 0.8 * qy, -3 + 0.8 * qx - 0.8 * qy),
        atol=2e-10,
    )
    np.testing.assert_allclose(
        jet.log_amplitude.gradient_xy,
        (0.3 - 0.4 * qx + 0.6 * qy, 0.5 + 0.6 * qx + 1.8 * qy),
        atol=2e-10,
    )
    np.testing.assert_allclose(
        jet.pathlength.hessian_xy, ((3.0, 0.8), (0.8, -0.8)), atol=2e-9
    )
    np.testing.assert_allclose(
        jet.log_amplitude.hessian_xy, ((-0.4, 0.6), (0.6, 1.8)), atol=2e-9
    )


def test_pose_rotates_coordinates_gradients_and_hessians():
    level = _linear_maps()
    centre = np.array([2.5, -1.7])
    theta = np.pi / 2
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    local_xy = np.array([0.2, -0.1])
    world_xy = centre + rotation @ local_xy
    view = InterpolatedSample2D.from_action_maps(**
        level, centre_xy_m=centre, rotation_rad=theta
    )

    jet = view.action_jet(jnp.asarray(world_xy))

    np.testing.assert_allclose(jet.pathlength.value, 3 * 0.2 + 5 * -0.1, atol=1e-11)
    np.testing.assert_allclose(
        jet.pathlength.gradient_xy, rotation @ np.array([3.0, 5.0]), atol=1e-10
    )
    np.testing.assert_allclose(jet.pathlength.hessian_xy, 0.0, atol=1e-9)


def test_tilt_foreshortens_coordinates_and_scales_projected_action():
    tilt_x = 0.31
    cosine = np.cos(tilt_x)
    local_xy = np.asarray((0.2, -0.1))
    world_xy = np.asarray((local_xy[0], cosine * local_xy[1]))
    view = InterpolatedSample2D.from_action_maps(**_linear_maps(), tilt_xy_rad=(tilt_x, 0.0))

    jet = view.action_jet(jnp.asarray(world_xy))

    np.testing.assert_allclose(
        jet.pathlength.value,
        (3.0 * local_xy[0] + 5.0 * local_xy[1]) / cosine,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        jet.pathlength.gradient_xy,
        (3.0 / cosine, 5.0 / cosine**2),
        atol=1e-9,
    )
    assert isinstance(view, InterpolatedSample2D)


def test_boundary_modes_are_explicit_and_have_correct_derivatives():
    level = _linear_maps()
    query = jnp.array([2.0, 0.1])

    vacuum = InterpolatedSample2D.from_action_maps(**level, boundary="vacuum")
    np.testing.assert_allclose(vacuum.evaluate_actions(query), [0.0, 0.0], atol=0.0)
    np.testing.assert_allclose(
        vacuum.action_jet(query).pathlength.gradient_xy, 0.0, atol=0.0
    )

    clamped = InterpolatedSample2D.from_action_maps(**level, boundary="constant")
    clamped_jet = clamped.action_jet(query)
    np.testing.assert_allclose(clamped_jet.pathlength.value, 3 * 1.2 + 5 * 0.1, atol=1e-11)
    np.testing.assert_allclose(clamped_jet.pathlength.gradient_xy, [0.0, 5.0], atol=1e-10)

    nan_view = InterpolatedSample2D.from_action_maps(**level, boundary="nan")
    assert np.isnan(np.asarray(nan_view.evaluate_actions(query))).all()

    with pytest.raises(ValueError, match="boundary"):
        InterpolatedSample2D.from_action_maps(**level, boundary="wrap")


def test_periodic_boundary_wraps_values_and_derivatives():
    ny, nx = 8, 12
    pixel = 0.1
    x = (np.arange(nx) - 0.5 * (nx - 1)) * pixel
    y = (np.arange(ny) - 0.5 * (ny - 1)) * pixel
    period_x = nx * pixel
    period_y = ny * pixel
    xx, yy = np.meshgrid(x, y, indexing="xy")
    pathlength = (
        np.cos(2 * np.pi * xx / period_x)
        + 0.2 * np.sin(2 * np.pi * xx / period_x)
        + 0.3 * np.sin(2 * np.pi * yy / period_y)
    )
    level = _maps(pathlength, np.zeros_like(pathlength), x, y)
    view = InterpolatedSample2D.from_action_maps(**level, boundary="periodic")
    point = jnp.array([0.17, -0.13])

    base = view.action_jet(point).pathlength
    wrapped = view.action_jet(point + jnp.array([period_x, -period_y])).pathlength

    np.testing.assert_allclose(wrapped.value, base.value, atol=1e-11)
    np.testing.assert_allclose(wrapped.gradient_xy, base.gradient_xy, atol=1e-10)
    np.testing.assert_allclose(wrapped.hessian_xy, base.hessian_xy, atol=1e-8)

    # Exercise the actual pixel-edge seam, not merely two queries that modulo
    # to the same coordinate.  Value and the first two derivatives converge
    # from opposite sides, which is the C2 contract needed by Gaussian jets.
    xmin, xmax, _, _ = view.domain_bounds_xyxy_m
    epsilon = 1e-8
    left = view.action_jet(jnp.array([xmin + epsilon, 0.13])).pathlength
    right = view.action_jet(jnp.array([xmax - epsilon, 0.13])).pathlength
    np.testing.assert_allclose(left.value, right.value, atol=2e-7)
    np.testing.assert_allclose(left.gradient_xy, right.gradient_xy, atol=2e-6)
    np.testing.assert_allclose(left.hessian_xy, right.hessian_xy, atol=2e-5)


def test_sample_uses_explicit_jet_in_scalar_and_batched_gaussian_action():
    level = _constant_maps()
    view = InterpolatedSample2D.from_action_maps(**level)
    assert isinstance(view, InterpolatedSample2D)
    beam = make_gaussian(
        x=jnp.array([-0.1e-6, 0.1e-6]),
        y=0.0,
        voltage=200e3,
        waist_x=20e-9,
        waist_y=25e-9,
    )

    output = jax.jit(lambda value: view(value))(beam)

    np.testing.assert_allclose(np.abs(output.amplitude), 0.7, rtol=1e-11)
    np.testing.assert_allclose(output.pathlength, 2e-12, atol=1e-24)
    np.testing.assert_allclose(output.dx, 0.0, atol=1e-17)
    np.testing.assert_allclose(output.dy, 0.0, atol=1e-17)


def test_constant_sample_has_zero_quadratic_error():
    view = InterpolatedSample2D.from_action_maps(**_constant_maps())
    beam = make_gaussian(
        x=jnp.array([-0.1e-6, 0.1e-6]),
        y=0.0,
        voltage=200e3,
        waist_x=20e-9,
        waist_y=20e-9,
    )

    diagnostic = sampling_error(
        beam, pathlength=lambda xy, b: view.phase_shift(xy),
        log_amplitude=lambda xy, b: view.log_transmission(xy),
    )

    assert np.all(np.asarray(diagnostic.phase_max_abs) < 1e-10)
    np.testing.assert_allclose(diagnostic.phase_max_abs, 0.0, atol=1e-10)
    np.testing.assert_allclose(diagnostic.amplitude_max_abs, 0.0, atol=1e-10)



def test_diagnostic_flags_a_gaussian_too_wide_for_the_sample():
    voltage = 200e3
    x = np.linspace(-50e-9, 50e-9, 65)
    y = np.linspace(-50e-9, 50e-9, 65)
    xx, _ = np.meshgrid(x, y, indexing="xy")
    phase = 2.0 * np.sin(2 * np.pi * xx / 12e-9)
    from temgym_core.constants import energy2wavelength
    path = phase * float(energy2wavelength(voltage)) / (2 * np.pi)
    level = _maps(path, np.zeros_like(path), x, y)
    view = InterpolatedSample2D.from_action_maps(**level)
    beam = make_gaussian(
        voltage=voltage,
        waist_x=15e-9,
        waist_y=15e-9,
    )

    diagnostic = sampling_error(
        beam, pathlength=lambda xy, b: view.phase_shift(xy), support_radius=2.0,
    )
    assert np.all(np.asarray(diagnostic.phase_max_abs) > 0.1)



def test_sample_actions_are_jittable_and_pose_fields_remain_differentiable():
    view = InterpolatedSample2D.from_action_maps(**_linear_maps())
    points = jnp.array([[0.1, 0.2], [-0.3, 0.05]])

    eager = view.evaluate_actions(points)
    compiled = jax.jit(view.evaluate_actions)(points)

    np.testing.assert_allclose(compiled, eager, rtol=1e-12, atol=1e-12)
    leaves = jax.tree.leaves(view)
    assert any(np.asarray(leaf).shape == (2,) for leaf in leaves)


@pytest.mark.parametrize("boundary", ["vacuum", "constant", "periodic"])
def test_explicit_derivatives_match_jax_with_pose(boundary):
    sample = InterpolatedSample2D.from_action_maps(
        **_linear_maps(), boundary=boundary, centre_xy_m=(0.2, -0.3),
        rotation_rad=0.3, tilt_xy_rad=(0.1, -0.2),
    )
    xy = jnp.array([0.17, -0.11])
    jet = sample.action_jet(xy)
    expected_gradient = jax.jacfwd(sample.evaluate_actions)(xy)
    expected_hessian = jax.jacfwd(jax.jacfwd(sample.evaluate_actions))(xy)
    np.testing.assert_allclose(np.stack([j.gradient_xy for j in jet]), expected_gradient, atol=1e-10)
    np.testing.assert_allclose(np.stack([j.hessian_xy for j in jet]), expected_hessian, atol=1e-9)


def test_action_map_transmission_uses_wavelength_and_unwrapped_path():
    sample = InterpolatedSample2D.from_action_maps(**_constant_maps())
    wavelength = 2.5e-12
    expected = 0.7 * np.exp(2j * np.pi * 2e-12 / wavelength)
    np.testing.assert_allclose(sample.evaluate_complex(jnp.zeros(2), wavelength_m=wavelength), expected, rtol=1e-12)
    with pytest.raises(ValueError, match="wavelength_m"):
        sample.evaluate_complex(jnp.zeros(2))


def test_invalid_maps_are_rejected():
    data = _linear_maps()
    for key, value in [
        ("pathlength_yx_m", np.ones((9, 7))),
        ("log_amplitude_yx", np.full((7, 9), np.nan)),
        ("x_coords_m", np.arange(9)[::-1]),
        ("y_coords_m", np.array([0, 1, 2, 4, 5, 6, 7])),
    ]:
        with pytest.raises(ValueError):
            InterpolatedSample2D.from_action_maps(**(data | {key: value}))


def test_near_opaque_map_has_finite_gaussian_update():
    sample = InterpolatedSample2D.from_action_maps(**_constant_maps(log_amplitude=-100))
    beam = make_gaussian(voltage=200e3, waist_x=20e-9, waist_y=25e-9)
    output = jax.jit(lambda b: sample(b))(beam)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(output))
    np.testing.assert_allclose(abs(output.amplitude), np.exp(-50), rtol=1e-12)


def _bragg_grating(*, max_order=8, samples=128, amplitude=1.0):
    from temgym_core.components import BraggSample

    phase = np.cos(2 * np.pi * np.arange(samples) / samples)
    transmission = np.broadcast_to(amplitude * np.exp(1j * phase), (4, samples))
    orders = np.column_stack((np.arange(-max_order, max_order + 1),
                             np.zeros(2 * max_order + 1, dtype=int)))
    return BraggSample.from_unit_cell(
        transmission, periods_xy=(5e-9, 5e-9), orders_hk=orders,
    )


def test_bragg_coefficients_match_bessel_orders_without_renormalization():
    from scipy.special import jv

    sample = _bragg_grating(amplitude=0.7)
    orders = np.arange(-8, 9)
    expected = 0.7 * (1j ** orders) * jv(orders, 1.0)
    np.testing.assert_allclose(sample.coefficients, expected, atol=1e-15)
    refined = _bragg_grating(samples=256, amplitude=0.7)
    np.testing.assert_allclose(refined.coefficients, sample.coefficients, atol=1e-15)
    truncated = _bragg_grating(max_order=0, amplitude=0.7)
    np.testing.assert_allclose(truncated.coefficients, [0.7 * jv(0, 1.0)], atol=1e-15)
    # Independent off-grid points check transmission, not the FFT input knots.
    points = jnp.asarray(np.random.default_rng(3).uniform(-20e-9, 20e-9, (500, 2)))
    exact = 0.7 * jnp.exp(1j * jnp.cos(2 * jnp.pi * points[:, 0] / 5e-9))
    np.testing.assert_allclose(sample.evaluate_complex(points), exact, atol=8e-9)


@pytest.mark.parametrize("unit, scale", [("m", 1.0), ("nm", 1e9)])
def test_bragg_2d_transmission_preserves_displaced_coherent_field(unit, scale):
    from temgym_core.components import BraggSample, Detector, Plane
    from temgym_core.evaluate import evaluate_gaussians
    from temgym_core.run import run_to_end

    periods = np.array([5e-9, 7e-9]) * scale
    origin = np.array([0.6e-9, -1.1e-9]) * scale
    # A passive transmission with known positive and negative 2D orders.
    def transmission(u, v):
        return 0.6 + 0.1 * jnp.exp(2j * jnp.pi * (2*u + v)) + 0.12j * jnp.exp(-2j * jnp.pi * (u + 2*v))

    u, v = np.meshgrid(np.arange(12)/12, np.arange(9)/9)
    sample = BraggSample.from_unit_cell(
        transmission(u, v), periods_xy=periods,
        orders_hk=[(0, 0), (2, 1), (-1, -2)], origin_xy=origin, z=2e-6 * scale,
    )
    beam = make_gaussian(
        x=jnp.array([1.7e-9, -3.1e-9]) * scale,
        y=jnp.array([-0.4e-9, 2e-9]) * scale,
        dx=jnp.array([1e-4, -2e-4]), amp=jnp.array([1.0, 0.4j]),
        waist_x=20e-9 * scale, waist_y=25e-9 * scale,
        voltage=jnp.array([200e3, 200e3]), wavelength_unit=unit,
    )
    incident = run_to_end(beam, (Plane(z=sample.z),))
    output = run_to_end(beam, (sample,))
    detector = Detector(z=sample.z, pixel_size=(0.91e-9 * scale, 0.67e-9 * scale), shape=(24, 64))
    coords = (detector.coords - origin) / periods
    exact_transmission = transmission(coords[:, 0], coords[:, 1]).reshape(detector.shape)
    expected = evaluate_gaussians(incident, detector, method="scan") * exact_transmission
    actual = evaluate_gaussians(output, detector, method="scan")
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    assert output.x.shape == (6,)
    assert output.Q_inv.shape == (6, 2, 2)
    assert output.wavelength_unit == unit


def test_bragg_sample_splits_a_ray_into_its_orders_by_intensity():
    from temgym_core.components import BraggSample
    from temgym_core.constants import energy2wavelength
    from temgym_core.ray import Ray

    # Gold {200}: three quarters stay in the direct beam, a sixteenth goes to each reflection.
    d = 0.2039e-9
    orders = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])
    coefficients = np.sqrt([0.75, 0.0625, 0.0625, 0.0625, 0.0625]) * np.exp(1j * np.arange(5))
    sample = BraggSample(q_xy=jnp.asarray(2 * np.pi * orders / d),
                         coefficients=jnp.asarray(coefficients))
    rays = Ray(x=jnp.array([1e-9, -2e-9]), y=0.0, dx=jnp.array([1e-4, 0.0]), dy=0.0, z=0.0,
               pathlength=0.0, voltage=300e3, amplitude=jnp.array([1.0, 0.5]))
    children = jax.jit(lambda r: sample(r))(rays)

    assert children.x.shape == (10,)
    np.testing.assert_allclose(children.x, np.repeat([1e-9, -2e-9], 5))
    bragg = energy2wavelength(300e3) / d
    np.testing.assert_allclose(children.dx - np.repeat([1e-4, 0.0], 5),
                               np.tile(orders[:, 0], 2) * bragg, atol=1e-15)
    np.testing.assert_allclose(children.dy, np.tile(orders[:, 1], 2) * bragg, atol=1e-15)
    intensity = np.asarray(children.amplitude).reshape(2, 5) ** 2
    np.testing.assert_allclose(intensity.sum(axis=1), [1.0, 0.25])
    np.testing.assert_allclose(intensity[0], np.abs(coefficients) ** 2)
    assert sample(Ray(x=0.0, y=0.0, dx=0.0, dy=0.0, z=0.0, pathlength=0.0)).x.shape == (5,)


def test_bragg_sample_is_jittable_and_origin_derivative_preserves_order_phase():
    from dataclasses import replace
    from temgym_core import BraggSample
    from temgym_core.components import BraggSample as ComponentBraggSample

    assert BraggSample is ComponentBraggSample
    sample = _bragg_grating(max_order=3)
    beam = make_gaussian(x=1.3e-9, y=-0.7e-9, voltage=200e3, waist_x=40e-9, waist_y=30e-9)
    eager = sample(beam)
    compiled = jax.jit(lambda s, b: s(b))(sample, beam)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(compiled)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)

    def amplitudes(origin_x_nm):
        shifted = replace(sample, origin_xy=jnp.array([origin_x_nm * 1e-9, 0.0]))
        return shifted(beam).amplitude

    derivative = jax.jacfwd(amplitudes)(0.0)
    expected = -1j * sample.q_xy[:, 0] * 1e-9 * eager.amplitude
    np.testing.assert_allclose(derivative, expected, rtol=1e-12, atol=1e-14)


def test_bragg_grating_lens_intensities_and_total_flux_match_analytic_orders():
    from scipy.special import jv
    from temgym_core.components import Detector, Lens
    from temgym_core.evaluate import gaussian_image
    from temgym_core.gaussian import FreeSpacePropagator
    from temgym_core.run import run_to_end

    sample = _bragg_grating()
    waist, focal_length = 40e-9, 2.3e-3
    beam = make_gaussian(x=1.85e-9, voltage=200e3, waist_x=waist, waist_y=waist)
    detector = Detector(z=2*focal_length, pixel_size=(12e-9, 12e-9), shape=(64, 2048))
    output = run_to_end(
        beam, (sample, Lens(z=focal_length, focal_length=focal_length), detector),
        propagator=FreeSpacePropagator(),
    )
    pixels = np.asarray(gaussian_image(output, detector, samples_per_pixel=2))
    incident_power = np.pi * waist**2 / 2
    np.testing.assert_allclose(pixels.sum() / incident_power, 1.0, atol=1e-9, rtol=0)
    x = np.asarray(detector.coords).reshape(*detector.shape, 2)[..., 0]
    spacing = float(beam.wavelength) * focal_length / 5e-9
    for order in range(-3, 4):
        mask = np.abs(x - order*spacing) < spacing/2
        power = pixels[mask].sum()
        np.testing.assert_allclose(power / incident_power, jv(order, 1.0)**2, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose((pixels[mask]*x[mask]).sum()/power, order*spacing, atol=1e-12, rtol=0)


@pytest.mark.parametrize("changes, message", [
    ({"transmission_yx": np.ones(8)}, "2D unit-cell"),
    ({"transmission_yx": np.full((8, 8), np.nan)}, "finite"),
    ({"periods_xy": (0.0, 1.0)}, "positive finite"),
    ({"origin_xy": (np.nan, 0.0)}, "finite"),
    ({"z": np.inf}, "finite"),
    ({"orders_hk": []}, "nonempty"),
    ({"orders_hk": [(0.5, 0)]}, "integers"),
    ({"orders_hk": [(0, 0), (0, 0)]}, "unique"),
    ({"orders_hk": [(4, 0)]}, "Nyquist"),
])
def test_bragg_unit_cell_rejects_ambiguous_or_invalid_sampling(changes, message):
    from temgym_core.components import BraggSample

    kwargs = dict(transmission_yx=np.ones((8, 8)), periods_xy=(1., 1.), orders_hk=[(0, 0)])
    with pytest.raises(ValueError, match=message):
        BraggSample.from_unit_cell(**(kwargs | changes))


