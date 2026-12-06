"""The ray integral makes the wave of a column from its ray map, at any plane."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import temgym_core.ray_integral as ray_integral_module
from temgym_core.aberrations import KrivanekCoeffs
from temgym_core.components import Detector, KrivanekLens, Lens, Rotator
from temgym_core.constants import energy2wavelength
from temgym_core.ray_integral import ray_integral
from temgym_core.ray_map import ray_map

VOLTAGE = 200e3
WAVELENGTH = energy2wavelength(VOLTAGE)
# The column is the light-optics trial (wavelength 0.5 micrometres, focal length 100 mm)
# with every length scaled to the electron wavelength. Waves depend only on ratios of the
# lengths to the wavelength, so the scaled column diffracts exactly as the trial did.
SCALE = WAVELENGTH / 5e-7
OBJECT_TO_LENS = 0.15 * SCALE
FOCAL_LENGTH = 0.1 * SCALE
LENS_TO_DETECTOR = {"image plane": 0.3 * SCALE, "halfway": 0.2 * SCALE,
                    "diffraction plane": 0.1 * SCALE}

SPOT_SIGMA = 0.04e-3 * SCALE
SPOT_CENTRE = np.array([0.06e-3, 0.03e-3]) * SCALE
OBJECT_PIXEL = 0.006e-3 * SCALE
OBJECT_PIXELS = 117
OBJECT_HALF_WIDTH = np.abs(SPOT_CENTRE).max() + 7 * SPOT_SIGMA
# Six standard deviations of the spectrum of the spot.
HALF_ANGLE = 6 * WAVELENGTH / (2 * np.pi * SPOT_SIGMA)
DETECTOR_PIXELS = 8

OBJECT_AXIS = (np.arange(OBJECT_PIXELS) - (OBJECT_PIXELS - 1) / 2) * OBJECT_PIXEL
# The object waves below are written on axes that increase with the row and the column.
OBJECT_GRID = Detector(z=0.0, pixel_size=(OBJECT_PIXEL, OBJECT_PIXEL),
                       shape=(OBJECT_PIXELS, OBJECT_PIXELS), flip_y=True)


def spot(x, y):
    return np.exp(-((x - SPOT_CENTRE[0]) ** 2 + (y - SPOT_CENTRE[1]) ** 2) / (2 * SPOT_SIGMA**2))


OBJECT_WAVE = spot(OBJECT_AXIS[None, :], OBJECT_AXIS[:, None]) + 0j


def detector_at(lens_to_detector):
    """Return a detector that covers the light from the object at this plane."""
    a = 1 - lens_to_detector / FOCAL_LENGTH
    b = OBJECT_TO_LENS + lens_to_detector - OBJECT_TO_LENS * lens_to_detector / FOCAL_LENGTH
    reach = 1.1 * (abs(a) * OBJECT_HALF_WIDTH + abs(b) * HALF_ANGLE)
    pixel = 2 * reach / DETECTOR_PIXELS
    return Detector(z=OBJECT_TO_LENS + lens_to_detector, pixel_size=(pixel, pixel),
                    shape=(DETECTOR_PIXELS, DETECTOR_PIXELS))


def fresnel_matrix(x_to, x_from, step, distance):
    phase = np.pi * (x_to[:, None] - x_from[None, :]) ** 2 / (WAVELENGTH * distance)
    return np.exp(1j * phase) * step / np.sqrt(1j * WAVELENGTH * distance)


def collins_reference(points, lens_to_detector):
    """Return the wave of the ideal thin lens at detector points (x, y), from Collins."""
    a = 1 - lens_to_detector / FOCAL_LENGTH
    b = OBJECT_TO_LENS + lens_to_detector - OBJECT_TO_LENS * lens_to_detector / FOCAL_LENGTH
    c, d = -1 / FOCAL_LENGTH, 1 - OBJECT_TO_LENS / FOCAL_LENGTH
    if abs(b) < 1e-12 * SCALE:
        x, y = points[:, 0] / a, points[:, 1] / a
        return spot(x, y) / a * np.exp(1j * np.pi * c * (points**2).sum(1) / (WAVELENGTH * a))

    def kernel(x_to):
        phase = np.pi / (WAVELENGTH * b) * (
            a * OBJECT_AXIS[None, :] ** 2 - 2 * x_to[:, None] * OBJECT_AXIS[None, :]
            + d * x_to[:, None] ** 2
        )
        return np.exp(1j * phase) * OBJECT_PIXEL / np.sqrt(1j * WAVELENGTH * b)

    return np.sum((kernel(points[:, 1]) @ OBJECT_WAVE) * kernel(points[:, 0]), axis=1)


def relative_error(wave, reference):
    return np.linalg.norm(wave - reference) / np.linalg.norm(reference)


@pytest.mark.parametrize("plane", [
    "image plane",
    pytest.param("halfway", marks=pytest.mark.slow),
    pytest.param("diffraction plane", marks=pytest.mark.slow),
])
def test_ideal_lens_matches_collins_at_every_plane(plane):
    detector = detector_at(LENS_TO_DETECTOR[plane])
    column = [Lens(z=OBJECT_TO_LENS, focal_length=FOCAL_LENGTH), detector]
    mapping = ray_map(column, object_half_width=OBJECT_HALF_WIDTH, half_angle=HALF_ANGLE,
                      voltage=VOLTAGE)
    wave = ray_integral(mapping, OBJECT_WAVE, OBJECT_GRID, detector)
    reference = collins_reference(np.asarray(detector.coords, float), LENS_TO_DETECTOR[plane])
    assert relative_error(wave.ravel(), reference) < 1e-6


def test_image_rotation_of_half_a_turn_keeps_the_sign():
    # A rotation of 205 degrees looks like an inversion plus 25 degrees to a matrix. The
    # rotating frame of the series ray tells them apart, so the wave keeps its sign.
    rotation = 205.0
    detector = detector_at(LENS_TO_DETECTOR["image plane"])
    column = [Lens(z=OBJECT_TO_LENS, focal_length=FOCAL_LENGTH),
              Rotator(z=OBJECT_TO_LENS, angle=rotation), detector]
    mapping = ray_map(column, object_half_width=OBJECT_HALF_WIDTH, half_angle=HALF_ANGLE,
                      voltage=VOLTAGE)
    wave = ray_integral(mapping, OBJECT_WAVE, OBJECT_GRID, detector)

    angle = np.deg2rad(rotation)
    turn_back = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    points = np.asarray(detector.coords, float) @ turn_back.T
    reference = collins_reference(points, LENS_TO_DETECTOR["image plane"])
    assert relative_error(wave.ravel(), reference) < 1e-6


ABERRATIONS = KrivanekCoeffs(
    # About four waves of spherical aberration, two of astigmatism and three of coma at an
    # aperture angle of 30 mrad.
    C30=4 * WAVELENGTH / 0.03**4, C12=2 * WAVELENGTH / 0.03**2, phi12=0.4,
    C21=3 * WAVELENGTH / 0.03**3, phi21=1.1,
)
LENS_GRID_STEP = 6e-6 * SCALE


def wave_reference_through_aberrated_lens(lens, points, lens_to_detector):
    """Return the wave at detector points from Fresnel integrals and the lens phase."""
    lens_half_width = 1.3 * (OBJECT_HALF_WIDTH + OBJECT_TO_LENS * HALF_ANGLE)
    lens_axis = np.arange(-lens_half_width, lens_half_width + LENS_GRID_STEP / 2, LENS_GRID_STEP)
    to_lens = fresnel_matrix(lens_axis, OBJECT_AXIS, OBJECT_PIXEL, OBJECT_TO_LENS)
    wave = to_lens @ OBJECT_WAVE @ to_lens.T
    path = jax.jit(lambda x, y: lens.phase_shift(jnp.stack(jnp.broadcast_arrays(x, y), -1)))(
        lens_axis[None, :], lens_axis[:, None]
    )
    wave = wave * np.exp(2j * np.pi / WAVELENGTH * np.asarray(path))
    to_x = fresnel_matrix(points[:, 0], lens_axis, LENS_GRID_STEP, lens_to_detector)
    to_y = fresnel_matrix(points[:, 1], lens_axis, LENS_GRID_STEP, lens_to_detector)
    return np.sum((to_y @ wave) * to_x, axis=1)


@pytest.mark.parametrize("plane", [
    "image plane", pytest.param("diffraction plane", marks=pytest.mark.slow),
])
def test_aberrated_lens_matches_a_wave_calculation(plane):
    lens = KrivanekLens(z=OBJECT_TO_LENS, focal_length=FOCAL_LENGTH, coeffs=ABERRATIONS)
    detector = detector_at(LENS_TO_DETECTOR[plane])
    mapping = ray_map([lens, detector], object_half_width=OBJECT_HALF_WIDTH,
                      half_angle=HALF_ANGLE, voltage=VOLTAGE)
    wave = ray_integral(mapping, OBJECT_WAVE, OBJECT_GRID, detector).ravel()
    reference = wave_reference_through_aberrated_lens(
        lens, np.asarray(detector.coords, float), LENS_TO_DETECTOR[plane]
    )
    # The ray integral follows one ray per pair of points. It leaves out corrections of the
    # order of the wavelength, which here appear as a nearly constant phase.
    assert relative_error(wave, reference) < 2e-4
    overlap = np.vdot(wave, reference)
    assert relative_error(wave * overlap / abs(overlap), reference) < 1e-5


def test_point_kernel_refuses_an_object_that_is_too_coarse():
    detector = detector_at(LENS_TO_DETECTOR["diffraction plane"])
    mapping = ray_map([Lens(z=OBJECT_TO_LENS, focal_length=FOCAL_LENGTH), detector],
                      object_half_width=OBJECT_HALF_WIDTH, half_angle=HALF_ANGLE,
                      voltage=VOLTAGE)
    coarse = OBJECT_WAVE[::8, ::8]
    coarse_grid = Detector(z=0.0, pixel_size=(8 * OBJECT_PIXEL, 8 * OBJECT_PIXEL),
                           shape=coarse.shape, flip_y=True)
    with pytest.raises(ValueError, match="too coarse"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ray_integral(mapping, coarse, coarse_grid, detector)


TEM_FOCAL_LENGTHS = (1e-3, 10e-3)
TEM_HALF_ANGLE = 10e-3
TEM_PIXEL = 0.08e-9
TEM_AXIS = (np.arange(75) - 37) * TEM_PIXEL
TEM_HALF_WIDTH = TEM_AXIS[-1]
TEM_GRID = Detector(z=0.0, pixel_size=(TEM_PIXEL, TEM_PIXEL),
                    shape=(TEM_AXIS.size, TEM_AXIS.size), flip_y=True)


def objective_and_projector(coeffs, detector):
    """Return a 4f column: the object in the front focal plane of the objective."""
    objective, projector = TEM_FOCAL_LENGTHS
    return [KrivanekLens(z=objective, focal_length=objective, coeffs=coeffs),
            Rotator(z=objective, angle=30.0),
            Lens(z=2 * objective + projector, focal_length=projector), detector]


def tem_detector(points):
    objective, projector = TEM_FOCAL_LENGTHS
    return Detector(z=2 * objective + 2 * projector, pixel_size=(4e-9, 4e-9),
                    shape=(points, points))


def object_points_of(detector):
    """Return the object points that the 4f column images onto the detector pixels."""
    objective, projector = TEM_FOCAL_LENGTHS
    angle = np.deg2rad(30.0)
    turn_back = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    return np.asarray(detector.coords, float) @ turn_back.T / (-projector / objective)


def test_object_rows_follow_the_object_grid():
    detector = detector_at(LENS_TO_DETECTOR["image plane"])
    mapping = ray_map([Lens(z=OBJECT_TO_LENS, focal_length=FOCAL_LENGTH), detector],
                      object_half_width=OBJECT_HALF_WIDTH, half_angle=HALF_ANGLE,
                      voltage=VOLTAGE)
    rows_downwards = Detector(z=0.0, pixel_size=(OBJECT_PIXEL, OBJECT_PIXEL),
                              shape=(OBJECT_PIXELS, OBJECT_PIXELS))
    np.testing.assert_allclose(
        ray_integral(mapping, OBJECT_WAVE[::-1], rows_downwards, detector),
        ray_integral(mapping, OBJECT_WAVE, OBJECT_GRID, detector), rtol=1e-10, atol=1e-14,
    )
    turned = Detector(z=0.0, pixel_size=(OBJECT_PIXEL, OBJECT_PIXEL),
                      shape=(OBJECT_PIXELS, OBJECT_PIXELS), rotation=10.0)
    with pytest.raises(ValueError, match="rotated"):
        ray_integral(mapping, OBJECT_WAVE, turned, detector)


@pytest.mark.slow
def test_two_lens_image_has_the_sign_of_an_inverted_image():
    # A round column gives the matrix two equal negative eigenvalues. Rounding then decided
    # the sign of the amplitude pair by pair, and the image came out with random signs.
    detector = tem_detector(10)
    mapping = ray_map(objective_and_projector(KrivanekCoeffs(), detector),
                      object_half_width=TEM_HALF_WIDTH, half_angle=TEM_HALF_ANGLE,
                      voltage=VOLTAGE)
    sigma, centre = 0.5e-9, np.array([0.3e-9, -0.2e-9])
    x, y = np.meshgrid(TEM_AXIS, TEM_AXIS)
    spot_wave = np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / (2 * sigma**2)) + 0j
    wave = ray_integral(mapping, spot_wave, TEM_GRID, detector).ravel()

    magnification = -TEM_FOCAL_LENGTHS[1] / TEM_FOCAL_LENGTHS[0]
    points = object_points_of(detector)
    reference = np.exp(-((points - centre) ** 2).sum(1) / (2 * sigma**2)) / magnification
    assert relative_error(wave, reference) < 1e-6


@pytest.mark.slow
def test_strong_aberration_matches_fourier_sums():
    # About two waves of defocus and one of spherical aberration at the aperture edge.
    # The sampling of the integrand must follow the start points that the aberrations move.
    spherical = 1e-3
    defocus = -np.sqrt(4 / 3 * spherical * WAVELENGTH)
    detector = tem_detector(8)
    mapping = ray_map(
        objective_and_projector(KrivanekCoeffs(C10=defocus, C30=spherical), detector),
        object_half_width=TEM_HALF_WIDTH, half_angle=TEM_HALF_ANGLE, voltage=VOLTAGE,
    )
    x, y = np.meshgrid(TEM_AXIS, TEM_AXIS)
    bars = np.cos(2 * np.pi * x / 0.4e-9) * (y > 0) + np.cos(2 * np.pi * y / 0.8e-9) * (y <= 0)
    window = np.exp(-((x**2 + y**2) / (0.55 * TEM_HALF_WIDTH) ** 2) ** 4)
    object_wave = np.exp(0.3j * bars * window)
    wave = ray_integral(mapping, object_wave, TEM_GRID, detector).ravel()

    wavenumber = 2 * np.pi / WAVELENGTH
    momenta = np.linspace(-TEM_HALF_ANGLE, TEM_HALF_ANGLE, 801)
    to_momentum = np.exp(-1j * wavenumber * momenta[:, None] * TEM_AXIS[None, :])
    content = to_momentum @ object_wave.T @ to_momentum.T * (TEM_PIXEL / WAVELENGTH) ** 2
    squared = momenta[:, None] ** 2 + momenta[None, :] ** 2
    weights = ray_integral_module.end_corrected_weights(momenta.size, momenta[1] - momenta[0])
    filtered = content * np.exp(-1j * wavenumber * (defocus * squared / 2
                                                    + spherical * squared**2 / 4))
    filtered *= np.outer(weights, weights)
    points = object_points_of(detector)
    to_x = np.exp(1j * wavenumber * points[:, 0][:, None] * momenta[None, :])
    to_y = np.exp(1j * wavenumber * points[:, 1][:, None] * momenta[None, :])
    magnification = -TEM_FOCAL_LENGTHS[1] / TEM_FOCAL_LENGTHS[0]
    reference = np.einsum("ni,ij,nj->n", to_x, filtered, to_y) / magnification
    assert relative_error(wave, reference) < 3e-3
