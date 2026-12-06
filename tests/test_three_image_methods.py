"""One column, one object, three ways to the wave on the detector.

A square of beamlets lights a soft aperture off the axis, and an ideal lens images it 1:1.
The wave on the detector comes from the Gaussian beamlets, from the sampled wave engine and
from the ray integral of one series ray. The three must agree in amplitude and in phase.
"""
import types

import numpy as np
import pytest

from temgym_core.components import Detector, Lens, SigmoidAperture
from temgym_core.constants import energy2wavelength
from temgym_core.evaluate import evaluate_gaussians
from temgym_core.ray_integral import ray_integral
from temgym_core.ray_map import ray_map
from temgym_core.run import run_to_end
from temgym_core.source import rectangular_input_wave
from temgym_core.wave import Lattice, Wavefront, input_lattice, propagate

VOLTAGE = 200e3
WAVENUMBER = 2 * np.pi / float(energy2wavelength(VOLTAGE))

LIT_SQUARE = 40e-6
BEAMLET_WAIST = 1e-6
APERTURE = SigmoidAperture(z=0.0, radius=12e-6, edge_width=5e-6, x0=4e-6, y0=-6e-6)
LENS = Lens(z=0.4, focal_length=0.2)

OBJECT_HALF_WIDTH = 24e-6
LARGEST_ANGLE_OF_THE_OBJECT_WAVE = 3e-6

FINE_PIXELS = 141
COARSE_PIXELS = 21
FINE_PER_COARSE = 5
ON_COARSE = (slice(20, 121, FINE_PER_COARSE),) * 2

PLANES = {
    "image plane": dict(z=0.8, fine_pixel=0.5e-6, object_pixel=0.5e-6),
    "diffraction plane": dict(z=0.6, fine_pixel=1e-8, object_pixel=2e-7),
}
GAUSSIANS_AGAINST_WAVE = 3e-4
RAY_INTEGRAL_AGAINST_WAVE = 5e-5


def beamlet_wave_on(beam, lattice):
    """Return the summed wave of a bundle of beamlets at the samples of a lattice."""
    samples = types.SimpleNamespace(coords=lattice.positions().reshape(-1, 2), shape=lattice.shape)
    return np.asarray(evaluate_gaussians(beam, samples, method="scan"))


def relative_difference(wave, reference):
    return np.linalg.norm(wave - reference) / np.linalg.norm(reference)


@pytest.mark.slow
@pytest.mark.parametrize("plane", PLANES)
def test_gaussians_wave_and_ray_integral_give_the_same_wave(plane):
    z, fine_pixel, object_pixel = (PLANES[plane][key] for key in ("z", "fine_pixel", "object_pixel"))
    fine = Detector(z=z, pixel_size=(fine_pixel, fine_pixel), shape=(FINE_PIXELS, FINE_PIXELS))
    coarse = Detector(
        z=z, pixel_size=(FINE_PER_COARSE * fine_pixel,) * 2, shape=(COARSE_PIXELS, COARSE_PIXELS)
    )
    fine_points = np.asarray(fine.coords).reshape(FINE_PIXELS, FINE_PIXELS, 2)
    np.testing.assert_allclose(fine_points[ON_COARSE].reshape(-1, 2), np.asarray(coarse.coords))

    beam = rectangular_input_wave(
        aperture_width=LIT_SQUARE, aperture_height=LIT_SQUARE, waist=BEAMLET_WAIST,
        voltage=VOLTAGE, overlap_factor=2.0, z0=0.0,
    )
    column = (APERTURE, LENS, fine)

    from_gaussians = np.asarray(evaluate_gaussians(run_to_end(beam, column), fine))[ON_COARSE]

    detector_lattice = Lattice.from_grid(fine)
    source_lattice = input_lattice(column, detector_lattice, source_z=0.0, voltage=VOLTAGE)
    lit = Wavefront(beamlet_wave_on(beam, source_lattice), source_lattice, 0.0, VOLTAGE)
    from_wave = np.asarray(propagate(lit, column, detector_lattice, tol=1e-10).data)[ON_COARSE]

    object_pixels = 2 * int(round(OBJECT_HALF_WIDTH / object_pixel)) + 1
    object_grid = Detector(
        z=0.0, pixel_size=(object_pixel, object_pixel), shape=(object_pixels, object_pixels)
    )
    aperture_factor = np.exp(
        np.asarray(APERTURE.log_transmission(object_grid.coords))
        + 1j * WAVENUMBER * np.asarray(APERTURE.phase_shift(object_grid.coords))
    ).reshape(object_pixels, object_pixels)
    object_wave = np.asarray(evaluate_gaussians(beam, object_grid)) * aperture_factor
    mapping = ray_map(
        [LENS, coarse], object_half_width=OBJECT_HALF_WIDTH,
        half_angle=LARGEST_ANGLE_OF_THE_OBJECT_WAVE, voltage=VOLTAGE,
    )
    from_ray_integral = ray_integral(mapping, object_wave, object_grid, coarse)

    assert relative_difference(from_ray_integral, from_wave) < RAY_INTEGRAL_AGAINST_WAVE
    assert relative_difference(from_gaussians, from_wave) < GAUSSIANS_AGAINST_WAVE
    assert relative_difference(from_ray_integral, from_gaussians) < GAUSSIANS_AGAINST_WAVE
