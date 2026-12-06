"""A displaced, tilted Gaussian through a lens keeps the carrier phase of the Collins integral.

Ported from notebook 00 of jax-gaussian-optics. The reference evaluates the Collins integral
numerically: the sampled input field times the lens phase, carried by the Fresnel transfer
function. It uses no analytic Gaussian formula. Summing beamlets coherently needs this phase,
which an intensity comparison cannot test.
"""
import numpy as np
import pytest

from temgym_core.components import Detector, Lens
from temgym_core.constants import energy2wavelength
from temgym_core.evaluate import evaluate_gaussians
from temgym_core.gaussian import make_gaussian
from temgym_core.run import run_to_end

VOLTAGE = 200e3
WAVELENGTH = energy2wavelength(VOLTAGE)
# The light case of the notebook: 1 µm wavelength, 3 mm waist, 100 mm lens. Lengths across
# the axis are scaled to the electron wavelength, so that every Fresnel number stays the same.
ACROSS = np.sqrt(WAVELENGTH / 1e-6)
WAIST = 3e-3 * ACROSS
FOCAL_LENGTH = 0.1
SAMPLES, PITCH = 65_536, 1e-6 * ACROSS


def collins_numerically(y, displacement, tilt, distance):
    """Return the field after the lens and ``distance`` of free space, from sampled fields."""
    wavenumber = 2 * np.pi / WAVELENGTH
    field = np.exp(-((y - displacement) / WAIST) ** 2 + 1j * wavenumber * tilt * (y - displacement))
    field = field * np.exp(-0.5j * wavenumber * y**2 / FOCAL_LENGTH)
    frequency = np.fft.fftfreq(y.size, y[1] - y[0])
    return np.fft.ifft(np.fft.fft(field) * np.exp(-1j * np.pi * WAVELENGTH * distance * frequency**2))


@pytest.mark.parametrize("distance", [0.08, 0.11, 0.14])
@pytest.mark.parametrize("displacement", [-8e-3 * ACROSS, 8e-3 * ACROSS])
@pytest.mark.parametrize("tilt", [-0.02 * ACROSS, 0.02 * ACROSS])
def test_gaussian_phase_matches_the_numerical_collins_integral(distance, displacement, tilt):
    beam = make_gaussian(y=displacement, dy=tilt, voltage=VOLTAGE, waist_x=WAIST, waist_y=WAIST)
    detector = Detector(z=distance, pixel_size=(PITCH, PITCH), shape=(4097, 1))
    gaussian = np.asarray(evaluate_gaussians(
        run_to_end(beam, (Lens(z=0.0, focal_length=FOCAL_LENGTH), detector)), detector))[:, 0]

    y = (np.arange(SAMPLES) - SAMPLES // 2) * PITCH
    reference_on_y = collins_numerically(y, displacement, tilt, distance)
    detector_y = np.asarray(detector.coords_1d[1])
    reference = (np.interp(detector_y, y, reference_on_y.real)
                 + 1j * np.interp(detector_y, y, reference_on_y.imag))

    lit = np.abs(reference) > 0.01 * np.abs(reference).max()
    assert np.count_nonzero(lit) > 100
    # One complex factor takes up the x part of the two-dimensional beamlet and its constant
    # phase. Everything that varies along y, the carrier phase included, must agree.
    scale = np.vdot(gaussian[lit], reference[lit]) / np.vdot(gaussian[lit], gaussian[lit])
    error = np.linalg.norm(reference[lit] - scale * gaussian[lit]) / np.linalg.norm(reference[lit])
    assert error < 1e-8, error
