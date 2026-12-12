"""AxialFieldLens against the exact maps of a uniform field and of Glaser's bell."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from temgym_core.components import AxialFieldLens, GlaserLens, HardEdgeSolenoid, Plane
from temgym_core.constants import VACUUM_PERMEABILITY, compute_Rc_from_voltage
from temgym_core.gaussian import GaussianBeam
from temgym_core.run import column_matrix

jax.config.update("jax_enable_x64", True)

VOLTAGE = 300e3
LARMOR_PER_TESLA = compute_Rc_from_voltage(VOLTAGE) / VACUUM_PERMEABILITY


def test_uniform_field_is_the_hard_edge_solenoid():
    field_t, length = 0.5, 0.01
    rotation = LARMOR_PER_TESLA * field_t * length
    sampled = AxialFieldLens(z=0.01, field=jnp.full(2001, field_t), spacing=length / 2000)
    # HardEdgeSolenoid turns the image by -q.
    solenoid = HardEdgeSolenoid(z=0.01, length=length, q=-rotation)
    expected = column_matrix([solenoid, Plane(z=0.03)], voltage=VOLTAGE)
    found = column_matrix([sampled, Plane(z=0.03)], voltage=VOLTAGE)
    np.testing.assert_allclose(found, expected, atol=1e-10)


def test_wide_bell_is_the_glaser_lens():
    half_width, current = 2e-3, 3000.0
    lens = GlaserLens(z=0.0, turns=1.0, current=current, half_width=half_width)
    # The samples reach 5000 half-widths on each side, 40 samples to a half-width. The tail of the
    # bell beyond the samples still focuses a little. It changes the matrix by about 2e-6 here.
    reach = 5000 * half_width
    z = np.linspace(-reach, reach, 400001)
    field = VACUUM_PERMEABILITY * current * np.asarray(lens.field_shape(z))
    sampled = AxialFieldLens(z=-reach, field=jnp.asarray(field), spacing=z[1] - z[0])
    back = np.array([[1.0, -reach], [0.0, 1.0]])
    np.testing.assert_allclose(back @ np.asarray(sampled.transfer_matrix(VOLTAGE)) @ back,
                               lens.transfer_matrix(VOLTAGE), atol=1e-5)
    # The bell's integral from -reach to reach is 2 / pi * atan(reach / half_width) of mu0 NI.
    inside = 2 / np.pi * np.arctan(reach / half_width)
    np.testing.assert_allclose(sampled.rotation_angle(VOLTAGE),
                               inside * lens.rotation_angle(VOLTAGE), rtol=1e-10)


def test_two_halves_of_a_field_are_the_whole_field():
    z = np.linspace(0.0, 0.04, 801)
    field = jnp.asarray(1.2 / (1 + ((z - 0.015) / 2e-3) ** 2) + 0.4 / (1 + ((z - 0.03) / 5e-3) ** 2))
    spacing = z[1] - z[0]
    whole = AxialFieldLens(z=0.0, field=field, spacing=spacing)
    halves = [AxialFieldLens(z=0.0, field=field[:401], spacing=spacing),
              AxialFieldLens(z=0.02, field=field[400:], spacing=spacing)]
    np.testing.assert_allclose(column_matrix([*halves, Plane(z=0.05)], voltage=VOLTAGE),
                               column_matrix([whole, Plane(z=0.05)], voltage=VOLTAGE), atol=1e-10)


def test_even_number_of_samples_is_refused():
    with pytest.raises(ValueError, match="odd number"):
        AxialFieldLens(z=0.0, field=jnp.ones(4), spacing=1e-3).transfer_matrix(VOLTAGE)


def test_gaussian_beam_is_refused():
    lens = AxialFieldLens(z=0.0, field=jnp.ones(3), spacing=1e-3)
    with pytest.raises(NotImplementedError):
        lens._call_gaussian(GaussianBeam.__new__(GaussianBeam))
