"""Pieces ported from jax-gaussian-optics: the polygon field stop and the Gaussian lattice fit."""
import jax
import jax.numpy as jnp
import numpy as np

from temgym_core.components import RegularPolygonAperture
from temgym_core.source import fit_gaussian_lattice


def test_hexagon_passes_its_centre_and_stops_beyond_its_edges():
    stop = RegularPolygonAperture(sides=6, radius=1.0, edge_width=0.01, sharpness=1.0, theta=0.3,
                                  x0=0.2, y0=-0.1)
    inside = jnp.array([[0.2, -0.1], [0.6, 0.1]])
    outside = jnp.array([[1.5, -0.1], [0.2, 1.4], [-1.2, -1.0]])
    np.testing.assert_allclose(np.exp(stop.log_transmission(inside)), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.exp(stop.log_transmission(outside)), 0.0, atol=1e-9)
    edge_normal = np.array([np.cos(0.3), np.sin(0.3)])
    on_edge = jnp.asarray(np.array([0.2, -0.1]) + 1.0 * edge_normal)
    np.testing.assert_allclose(np.exp(stop.log_transmission(on_edge)), 0.5, atol=1e-3)
    assert np.all(np.isfinite(jax.hessian(stop.log_transmission)(on_edge)))


def test_lattice_fit_reproduces_the_target_at_the_lattice_points():
    rng = np.random.default_rng(1)
    points, width_over_step = 40, 1.4
    target = rng.normal(size=(points, points)) + 1j * rng.normal(size=(points, points))
    amplitudes = fit_gaussian_lattice(target, width_over_step=width_over_step)
    axis = np.arange(points)
    overlap = np.exp(-((axis[:, None] - axis[None, :]) / width_over_step) ** 2)
    np.testing.assert_allclose(overlap @ amplitudes @ overlap.T, target, atol=1e-8)
