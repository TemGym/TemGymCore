"""Unit tests for temgym_core.axial_map (instrument-agnostic jax.jet ray maps & splatting)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from temgym_core.axial_map import (
    aperture_pupil_and_specimen_map,
    aperture_source_quadrature,
    deflector_fields_T,
    em_step_budget,
    fast_gaussian_splat,
    jet_basis,
    periodic_grating_transmission_1d,
    section_ray_map,
    tilted_bundle_ray_maps,
)
from temgym_core.components import AxialFieldLens, Plane
from temgym_core.evaluate import gaussian_intensity_image
from temgym_core.run import column_matrix

jax.config.update("jax_enable_x64", True)

SYNTHETIC_E_STEPS = jnp.array(
    [
        [0.032, 0.0015, -2000.0, 10.0],
        [0.038, 0.0015, 2000.0, 10.0],
        [0.150, 0.0080, 98000.0, 10.0],
        [0.250, 0.0080, 98000.0, 10.0],
    ],
    dtype=jnp.float64,
)


def test_section_ray_map_matches_axial_field_lens_first_order():
    """First-order matrix of section_ray_map matches AxialFieldLens on a 2-lens magnetic column."""
    z_start, z_end = 0.90, 1.61
    lens_z = np.array([1.0613, 1.2000])
    lens_hw = np.array([5e-3, 5e-3])
    lens_b0 = np.array([0.42, 0.36])
    cutoff = 20.0

    n_samples = 2 * math.ceil((z_end - z_start) / 50e-6 / 2) + 1
    z_grid = np.linspace(z_start, z_end, n_samples)
    b_total = np.zeros_like(z_grid)
    for zc, a, b0 in zip(lens_z, lens_hw, lens_b0):
        fl = 1.0 / (1.0 + cutoff**2)
        s = z_grid - zc
        bell = (b0 / (1.0 - fl)) * (a * a / (a * a + s * s) - fl)
        b_total += np.where(np.abs(s) < cutoff * a, bell, 0.0)

    afl = AxialFieldLens(z=z_start, field=b_total, spacing=z_grid[1] - z_grid[0])
    m_afl = np.asarray(column_matrix([afl, Plane(z=z_end)], source_z=z_start, voltage=200e3))[:4, :4]

    rmap = section_ray_map(
        z_start,
        z_end,
        jnp.asarray(lens_z),
        jnp.asarray(lens_hw),
        jnp.asarray(lens_b0),
        jnp.zeros(0),
        jnp.zeros((0, 2)),
        order=3,
        steps_per_piece=8,
        voltage=200e3,
        tail_cutoff=cutoff,
    )
    m_jet = np.asarray(rmap.matrix)
    np.testing.assert_allclose(m_jet, m_afl, rtol=2e-5, atol=2e-6)


def test_electrostatic_pupil_and_tilted_bundles_jacfwd_matches_finite_differences():
    """Forward-mode Jacobians of aperture_pupil_and_specimen_map and tilted_bundle_ray_maps match FD."""
    lz0 = jnp.array([0.50, 0.62, 0.74, 0.90, 1.15, 1.28])
    lhw0 = jnp.array([8e-3, 8e-3, 6e-3, 2e-3, 5e-3, 5e-3])
    lb0 = jnp.array([0.30, 0.09, 0.06, 0.0, 0.0, 0.32])
    dz0 = jnp.array([0.34, 0.82, 0.96])
    cmd = jnp.array([[0.25, -0.15], [0.1, 0.2], [0.3, -0.2]])
    # Arbitrary 3-beam diffraction tilt list (not hardcoded to any single crystal)
    kicks_xy = jnp.array([[0.0, 0.0], [8e-3, -3e-3], [-4e-3, 9e-3]], dtype=jnp.float64)

    def forward_vec(theta):
        lz = lz0.at[0].add(2e-3 * theta[0]).at[5].add(2e-3 * theta[4])
        lpeak = lb0.at[1].multiply(1.0 + 0.05 * theta[1])
        rot = jnp.zeros(3, dtype=jnp.float64).at[0].set(jnp.deg2rad(5.0 * theta[2]))
        dbxy = deflector_fields_T(cmd, jnp.full(3, 1e-4, dtype=jnp.float64), rot)
        z_ap = 0.65 + 2e-3 * theta[3]

        lw, _, c_sp, _ = aperture_pupil_and_specimen_map(
            0.0,
            z_ap,
            0.90,
            30e-6,
            lz[:4],
            lhw0[:4],
            lpeak[:4],
            dz0[:2],
            dbxy[:2],
            e_steps=SYNTHETIC_E_STEPS,
            phi0_V=4000.0,
            voltage_V=200e3,
            order_upper=2,
            steps_per_piece=6,
        )
        c_cams = tilted_bundle_ray_maps(
            0.90,
            1.60,
            lz[2:],
            lhw0[2:],
            lpeak[2:],
            dz0[2:],
            dbxy[2:],
            c_sp[0],
            kicks_xy,
            voltage_V=200e3,
            order=2,
            steps_per_piece=6,
        )
        return jnp.concatenate([jnp.array([lw]), c_sp[:5].ravel(), c_cams[:, 0, :2].ravel()])

    theta0 = jnp.array([0.2, -0.3, 0.4, -0.25, 0.15], dtype=jnp.float64)
    j_ad = np.asarray(jax.jacfwd(forward_vec)(theta0))
    eps = 1e-6
    j_fd = np.column_stack(
        [
            (np.asarray(forward_vec(theta0 + eps * e)) - np.asarray(forward_vec(theta0 - eps * e))) / (2.0 * eps)
            for e in np.eye(len(theta0))
        ]
    )
    np.testing.assert_allclose(j_ad, j_fd, rtol=1e-6, atol=1e-8)


def test_step_budget_reproduces_default_mesh_without_wasted_steps():
    """``n_steps=em_step_budget(...)`` drops zero-length pieces and single-steps drifts, result unchanged."""
    lz = jnp.array([0.74, 0.90, 1.15, 1.28])
    lhw = jnp.array([6e-3, 2e-3, 5e-3, 5e-3])
    lpeak = jnp.array([0.06, 0.0, 0.0, 0.32])  # two un-energised lenses
    dz = jnp.array([0.96])
    dbxy = deflector_fields_T(jnp.array([[0.3, -0.2]]), jnp.full(1, 1e-4), jnp.zeros(1))
    y0 = jnp.array([2e-6, -1e-6, 4e-5, -2e-5])
    kicks = jnp.array([[0.0, 0.0], [8e-3, -3e-3]])
    column = (0.90, 1.60, lz, lhw, lpeak, dz, dbxy)

    def run(**kwargs):
        return np.asarray(
            jax.jit(lambda: tilted_bundle_ray_maps(*column, y0, kicks, order=2, steps_per_piece=6, **kwargs))()
        )

    n_default = 6 * (2 * 4 + 7 * 4 + 5 * 1 + 1)  # steps_per_piece x (knots + 1)
    budget = int(em_step_budget(*column, steps_per_piece=6, include_electrostatic=False))
    budget_drift = int(
        em_step_budget(*column, steps_per_piece=6, include_electrostatic=False, drift_unenergised=True)
    )
    assert 0 < budget_drift < budget < n_default

    reference = run()
    scale = np.max(np.abs(reference), axis=(0, 1), keepdims=True)
    for kwargs in (dict(n_steps=budget), dict(n_steps=budget_drift, drift_unenergised=True)):
        assert np.max(np.abs(run(**kwargs) - reference) / scale) < 1e-11

    # Twice the budget keeps every step on the knots and only refines: it agrees with the default mesh
    # to integration accuracy, where a mesh straddling the lens cut-offs is off by ~1e-3.
    assert np.max(np.abs(run(n_steps=2 * budget) - reference) / scale) < 1e-4

    # Derivatives through the mesh: lens 1 sits exactly on z_start, so its clipped knots share the
    # value of the interval start but move with the lens positions.
    def jac(**kwargs):
        def shifted(theta):
            shifted_column = (0.90, 1.60, lz + 2e-3 * theta[0], lhw * (1.0 + 0.1 * theta[1]), lpeak, dz, dbxy)
            return tilted_bundle_ray_maps(*shifted_column, y0, kicks, order=2, steps_per_piece=6, **kwargs)

        return np.asarray(jax.jit(jax.jacfwd(shifted))(jnp.zeros(2)))

    j_reference = jac()
    j_scale = np.max(np.abs(j_reference), axis=(0, 1), keepdims=True)
    for kwargs in (dict(n_steps=budget), dict(n_steps=budget_drift, drift_unenergised=True)):
        assert np.max(np.abs(jac(**kwargs) - j_reference) / j_scale) < 1e-9


def _upper_column_outputs(**kwargs):
    """Source -> aperture -> specimen through a synthetic gun and accelerator, flattened to one vector."""
    lz = jnp.array([0.50, 0.62, 0.74, 0.90])
    lhw = jnp.array([8e-3, 8e-3, 6e-3, 2e-3])
    lpeak = jnp.array([0.30, 0.09, 0.06, 0.0])
    dz = jnp.array([0.34, 0.82])
    dbxy = deflector_fields_T(jnp.array([[0.25, -0.15], [0.1, 0.2]]), jnp.full(2, 1e-4), jnp.zeros(2))

    def outputs(theta):
        lw, m_ap, c_sp, m_sp = aperture_pupil_and_specimen_map(
            0.0,
            0.65 + 2e-3 * theta[1],
            0.90,
            30e-6,
            lz + 2e-3 * theta[0],
            lhw,
            lpeak,
            dz,
            dbxy,
            e_steps=SYNTHETIC_E_STEPS,
            phi0_V=4000.0,
            voltage_V=200e3,
            order_upper=2,
            steps_per_piece=6,
            **kwargs,
        )
        return jnp.concatenate([jnp.array([lw]), m_ap.ravel(), c_sp.ravel(), m_sp.ravel()])

    return outputs, (lz, lhw, lpeak, dz, dbxy)


def test_step_budget_with_electrostatic_section():
    """Step budgets on the gun + accelerator section reproduce the default mesh."""
    outputs, column = _upper_column_outputs()
    budget_kw = dict(e_steps=SYNTHETIC_E_STEPS, steps_per_piece=6)
    n_aperture = int(em_step_budget(0.0, 0.65, *column, **budget_kw))
    n_specimen = int(em_step_budget(0.0, 0.90, *column, **budget_kw))
    n_knots = 2 * 4 + 7 * 4 + 5 * 2 + 5 * 4
    assert 0 < n_aperture < n_specimen < 6 * (n_knots + 1)

    theta0 = jnp.zeros(2)
    reference = np.asarray(jax.jit(outputs)(theta0))
    budgeted, _ = _upper_column_outputs(n_steps_aperture=n_aperture, n_steps_specimen=n_specimen)
    np.testing.assert_allclose(np.asarray(jax.jit(budgeted)(theta0)), reference, rtol=1e-9, atol=1e-18)


def test_minimum_jet_directions_recover_the_same_map():
    """``n_dirs`` at the exactly determined minimum gives the map of the oversampled default."""
    lz = jnp.array([0.74, 1.15, 1.28])
    lhw = jnp.array([6e-3, 5e-3, 5e-3])
    lpeak = jnp.array([0.06, 0.12, 0.32])
    dz = jnp.array([0.96])
    dbxy = deflector_fields_T(jnp.array([[0.3, -0.2]]), jnp.full(1, 1e-4), jnp.zeros(1))
    y0 = jnp.array([2e-6, -1e-6, 4e-5, -2e-5])
    kicks = jnp.array([[0.0, 0.0], [8e-3, -3e-3]])

    def maps(**kwargs):
        return np.asarray(
            tilted_bundle_ray_maps(0.70, 1.60, lz, lhw, lpeak, dz, dbxy, y0, kicks, order=3, steps_per_piece=4, **kwargs)
        )

    reference, minimal = maps(), maps(n_dirs=20)
    degree = np.asarray(jet_basis(3)[3]).sum(axis=1)
    for d in range(4):  # coefficients of one degree share a scale; compare against the largest of them
        scale = np.max(np.abs(reference[:, degree == d]))
        np.testing.assert_allclose(minimal[:, degree == d] / scale, reference[:, degree == d] / scale, rtol=0, atol=1e-11)
    with pytest.raises(ValueError, match="n_dirs"):
        maps(n_dirs=19)


def test_minimum_jet_directions_for_the_specimen_map():
    """``n_dirs_specimen`` at the minimum leaves the source -> aperture -> specimen outputs unchanged."""
    lz = jnp.array([0.50, 0.62, 0.74, 0.90])
    lhw = jnp.array([8e-3, 8e-3, 6e-3, 2e-3])
    lpeak = jnp.array([0.30, 0.09, 0.06, 0.0])
    dz = jnp.array([0.34, 0.82])
    dbxy = deflector_fields_T(jnp.array([[0.25, -0.15], [0.1, 0.2]]), jnp.full(2, 1e-4), jnp.zeros(2))

    def outputs(**kwargs):
        return aperture_pupil_and_specimen_map(
            0.0, 0.65, 0.90, 30e-6, lz, lhw, lpeak, dz, dbxy, e_steps=SYNTHETIC_E_STEPS, phi0_V=4000.0,
            voltage_V=200e3, order_upper=3, steps_per_piece=6, **kwargs,
        )  # fmt: skip

    reference, minimal = outputs(), outputs(n_dirs_specimen=20)
    for ref, got in zip((reference[0], reference[1], reference[3]), (minimal[0], minimal[1], minimal[3])):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=0, atol=1e-11 * np.max(np.abs(ref)))
    c_ref, c_min = np.asarray(reference[2]), np.asarray(minimal[2])
    degree = np.asarray(jet_basis(3)[3]).sum(axis=1)
    for d in range(4):
        scale = np.max(np.abs(c_ref[degree == d]))
        np.testing.assert_allclose(c_min[degree == d] / scale, c_ref[degree == d] / scale, rtol=0, atol=1e-11)


@pytest.mark.gpu
def test_gpu_struct_of_arrays_step_matches_array_of_structs(monkeypatch):
    """On a GPU ``em_multi_ray_map`` carries the ray state as separate arrays; same numbers either way."""
    if jax.default_backend() == "cpu":
        pytest.skip("requires a GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])

    def values_and_jacobian():
        outputs, _ = _upper_column_outputs()
        return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))

    v_soa, j_soa = values_and_jacobian()
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")  # selects the array-of-structs carry
    v_aos, j_aos = values_and_jacobian()
    np.testing.assert_allclose(v_soa, v_aos, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(j_soa, j_aos, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_aos)))


@pytest.mark.gpu
def test_gpu_one_kernel_integration_matches_the_loop(monkeypatch):
    """Where the Pallas GPU backend works, values come from one hand-written kernel; same numbers as the loop."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])

    def values_and_jacobian():
        outputs, _ = _upper_column_outputs()
        return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))

    v_kernel, j_kernel = values_and_jacobian()
    monkeypatch.setattr(axial_map, "gpu_kernel_available", lambda: False)  # selects the loop
    v_loop, j_loop = values_and_jacobian()
    np.testing.assert_allclose(v_kernel, v_loop, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(j_kernel, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))


def test_carleman_matrices_compose_polynomial_maps():
    """The product of two truncated Carleman matrices is the matrix of the composed map."""
    from temgym_core.axial_map import _carleman_matrix, _carleman_tables

    order = 3
    exps_tuple = jet_basis(order=order)[2]
    mono, _, _, _, _, unit = _carleman_tables(exps_tuple)
    rng = np.random.default_rng(3)
    f_coeffs, g_coeffs = (jnp.asarray(rng.normal(size=(mono.shape[0], 4))) for _ in range(2))

    def evaluate(coeffs, u):
        # Products rather than powers: the derivative of ``u ** 0`` at zero is not a number.
        terms = [math.prod([u[i] for i in range(4) for _ in range(int(e[i]))]) for e in mono]
        return jnp.stack(terms) @ coeffs

    product = _carleman_matrix(g_coeffs, exps_tuple) @ _carleman_matrix(f_coeffs, exps_tuple)
    composed = np.asarray(product)[list(unit), :].T  # (monomials, 4)

    # Reference: Taylor coefficients of g(f(u)) at u = 0 from nested forward-mode derivatives.
    derivs = [lambda u: evaluate(g_coeffs, evaluate(f_coeffs, u))]
    for _ in range(order):
        derivs.append(jax.jacfwd(derivs[-1]))
    tensors = [np.asarray(d(jnp.zeros(4))) for d in derivs]
    for m, e in enumerate(mono):
        variables = [i for i in range(4) for _ in range(int(e[i]))]
        expected = tensors[len(variables)][(slice(None), *variables)] / np.prod([math.factorial(int(k)) for k in e])
        np.testing.assert_allclose(composed[m], expected, rtol=1e-12, atol=1e-12)


def test_compose_steps_is_accepted_everywhere():
    """Without the Pallas GPU backend ``compose_steps`` falls back to the loop: identical numbers."""
    theta0 = jnp.array([0.2, -0.25])
    reference, _ = _upper_column_outputs()
    composed, _ = _upper_column_outputs(compose_steps=True)
    np.testing.assert_allclose(
        np.asarray(jax.jit(composed)(theta0)), np.asarray(jax.jit(reference)(theta0)), rtol=1e-9, atol=1e-18
    )


@pytest.mark.gpu
def test_gpu_composed_step_maps_match_the_loop(monkeypatch):
    """Composing per-step maps (chief-ray kernel + matrix-product tree) gives the map of the step loop."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])

    def values_and_jacobian(**kwargs):
        outputs, _ = _upper_column_outputs(**kwargs)
        return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))

    v_composed, j_composed = values_and_jacobian(compose_steps=True)
    monkeypatch.setattr(axial_map, "gpu_kernel_available", lambda: False)  # selects the loop
    v_loop, j_loop = values_and_jacobian()
    np.testing.assert_allclose(v_composed, v_loop, rtol=1e-9, atol=1e-11 * np.max(np.abs(v_loop)))
    np.testing.assert_allclose(j_composed, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))


def _values_and_jacobian(theta0, **kwargs):
    outputs, _ = _upper_column_outputs(**kwargs)
    return np.asarray(jax.jit(outputs)(theta0)), np.asarray(jax.jit(jax.jacfwd(outputs))(theta0))


def test_chunked_tangents_match_the_step_loop():
    """``tangent_chunks`` gives the derivatives of the default; too few active tangents give NaN."""
    theta0 = jnp.array([0.2, -0.25])
    v_loop, j_loop = _values_and_jacobian(theta0)
    v_chunked, j_chunked = _values_and_jacobian(theta0, tangent_chunks=(5, 2))
    np.testing.assert_allclose(v_chunked, v_loop, rtol=1e-9, atol=1e-18)
    np.testing.assert_allclose(j_chunked, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))

    # A single tangent (jvp, not jacfwd) takes the same rule.
    outputs, _ = _upper_column_outputs(tangent_chunks=(5, 2))
    direction = jnp.array([0.6, -0.8])
    tangent = np.asarray(jax.jit(lambda t: jax.jvp(outputs, (t,), (direction,))[1])(theta0))
    expected = j_loop @ np.asarray(direction)
    np.testing.assert_allclose(tangent, expected, rtol=1e-7, atol=1e-9 * np.max(np.abs(expected)))

    # Both parameters act on the source -> aperture steps; with room for one the result is NaN, not wrong.
    _, j_overflow = _values_and_jacobian(theta0, tangent_chunks=(1, 1))
    assert np.isnan(j_overflow).any()
    with pytest.raises(ValueError, match="tangent_chunks"):
        _upper_column_outputs(tangent_chunks=(4, 0))[0](theta0)


@pytest.mark.gpu
@pytest.mark.parametrize("compose_steps", [False, True])
def test_gpu_chunked_tangents_match_the_loop(monkeypatch, compose_steps):
    """With the GPU kernels for the values, ``tangent_chunks`` still gives the derivatives of the loop."""
    import temgym_core.axial_map as axial_map

    if not axial_map.gpu_kernel_available():
        pytest.skip("requires a verified Pallas GPU backend (JAX_PLATFORMS=cuda)")
    theta0 = jnp.array([0.2, -0.25])
    v_chunked, j_chunked = _values_and_jacobian(theta0, tangent_chunks=(5, 2), compose_steps=compose_steps)
    monkeypatch.setattr(axial_map, "gpu_kernel_available", lambda: False)  # selects the loop
    v_loop, j_loop = _values_and_jacobian(theta0)
    np.testing.assert_allclose(v_chunked, v_loop, rtol=1e-9, atol=1e-11 * np.max(np.abs(v_loop)))
    np.testing.assert_allclose(j_chunked, j_loop, rtol=1e-7, atol=1e-9 * np.max(np.abs(j_loop)))


def test_fast_gaussian_splat_matches_gaussian_intensity_image():
    """Local stencil splat matches dense gaussian_intensity_image forward and in jax.grad."""
    rng = np.random.default_rng(42)
    centres = jnp.asarray(rng.uniform(-22.0, 22.0, size=(512, 2)))
    weights = jnp.asarray(rng.uniform(0.5, 1.5, size=512))
    weights = weights / jnp.sum(weights)
    variance = 0.30

    im_gemm = gaussian_intensity_image(centres, variance, weights, dose=1e5, shape_yx=(64, 64))
    im_sten = fast_gaussian_splat(centres, variance, weights, dose=1e5, shape_yx=(64, 64), stencil_half=5)
    np.testing.assert_allclose(np.asarray(im_sten), np.asarray(im_gemm), rtol=1e-12, atol=1e-9)

    g_gemm = jax.grad(lambda c: jnp.sum(gaussian_intensity_image(c, variance, weights, shape_yx=(64, 64)) ** 2))(centres)
    g_sten = jax.grad(lambda c: jnp.sum(fast_gaussian_splat(c, variance, weights, shape_yx=(64, 64), stencil_half=5) ** 2))(centres)
    np.testing.assert_allclose(np.asarray(g_sten), np.asarray(g_gemm), rtol=1e-11, atol=1e-11)


def test_quadrature_and_periodic_grating_transmission_conservation():
    """Disk-source quadrature weights sum to 1 and periodic grating transmission conserves open fraction."""
    u_all, s_all, base_w, du = aperture_source_quadrature(31, 2)
    assert u_all.shape == s_all.shape
    assert du > 0.0
    assert abs(float(np.sum(base_w)) - 1.0) < 1e-12

    u = jnp.linspace(0.0, 4.0 * 500e-9, 4000, endpoint=False)
    t_narrow = periodic_grating_transmission_1d(u, 15e-9, 500e-9, 0.65)
    t_wide = periodic_grating_transmission_1d(u, 600e-9, 500e-9, 0.65)
    assert abs(float(jnp.mean(t_narrow)) - 0.65) < 1e-6
    assert abs(float(jnp.mean(t_wide)) - 0.65) < 1e-6
