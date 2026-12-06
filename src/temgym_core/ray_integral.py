"""Amplitude and phase images from the ray map of a column: the ray integral.

The wave at a detector point is a sum over the object of the paths of the rays that reach that
point. The ray map gives every path as a polynomial, so the column is traced only for the ray
map, whatever the number of pixels.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .constants import energy2wavelength
from .ray_map import RayMap

#: Newton steps that find the ray which joins two points. They start from the first-order
#: solution. Four steps reached the joining ray to rounding error in every trial column.
NEWTON_STEPS = 4

#: Samples per cycle of the fastest oscillation of the integrand. The aperture cuts the
#: integrand at the half angle, so it does not fall to zero there. The test was an
#: objective with Cs = 1 mm at Scherzer defocus and 10 mrad. With 1.2, 2 and 3 samples per
#: cycle its errors against Fourier sums were 4e-3, 9e-4 and 3e-4.
SAMPLES_PER_FASTEST_CYCLE = 2.0

#: A joining ray that misses its detector point by more than this part of a detector pixel
#: does not exist, as near a caustic. Its pair adds nothing to the image.
MAX_MISS_PER_PIXEL = 1e-3

#: Points per axis of the coarse grids on which the joining rays are solved to find the
#: fastest oscillation of the integrand.
SAMPLING_PROBE_POINTS = 9


def end_corrected_weights(count, step):
    """Return quadrature weights: equal weights with the three points at each end corrected.

    The correction is Gregory's. It keeps the accuracy of equal weights for an integrand
    that falls to zero smoothly. It is much better than equal weights at a hard edge.
    """
    weights = np.ones(count)
    weights[:3] = weights[-3:][::-1] = (3 / 8, 7 / 6, 23 / 24)
    return weights * step


def _odd_axis(half_width, largest_step):
    intervals = 2 * int(np.ceil(half_width / largest_step))
    axis = np.linspace(-half_width, half_width, intervals + 1)
    return axis, axis[1] - axis[0]


def _amplitude_of_matrix(matrix):
    """Return 1 / sqrt(det matrix), with the phase that counts the foci of the ray.

    Each negative eigenvalue stands for one focus that the ray crossed in one direction,
    and adds the factor -i. The signs come from the symmetric part of the matrix, whose
    eigenvalues are real. For a round column the eigenvalues of the matrix itself can be a
    complex pair close to the negative real axis. Rounding would then pick the branch of the
    square root.
    """
    half_trace = (matrix[0, 0] + matrix[1, 1]) / 2
    off_diagonal = (matrix[0, 1] + matrix[1, 0]) / 2
    half_gap = jnp.sqrt(((matrix[0, 0] - matrix[1, 1]) / 2) ** 2 + off_diagonal**2)
    negative_eigenvalues = (half_trace + half_gap < 0).astype(int) + (
        half_trace - half_gap < 0
    ).astype(int)
    return jnp.sqrt(jnp.abs(jnp.linalg.det(matrix))) * (-1j) ** negative_eigenvalues


def _object_point(mapping, momentum, xy_detector):
    """Return the start point of the ray with this start momentum that ends at xy_detector."""
    position_per_object = mapping.matrix[:2, :2]
    position_per_momentum = mapping.matrix[:2, 2:]
    axis_ray_end = mapping(jnp.zeros(4))[:2]

    def end_position(xy_object):
        return mapping(jnp.concatenate([xy_object, momentum]))[:2]

    xy_object = jnp.linalg.solve(
        position_per_object, xy_detector - axis_ray_end - position_per_momentum @ momentum
    )
    for _ in range(NEWTON_STEPS):
        miss = end_position(xy_object) - xy_detector
        xy_object = xy_object - jnp.linalg.solve(jax.jacfwd(end_position)(xy_object), miss)
    return xy_object


def _start_momentum(mapping, xy_object, xy_detector):
    """Return the start momentum of the ray from xy_object that ends at xy_detector."""
    position_per_object = mapping.matrix[:2, :2]
    position_per_momentum = mapping.matrix[:2, 2:]
    axis_ray_end = mapping(jnp.zeros(4))[:2]

    def end_position(momentum):
        return mapping(jnp.concatenate([xy_object, momentum]))[:2]

    momentum = jnp.linalg.solve(
        position_per_momentum, xy_detector - axis_ray_end - position_per_object @ xy_object
    )
    for _ in range(NEWTON_STEPS):
        miss = end_position(momentum) - xy_detector
        momentum = momentum - jnp.linalg.solve(jax.jacfwd(end_position)(momentum), miss)
    return momentum


def _mixed_kernel(mapping, momentum, xy_detector, wavenumber):
    """Return the wave at xy_detector from the plane wave of the object with this momentum."""

    def object_point_and_path(xy_detector):
        xy_object = _object_point(mapping, momentum, xy_detector)
        path = momentum @ xy_object + mapping(jnp.concatenate([xy_object, momentum]))[4]
        return xy_object, path

    object_per_detector, path = jax.jacfwd(object_point_and_path, has_aux=True)(xy_detector)
    xy_object = _object_point(mapping, momentum, xy_detector)
    miss = jnp.linalg.norm(mapping(jnp.concatenate([xy_object, momentum]))[:2] - xy_detector)
    kernel = _amplitude_of_matrix(object_per_detector) * jnp.exp(1j * wavenumber * path)
    return kernel, miss


def _point_kernel(mapping, xy_object, xy_detector, wavenumber, wavelength):
    """Return the wave at xy_detector from a point source at xy_object."""

    def momentum_and_path(xy_detector):
        momentum = _start_momentum(mapping, xy_object, xy_detector)
        return momentum, mapping(jnp.concatenate([xy_object, momentum]))[4]

    momentum_per_detector, path = jax.jacfwd(momentum_and_path, has_aux=True)(xy_detector)
    momentum = _start_momentum(mapping, xy_object, xy_detector)
    miss = jnp.linalg.norm(mapping(jnp.concatenate([xy_object, momentum]))[:2] - xy_detector)
    amplitude = _amplitude_of_matrix(momentum_per_detector) / (1j * wavelength)
    return amplitude * jnp.exp(1j * wavenumber * path), miss


def _largest_solved_value(solve, end_position, given_values, detector_points, max_miss):
    """Return the largest x or y component of the solved start values over many pairs.

    ``solve(given, xy_detector)`` returns the missing start values of the joining ray.
    Pairs whose ray misses its detector point are left out.
    """

    def largest_for(xy_detector):
        solved = jax.vmap(lambda given: solve(given, xy_detector))(given_values)
        misses = jax.vmap(
            lambda given, found: jnp.linalg.norm(end_position(given, found) - xy_detector)
        )(given_values, solved)
        joined = (misses <= max_miss) & jnp.all(jnp.isfinite(solved), axis=1)
        return jnp.max(jnp.where(joined[:, None], jnp.abs(solved), 0.0))

    return float(jnp.max(jax.lax.map(jax.jit(largest_for), detector_points)))


def _sum_over_pairs(kernel, integration_points, weighted_values, detector_points, max_miss):
    """Return the wave at each detector point and the number of pairs without a joining ray."""

    @jax.jit
    def wave_at(xy_detector):
        kernels, misses = jax.vmap(lambda point: kernel(point, xy_detector))(integration_points)
        joined = (misses <= max_miss) & jnp.isfinite(kernels)
        wave = jnp.where(joined, kernels, 0.0) @ weighted_values
        return wave, jnp.sum(~joined)

    waves, unjoined = jax.lax.map(wave_at, detector_points)
    return np.asarray(waves), int(np.sum(unjoined))


def _square_points(first, second):
    return jnp.array(np.stack(np.meshgrid(first, second, indexing="ij"), axis=-1).reshape(-1, 2))


def ray_integral(mapping: RayMap, object_wave, object_grid, detector):
    """Return the complex wave on a detector from an object, through the ray map of a column.

    Parameters
    ----------
    mapping : RayMap
        Ray map from the object plane to the detector plane, from
        :func:`temgym_core.ray_map.ray_map`. Its ``half_angle`` is the largest transverse
        momentum of the wave that reaches the detector: it acts as an aperture.
    object_wave : array-like, shape ``object_grid.shape``, complex
        The wave just after the object, at the pixel centres of ``object_grid``.
    object_grid : temgym_core.components.Detector
        Pixel geometry of the object wave, a grid at the object plane that is not rotated.
        The rows and columns of ``object_wave`` follow this grid, as an image from
        :func:`temgym_core.evaluate.evaluate_gaussians` on the same grid does.
    detector : temgym_core.components.Detector
        Pixel geometry of the detector. The column of ``mapping`` must end at its plane.

    Returns
    -------
    wave : numpy.ndarray, shape ``detector.shape``, complex
        The wave at the pixel centres, in (y, x) order. The axial carrier exp(i k z) is not
        included, as for a Gaussian beamlet.

    Raises
    ------
    ValueError
        If the object pixels are too coarse for the point kernel, or if ``object_grid`` is
        rotated.

    Notes
    -----
    Two kernels cover the planes. Near an image plane the function integrates over the plane
    waves of the object. Each plane wave is followed to each detector point by the ray with
    its momentum. Near a diffraction plane it integrates over the object points. Each point
    is followed to each detector point by the ray that joins them. The function chooses the
    kernel whose first-order matrix spreads the object less: ``|det A| object_half_width**2``
    against ``|det B| half_angle**2``, where A and B are the end position per start position
    and per start momentum.

    The amplitude of a kernel is the square root of a determinant of the ray map. Each
    eigenvalue gets its own square root, which counts the foci a ray has crossed. This holds
    in the rotating frame of the series ray, where a round column has no rotation.

    The integration step follows the fastest oscillation of the integrand, with
    :data:`SAMPLES_PER_FASTEST_CYCLE` samples per cycle. Near an image plane the phase of the
    integrand changes with the momentum at the rate of the start point of the joining ray,
    and near a diffraction plane it changes with the object point at the rate of the start
    momentum. The function solves the joining rays on a coarse grid of pairs to find the
    largest of these, so the aberrations are included. A pair of points with
    no joining ray adds nothing, and the function warns how many pairs had none.
    """
    wavelength = energy2wavelength(mapping.voltage)
    wavenumber = 2 * np.pi / wavelength
    object_wave = np.asarray(object_wave, dtype=complex)
    rows, columns = object_wave.shape
    if float(object_grid.rotation) != 0.0:
        raise ValueError("The object grid must not be rotated.")
    object_x, object_y = (np.asarray(axis, dtype=float) for axis in object_grid.coords_1d)
    step_x, step_y = abs(object_x[1] - object_x[0]), abs(object_y[1] - object_y[0])
    object_reach = max(np.max(np.abs(object_x)), np.max(np.abs(object_y)))

    turn_back = np.array(
        [[np.cos(mapping.frame_angle), np.sin(mapping.frame_angle)],
         [-np.sin(mapping.frame_angle), np.cos(mapping.frame_angle)]]
    )
    detector_points = jnp.array(np.asarray(detector.coords) @ turn_back.T)
    detector_reach = float(np.max(np.abs(detector_points)))
    max_miss = MAX_MISS_PER_PIXEL * float(np.min(np.abs(np.asarray(detector.pixel_size))))

    matrix = np.asarray(mapping.matrix)
    position_per_object, position_per_momentum = matrix[:2, :2], matrix[:2, 2:]
    spread_by_object = abs(np.linalg.det(position_per_object)) * mapping.object_half_width**2
    spread_by_angle = abs(np.linalg.det(position_per_momentum)) * mapping.half_angle**2
    corners = np.array([[a, b, c, d] for a in (-1, 1) for b in (-1, 1)
                        for c in (-1, 1) for d in (-1, 1)], dtype=float)

    probe_stride = max(1, detector_points.shape[0] // SAMPLING_PROBE_POINTS**2)
    probe_detector_points = detector_points[::probe_stride]

    if spread_by_object >= spread_by_angle:
        first_order_start_points = np.linalg.solve(
            position_per_object,
            (corners[:, :2] * detector_reach
             - corners[:, 2:] * mapping.half_angle @ position_per_momentum.T).T,
        )
        probe_momenta = _square_points(
            *(np.linspace(-mapping.half_angle, mapping.half_angle, SAMPLING_PROBE_POINTS),) * 2
        )
        farthest_start_point = max(
            float(np.max(np.abs(first_order_start_points))),
            _largest_solved_value(
                lambda momentum, xy_detector: _object_point(mapping, momentum, xy_detector),
                lambda momentum, xy_object: mapping(jnp.concatenate([xy_object, momentum]))[:2],
                probe_momenta,
                probe_detector_points,
                max_miss,
            ),
        )
        fastest_cycle = wavelength / (farthest_start_point + object_reach)
        momentum_axis, momentum_step = _odd_axis(
            mapping.half_angle, fastest_cycle / SAMPLES_PER_FASTEST_CYCLE
        )
        to_momentum_x = np.exp(-1j * wavenumber * momentum_axis[:, None] * object_x[None, :])
        to_momentum_y = np.exp(-1j * wavenumber * momentum_axis[:, None] * object_y[None, :])
        plane_wave_content = (to_momentum_x @ object_wave.T @ to_momentum_y.T) * (
            step_x * step_y / wavelength**2
        )
        weights = end_corrected_weights(momentum_axis.size, momentum_step)
        waves, unjoined = _sum_over_pairs(
            lambda momentum, xy_detector: _mixed_kernel(
                mapping, momentum, xy_detector, wavenumber
            ),
            _square_points(momentum_axis, momentum_axis),
            jnp.array((plane_wave_content * np.outer(weights, weights)).ravel()),
            detector_points,
            max_miss,
        )
        pairs = momentum_axis.size**2 * detector_points.shape[0]
    else:
        first_order_momenta = np.linalg.solve(
            position_per_momentum,
            (corners[:, :2] * detector_reach
             - corners[:, 2:] * object_reach @ position_per_object.T).T,
        )
        probe_object_points = _square_points(
            *(np.linspace(-object_reach, object_reach, SAMPLING_PROBE_POINTS),) * 2
        )
        steepest_momentum = max(
            float(np.max(np.abs(first_order_momenta))),
            _largest_solved_value(
                lambda xy_object, xy_detector: _start_momentum(mapping, xy_object, xy_detector),
                lambda xy_object, momentum: mapping(jnp.concatenate([xy_object, momentum]))[:2],
                probe_object_points,
                probe_detector_points,
                max_miss,
            ),
        )
        fastest_cycle = wavelength / (steepest_momentum + mapping.half_angle)
        if max(step_x, step_y) > fastest_cycle / SAMPLES_PER_FASTEST_CYCLE:
            raise ValueError(
                f"The object pixels of {max(step_x, step_y):.3g} m are too coarse for this "
                f"detector. The point kernel needs at most "
                f"{fastest_cycle / SAMPLES_PER_FASTEST_CYCLE:.3g} m."
            )
        weights = np.outer(end_corrected_weights(columns, step_x),
                           end_corrected_weights(rows, step_y))
        waves, unjoined = _sum_over_pairs(
            lambda xy_object, xy_detector: _point_kernel(
                mapping, xy_object, xy_detector, wavenumber, wavelength
            ),
            _square_points(object_x, object_y),
            jnp.array((object_wave.T * weights).ravel()),
            detector_points,
            max_miss,
        )
        pairs = columns * rows * detector_points.shape[0]

    if unjoined:
        warnings.warn(
            f"{unjoined} of {pairs} pairs of points have no joining ray, as near a caustic. "
            "They add nothing to the image.",
            stacklevel=2,
        )
    return waves.reshape(tuple(detector.shape))
