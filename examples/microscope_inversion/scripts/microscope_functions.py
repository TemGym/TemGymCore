"""Functions that more than one microscope script needs.

`record_lens_changes.py` and `centre_beam.py` both find the beam in a SightX frame. Every
alignment script sets its setting with `align_setting`: a test change shows the error, a 3 x 3
grid of the setting and a fit give the setting where the error is zero, and a saved calibration
makes later runs short. `record_rulers.py` and `calibrate_cla2_tilt.py` both measure a gold
film's rings. The notebooks in notebooks/checks/ run the scripts with run_script_quietly. These
functions live here once (rule 5 of the pyjem skill). The file
has plain functions and no state. Each function that handles the microscope takes the monitor first.
"""

import contextlib
import io
import json
import runpy
import time
from pathlib import Path

import numpy as np
from jemwrap.control import read_value, set_value, take_frame

# One DAC unit along x or along y. A change of a deflector or a balance is a number of units times
# one of these, such as 100 * X.
X, Y = np.array([1, 0]), np.array([0, 1])
# The trial kicks of the centring deflector that measure how it moves the beam (centre_beam). On
# the fitted model of notebook 2, 20 units of CLA1 move the beam about 20 px at X120k and 90 px at
# X500k (neoarm_response.json). The value is a choice.
CENTRING_TRIAL_DAC = 20
# A trial kick doubles while it moves the beam less than this, up to LARGEST_TRIAL_DAC. The values
# are choices.
SMALLEST_TRIAL_MOVE_PX = 2.0
LARGEST_TRIAL_DAC = 8192
# A frame holds a beam where its brightest pixel is this many noise widths above the median. A frame
# of the simulated SightX with no beam peaks 5 noise widths above the median. The cut for the beam
# pixels is also at least BEAM_CUT_NOISE noise widths. This cut keeps noise at the edge out of the
# beam.
SMALLEST_BEAM_NOISE = 15
BEAM_CUT_NOISE = 5
# The SightX frame at binning 4, in rows and columns of pixels, as in the recordings on the real
# NEOARM.
FRAME_SHAPE = (479, 479)
# The border of the frame where find_beam measures the background and the noise.
BORDER_PX = 10
# A whole beam has at least this many beam pixels per square pixel of sigma_x * sigma_y. These are
# its rms widths along its own axes. A round or elliptical beam has about 10 (a Gaussian, cut at a
# fifth of its peak) to 12.6 (a uniform disc). A beam spread over the whole frame gives scattered
# bright pixels, and these have far fewer (a rehearsal on the simulated NEOARM).
BEAM_PIXELS_PER_RMS2 = 3


def check_binning(monitor):
    """Stop the script unless the SightX gives frames of FRAME_SHAPE, its binning 4.

    Every pixel number of these scripts and of neoarm_response.json holds at binning 4.
    """
    shape = take_frame(monitor).shape
    if shape != FRAME_SHAPE:
        raise SystemExit(f"set the SightX binning to 4: the frames are {shape}, not {FRAME_SHAPE}")


def beam_pixels(frame):
    """Return the beam's pixels (signal above the background, zero elsewhere) and the frame's noise.

    A pixel is in the beam when it exceeds the median of the border by a fifth of the peak.
    """
    border = np.concatenate(
        [
            frame[:BORDER_PX].ravel(),
            frame[-BORDER_PX:].ravel(),
            frame[:, :BORDER_PX].ravel(),
            frame[:, -BORDER_PX:].ravel(),
        ]
    )
    background = np.median(border)
    # 1.4826 times the median distance from the median is the standard deviation of normal noise.
    # A frame of whole counts with a flat border gives no width, so one count is the least.
    noise = max(1.4826 * np.median(np.abs(border - background)), 1.0)
    signal = frame.astype(float) - background
    # A hot pixel or an X-ray spike is one pixel, brighter than all four of its neighbours. It takes
    # the value of its brightest neighbour, so that it neither sets the cut nor counts as a beam.
    padded = np.pad(signal, 1, mode="edge")
    brightest_neighbour = np.maximum.reduce(
        [padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]]
    )
    signal = np.minimum(signal, brightest_neighbour)
    cut = max(0.2 * signal.max(), BEAM_CUT_NOISE * noise)
    return np.where(signal > cut, signal, 0.0), noise


def find_beam(frame):
    """Return where the beam's centre is on the SightX (x, y, from the middle) and its rms radius.

    All in px. A beam that the edge cuts, or that spreads too wide, gives NaN and an infinite
    radius. A frame with no light gives NaN for all three.
    """
    beam, noise = beam_pixels(frame)
    if beam.max() < SMALLEST_BEAM_NOISE * noise:
        return np.nan, np.nan, np.nan
    rows, columns = np.indices(frame.shape)
    total = beam.sum()
    x = (columns * beam).sum() / total
    y = (rows * beam).sum() / total
    sxx = ((columns - x) ** 2 * beam).sum() / total
    syy = ((rows - y) ** 2 * beam).sum() / total
    sxy = ((columns - x) * (rows - y) * beam).sum() / total
    rms = np.sqrt((sxx + syy) / 2)
    # An astigmatic beam near its crossover is a line. The square root of the determinant is
    # sigma_x * sigma_y along the line and across it, so a thin line still counts as whole.
    sigma_x_sigma_y = np.sqrt(max(sxx * syy - sxy**2, 0.0))
    touches_edge = beam[[0, -1], :].any() or beam[:, [0, -1]].any()
    if touches_edge or np.count_nonzero(beam) < BEAM_PIXELS_PER_RMS2 * sigma_x_sigma_y:
        return np.nan, np.nan, np.inf
    # The middle of a frame of 479 pixels is pixel 239.
    return x - (frame.shape[1] - 1) / 2, y - (frame.shape[0] - 1) / 2, rms


def beam_shape(frame):
    """Return the beam's ellipticity (e1, e2) from its second moments, or NaN without a whole beam.

    A round beam has (0, 0), a line along x has (1, 0), a line along x = y has (0, 1).
    """
    x, y, _ = find_beam(frame)
    if np.isnan(x):
        return np.array([np.nan, np.nan])
    beam, _ = beam_pixels(frame)
    rows, columns = np.indices(frame.shape)
    dx = columns - (frame.shape[1] - 1) / 2 - x
    dy = rows - (frame.shape[0] - 1) / 2 - y
    sxx, syy, sxy = ((dx * dx * beam).sum(), (dy * dy * beam).sum(), (dx * dy * beam).sum())
    return np.array([sxx - syy, 2 * sxy]) / (sxx + syy)


WOBBLE_FRACTIONS = np.array([-1.0, -0.5, 0.5, 1.0])
WOBBLE_POWERS = np.column_stack([WOBBLE_FRACTIONS, WOBBLE_FRACTIONS**2, WOBBLE_FRACTIONS**3])
LARGEST_WOBBLE_OFFSET_PX = 40

GRID_STEPS = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
SEARCH_EDGE_STEPS = 3
DOWNHILL_ITERATIONS = 50
SETTLED_STEPS = 1e-3
MAX_GRIDS = 8
NOISE_WIDTHS = 3
CALIBRATED_STEPS = 3
SMALLEST_NOISE = 1e-3


def set_and_wait(monitor, setting, value, settle_s):
    """Set a value, such as deflectors.CLA2 to (32768, 32768), print it and wait settle_s."""
    value = tuple(int(v) for v in value)
    print(f"{setting.split('.')[-1]} -> {value}")
    set_value(monitor, setting, value)
    time.sleep(settle_s)


def measure_beam_offsets_under_wobble(monitor, wobbler, wobble_dac, settle_s):
    """Set CLA2 (or CLA1) to WOBBLE_FRACTIONS of wobble_dac from rest, along x and then along y.

    Return how far the beam lies from rest on the SightX (px), shape (x or y, 4, 2). Frames at
    rest before and after take out a steady drift.
    """
    rest = np.array(read_value(monitor, f"deflectors.{wobbler}"), dtype=int)
    offsets_px = np.full((2, len(WOBBLE_FRACTIONS), 2), np.nan)

    for i, direction in enumerate((X, Y)):
        centre_before = np.array(find_beam(take_frame(monitor))[:2])
        centres = []
        for fraction in WOBBLE_FRACTIONS:
            wobbled = rest + np.round(fraction * wobble_dac) * direction
            set_and_wait(monitor, f"deflectors.{wobbler}", wobbled, settle_s)
            centres.append(find_beam(take_frame(monitor))[:2])
        set_and_wait(monitor, f"deflectors.{wobbler}", rest, settle_s)
        centre_after = np.array(find_beam(take_frame(monitor))[:2])

        frame_times = np.arange(1, len(WOBBLE_FRACTIONS) + 1) / (len(WOBBLE_FRACTIONS) + 1)
        centres_at_rest = centre_before + np.outer(frame_times, centre_after - centre_before)
        offsets_px[i] = np.array(centres) - centres_at_rest

    return offsets_px


def split_by_wobble_power(offsets_px):
    """Split the beam's offsets into parts in proportion to the wobble, its square and its cube.

    Each part is its offset on the SightX at the full wobble (px), shape (3, x or y, 2).
    """
    along_fractions = offsets_px.transpose(1, 0, 2).reshape(len(WOBBLE_FRACTIONS), 4)
    parts_px = np.linalg.lstsq(WOBBLE_POWERS, along_fractions, rcond=None)[0]
    return parts_px.reshape(3, 2, 2)


def find_wobble_size(monitor, wobbler, first_dac, largest_dac, settle_s):
    """Double the wobble of CLA2 (or CLA1) from first_dac units until the beam lies
    LARGEST_WOBBLE_OFFSET_PX from rest on the SightX, up to largest_dac units.
    """
    wobble_dac = first_dac
    while True:
        offsets_px = measure_beam_offsets_under_wobble(monitor, wobbler, wobble_dac, settle_s)
        if np.isnan(offsets_px).any():
            if wobble_dac == first_dac:
                raise RuntimeError(f"{wobbler} ± {first_dac} units takes the beam off the SightX")
            return wobble_dac // 4
        largest_offset_px = np.hypot(*offsets_px.reshape(-1, 2).T).max()
        if largest_offset_px >= LARGEST_WOBBLE_OFFSET_PX or 2 * wobble_dac > largest_dac:
            return wobble_dac
        wobble_dac *= 2


def build_polynomial(steps, curved):
    """Return the columns 1, u, v (and u², uv, v² if curved) for grid steps (u, v)."""
    u, v = steps[:, 0], steps[:, 1]
    columns = [np.ones_like(u), u, v]
    if curved:
        columns += [u**2, u * v, v**2]
    return np.column_stack(columns)


def build_polynomial_slopes(step, curved):
    """Return how build_polynomial changes with u and with v at one grid step (u, v)."""
    u, v = step
    along_u = [0.0, 1.0, 0.0] + ([2 * u, v, 0.0] if curved else [])
    along_v = [0.0, 0.0, 1.0] + ([0.0, u, 2 * v] if curved else [])
    return np.array([along_u, along_v])


def set_keeping_beam_centred(
    monitor, setting, value, step_dac, centring, response, settle_s, approach_dac=0,
    largest_value=65535,
):
    """Set a value, such as deflectors.TiltBal to (26000, 25000), in steps of at most step_dac.

    CLA1 (or PLA) centres the beam after each step. A step that loses the beam goes back and
    halves. With approach_dac the value comes from approach_dac below, for a drive with backlash.
    """
    current = np.array(read_value(monitor, setting), dtype=int)
    target = np.asarray(value, dtype=int)
    step_dac = np.array(step_dac, dtype=int)
    if (target - approach_dac < 0).any() or (target > largest_value).any():
        raise RuntimeError(f"{setting} {tuple(target)} lies outside 0 to {largest_value}")

    for goal in (target - approach_dac, target) if approach_dac else (target,):
        while (current != goal).any():
            stepped = current + np.clip(goal - current, -step_dac, step_dac)
            set_and_wait(monitor, setting, stepped, settle_s)
            if centring is None:
                current = stepped
                continue
            try:
                centre_beam(monitor, centring, CENTRING_TRIAL_DAC, settle_s, response)
            except RuntimeError:
                set_and_wait(monitor, setting, current, settle_s)
                if (step_dac <= 1).all():
                    raise RuntimeError(f"one unit of {setting} takes the beam off the SightX")
                step_dac = np.maximum(step_dac // 2, 1)
                continue
            current = stepped


def find_steps(
    monitor, setting, measure, at_start, first_dac, largest_dac, clear_change, set_setting,
    flat_is_fine=False,
):
    """Double a step of the setting from first_dac units, along x and then along y, until the
    measured response changes by clear_change, or one step before it is lost. Return both steps.
    With flat_is_fine, a response that stays flat up to largest_dac keeps the largest step.
    """
    start = np.array(read_value(monitor, setting), dtype=int)
    steps_dac = []
    for axis, direction in (("x", X), ("y", Y)):
        step_dac = first_dac
        while True:
            set_setting(start + step_dac * direction, (step_dac, step_dac))
            change = np.linalg.norm(measure() - at_start)
            if np.isnan(change):
                if step_dac == first_dac:
                    set_setting(start, (step_dac, step_dac))
                    raise RuntimeError(f"{first_dac} units of {setting} lose the response")
                step_dac //= 2
                break
            if change >= clear_change:
                break
            if 2 * step_dac > largest_dac:
                if flat_is_fine:
                    break
                set_setting(start, (step_dac, step_dac))
                raise RuntimeError(
                    f"{step_dac} units of {setting} along {axis} change the response only "
                    f"{change:.3g}"
                )
            step_dac *= 2
        set_setting(start, (step_dac, step_dac))
        steps_dac.append(step_dac)
    return np.array(steps_dac)


def fit_grid(responses, noise, always_curved=False):
    """Fit the responses at GRID_STEPS with a plane, or a curved surface when the plane misses
    them by more than NOISE_WIDTHS noise widths. Return the coefficients, curved, the misfit.
    """
    kept = ~np.isnan(responses).any(axis=1)
    if kept.sum() < 6:
        raise RuntimeError(f"the beam left the SightX at {9 - kept.sum()} of the 9 grid points")
    for curved in (True,) if always_curved else (False, True):
        polynomial = build_polynomial(GRID_STEPS[kept], curved)
        coefficients = np.linalg.lstsq(polynomial, responses[kept], rcond=None)[0]
        misfit = np.sqrt(np.mean((polynomial @ coefficients - responses[kept]) ** 2))
        if misfit < NOISE_WIDTHS * noise or kept.sum() < 9:
            break
    return coefficients, curved, misfit


def find_zero_of_fit(responses, coefficients, curved):
    """Follow the fit downhill from the grid point with the smallest response, and return the
    grid step where the fitted response is zero (or smallest), within SEARCH_EDGE_STEPS.
    """
    def predict(step):
        return build_polynomial(step[None], curved)[0] @ coefficients

    sizes = np.where(np.isnan(responses).any(axis=1), np.inf, np.linalg.norm(responses, axis=1))
    step = GRID_STEPS[np.argmin(sizes)].astype(float)
    best_step = step
    for _ in range(DOWNHILL_ITERATIONS):
        slopes = build_polynomial_slopes(step, curved) @ coefficients
        change = np.linalg.lstsq(slopes.T, -predict(step), rcond=None)[0]
        step = np.clip(step + change, -SEARCH_EDGE_STEPS, SEARCH_EDGE_STEPS)
        if np.linalg.norm(predict(step)) < np.linalg.norm(predict(best_step)):
            best_step = step
        if np.abs(change).max() < SETTLED_STEPS:
            break
    return best_step


def find_smallest_of_fit(responses, coefficients):
    """Return the grid step where a curved fit of one number is smallest, within the edge."""
    _, gu, gv, guu, guv, gvv = coefficients[:, 0]
    curvature = np.array([[2 * guu, guv], [guv, 2 * gvv]])
    if np.linalg.eigvalsh(curvature).min() <= 0:
        return GRID_STEPS[np.nanargmin(responses[:, 0])].astype(float)
    return np.clip(np.linalg.solve(curvature, [-gu, -gv]), -SEARCH_EDGE_STEPS, SEARCH_EDGE_STEPS)


def split_what_is_left(left, response_per_dac):
    """Split what is left of the response into the part the setting can change and the rest."""
    changeable = response_per_dac @ np.linalg.lstsq(response_per_dac, left, rcond=None)[0]
    return changeable, left - changeable


def find_limit_of_what_is_left(noise, response_per_dac):
    """Return what may be left: NOISE_WIDTHS noise widths, plus half a DAC unit's change.

    The part a setting of x and y can change has two numbers, so its noise is noise * sqrt(2).
    """
    return NOISE_WIDTHS * noise * np.sqrt(2) + 0.5 * np.linalg.norm(response_per_dac, 2)


def print_value_and_what_is_left(name, value, changeable, unchangeable, limit, noise):
    """Print the value set and what is left of the response, against its limit."""
    verdict = "within" if np.linalg.norm(changeable) < limit else "beyond"
    rest = np.linalg.norm(unchangeable)
    print(f"{name} now {tuple(int(v) for v in value)}: {np.linalg.norm(changeable):.3g} left, "
          f"{verdict} the limit {limit:.3g}"
          + (f", and {rest:.3g} that {name} does not change" if rest > noise else ""))


def find_calibration_file(simulated):
    """Return the file of saved calibrations, one for the simulated and one for the real NEOARM."""
    name = "alignment_calibration_simulated.json" if simulated else "alignment_calibration.json"
    return Path(__file__).parent / "output" / name


def align_setting(
    monitor, setting, measure, *, first_dac, largest_dac, clear_change, settle_s,
    centring=None, centring_trial_dac=CENTRING_TRIAL_DAC, approach_dac=0, largest_value=65535,
    smallest=False, calibration=None, name=None,
):
    """Set a value of x and y, such as deflectors.TiltBal, where measure() is zero.

    With smallest, measure() gives one number to make smallest. calibration is a dict of a saved
    step and matrix: with it, up to CALIBRATED_STEPS measurements replace the grid.
    """
    name = name or setting.split(".")[-1]
    response = centre_beam(monitor, centring, centring_trial_dac, settle_s) if centring else None

    def set_setting(value, step_dac):
        set_keeping_beam_centred(
            monitor, setting, value, step_dac, centring, response, settle_s, approach_dac,
            largest_value,
        )

    first, second = measure(), measure()
    if np.isnan(first).any() or np.isnan(second).any():
        raise RuntimeError(f"no response to measure before {name} changes")
    noise = max(np.sqrt(np.mean((first - second) ** 2) / 2), SMALLEST_NOISE)
    start = np.array(read_value(monitor, setting), dtype=int)

    if calibration is not None and not smallest:
        matrix = np.array(calibration["response_per_dac"])
        largest_jump_dac = SEARCH_EDGE_STEPS * np.array(calibration["steps_dac"])
        target, left = start, (first + second) / 2
        for _ in range(CALIBRATED_STEPS):
            target = target - np.round(np.linalg.lstsq(matrix, left, rcond=None)[0]).astype(int)
            if (np.abs(target - start) > largest_jump_dac).any():
                break
            set_setting(target, calibration["steps_dac"])
            left = measure()
            if np.isnan(left).any():
                break
            changeable, unchangeable = split_what_is_left(left, matrix)
            limit = find_limit_of_what_is_left(noise, matrix)
            if np.linalg.norm(changeable) < limit:
                print(f"{name}: from the saved calibration")
                print_value_and_what_is_left(name, target, changeable, unchangeable, limit, noise)
                return changeable, calibration
        print(f"{name}: the saved calibration misses, a new grid follows")
        set_setting(start, calibration["steps_dac"])

    steps_dac = find_steps(
        monitor, setting, measure, (first + second) / 2, first_dac, largest_dac, clear_change,
        set_setting, smallest,
    )
    grid_centre = start
    for _ in range(MAX_GRIDS):
        responses = np.array([np.full(len(first), np.nan)] * len(GRID_STEPS))
        for k, grid_step in enumerate(GRID_STEPS):
            set_setting(grid_centre + steps_dac * grid_step, steps_dac)
            responses[k] = measure()
        coefficients, curved, misfit = fit_grid(responses, noise, always_curved=smallest)
        if smallest:
            zero_step = find_smallest_of_fit(responses, coefficients)
        else:
            zero_step = find_zero_of_fit(responses, coefficients, curved)
        fitted_steps_dac = steps_dac
        target = grid_centre + np.round(zero_step * steps_dac).astype(int)
        grid_centre = target
        if np.abs(zero_step).max() >= 0.99 * SEARCH_EDGE_STEPS:
            continue

        set_setting(target, steps_dac)
        left = measure()
        if smallest:
            break
        noise = max(noise, misfit)
        response_per_dac = coefficients[1:3].T / fitted_steps_dac
        changeable, unchangeable = split_what_is_left(left, response_per_dac)
        limit = find_limit_of_what_is_left(noise, response_per_dac)
        if np.linalg.norm(changeable) < limit:
            break
        steps_dac = np.maximum(steps_dac // 2, 1)
    else:
        set_setting(start, steps_dac)
        raise RuntimeError(f"{name} did not reach its limit in {MAX_GRIDS} grids")

    shape = "curved" if curved else "plane"
    print(f"{name}: steps {tuple(int(v) for v in fitted_steps_dac)}, {shape} fit misses "
          f"{misfit:.3g}, noise {noise:.3g}")
    if smallest:
        print(f"{name} now {tuple(int(v) for v in target)}: {left[0]:.3g} at its smallest")
        return left, None
    print_value_and_what_is_left(name, target, changeable, unchangeable, limit, noise)
    calibration = {
        "steps_dac": [int(v) for v in fitted_steps_dac],
        "response_per_dac": response_per_dac.tolist(),
        "noise": float(noise),
    }
    return changeable, calibration


CLEAR_CHANGE_NOISE_WIDTHS = 10
APPROACH_FROM_BELOW_DAC = {"lens": 2000, "apertures": 50}
MAX_CONTROL_VALUE = {"apertures.position": 4095}
CONSOLE_NAMES = {"apertures.position": "Apt3"}


def set_control(monitor, control, value, step_dac, centre_with, centre_response, settle_s):
    """Set a control, such as TiltBal, in steps of at most step_dac DAC units.

    Lenses and apertures come from below. With centre_with, such as CLA1, the beam is centred.
    """
    set_keeping_beam_centred(
        monitor, control, value, step_dac, centre_with, centre_response, settle_s,
        APPROACH_FROM_BELOW_DAC.get(control.split(".")[0], 0),
        MAX_CONTROL_VALUE.get(control, 65535),
    )


def set_perturbed(monitor, perturbing, value, settle_s):
    """Set the perturbed control, such as CLA2, CL3 or the spot size. A lens comes from below."""
    if perturbing.startswith("lens."):
        set_lens_from_below(monitor, perturbing.split(".")[1], int(value), settle_s)
    elif np.size(value) == 1:
        print(f"{perturbing.split('.')[-1]} -> {int(value)}")
        set_value(monitor, perturbing, int(value))
        time.sleep(settle_s)
    else:
        set_and_wait(monitor, perturbing, value, settle_s)


def measure_beam_shift_per_unit(monitor, perturbing, values, settle_s):
    """Set a control, such as CLA2, to each of values and fit the beam centres with a plane.

    Return the plane's slopes (px per unit), from the values that keep the beam on the SightX.
    """
    at_rest = read_value(monitor, perturbing)
    before = np.array(find_beam(take_frame(monitor))[:2])
    centres_px = []
    for value in values:
        set_perturbed(monitor, perturbing, value, settle_s)
        centres_px.append(find_beam(take_frame(monitor))[:2])
    set_perturbed(monitor, perturbing, at_rest, settle_s)
    after = np.array(find_beam(take_frame(monitor))[:2])
    frame_times = np.arange(1, len(values) + 1) / (len(values) + 1)
    centres_px = np.array(centres_px) - (before + np.outer(frame_times, after - before))
    from_rest = np.array(values, dtype=float).reshape(len(values), -1) - np.atleast_1d(at_rest)
    plane = np.column_stack([np.ones(len(values)), from_rest])
    kept = ~np.isnan(centres_px).any(axis=1)
    if kept.sum() <= plane.shape[1]:
        return np.full(2 * from_rest.shape[1], np.nan)
    return np.linalg.lstsq(plane[kept], centres_px[kept], rcond=None)[0][1:].ravel()


def find_perturbation(monitor, perturbing, settle_s):
    """Double a grid of a control, such as CLA2, from 1 DAC unit until the beam shifts
    LARGEST_WOBBLE_OFFSET_PX on the SightX across it. Return the grid, from the present value.
    """
    at_rest = np.array(read_value(monitor, perturbing), dtype=int)
    grid = GRID_STEPS if at_rest.size == 2 else np.array([-1, 0, 1])
    size_dac = 1
    while True:
        values = at_rest + size_dac * grid
        slopes = measure_beam_shift_per_unit(monitor, perturbing, values, settle_s)
        if np.isnan(slopes).any():
            if size_dac == 1:
                raise RuntimeError(f"1 unit of {perturbing} takes the beam off the SightX")
            return size_dac // 2 * grid
        if np.abs(slopes).max() * size_dac >= LARGEST_WOBBLE_OFFSET_PX or size_dac >= 16384:
            return size_dac * grid
        size_dac *= 2


def align(monitor, control, *, perturbing, calibration=None, centre_with=None, settle_s=0.2):
    """Adjust a control until perturbing a second one leaves the beam centre in place.

    For tilt balance, TiltBal is adjusted while CLA2 is perturbed. Return the new TiltBal and a
    calibration, which a later run passes back to jump there with up to CALIBRATED_STEPS frames.
    """
    name = CONSOLE_NAMES.get(control, control.split(".")[-1])
    centre_response = (centre_beam(monitor, centre_with, CENTRING_TRIAL_DAC, settle_s)
                       if centre_with else None)
    if calibration is None:
        perturbation_dac = find_perturbation(monitor, perturbing, settle_s)
    else:
        perturbation_dac = np.array(calibration["perturbation_dac"])
    values = np.array(read_value(monitor, perturbing), dtype=int) + perturbation_dac
    first = measure_beam_shift_per_unit(monitor, perturbing, values, settle_s)
    second = measure_beam_shift_per_unit(monitor, perturbing, values, settle_s)
    if np.isnan(first).any() or np.isnan(second).any():
        raise RuntimeError(f"no beam shift to measure before {name} changes")
    noise = max(np.sqrt(np.mean((first - second) ** 2) / 2), SMALLEST_NOISE)
    start_dac = np.array(read_value(monitor, control), dtype=int)

    if calibration is not None:
        slopes_per_dac = np.array(calibration["response_per_dac"])
        step_dac = np.array(calibration["steps_dac"])
        target_dac, left = start_dac, (first + second) / 2
        for _ in range(CALIBRATED_STEPS):
            target_dac = target_dac - np.round(
                np.linalg.lstsq(slopes_per_dac, left, rcond=None)[0]).astype(int)
            if (np.abs(target_dac - start_dac) > SEARCH_EDGE_STEPS * step_dac).any():
                break
            set_control(monitor, control, target_dac, step_dac, centre_with, centre_response,
                        settle_s)
            left = measure_beam_shift_per_unit(monitor, perturbing, values, settle_s)
            if np.isnan(left).any():
                break
            changeable, unchangeable = split_what_is_left(left, slopes_per_dac)
            limit = find_limit_of_what_is_left(noise, slopes_per_dac)
            if np.linalg.norm(changeable) < limit:
                print(f"{name}: from the saved calibration")
                print_value_and_what_is_left(name, target_dac, changeable, unchangeable, limit,
                                             noise)
                return target_dac, calibration
        print(f"{name}: the saved calibration misses, a new grid follows")
        set_control(monitor, control, start_dac, step_dac, centre_with, centre_response, settle_s)
    else:
        steps_dac = []
        for direction in (X, Y):
            step_dac = 1
            while True:
                set_control(monitor, control, start_dac + step_dac * direction, step_dac,
                            centre_with, centre_response, settle_s)
                slopes = measure_beam_shift_per_unit(monitor, perturbing, values, settle_s)
                if np.isnan(slopes).any():
                    step_dac = max(step_dac // 2, 1)
                    break
                if np.linalg.norm(slopes - first) >= CLEAR_CHANGE_NOISE_WIDTHS * noise:
                    break
                if 2 * step_dac > MAX_CONTROL_VALUE.get(control, 65535) // 4:
                    raise RuntimeError(
                        f"{step_dac} units of {name} change the beam shift too little")
                step_dac *= 2
            set_control(monitor, control, start_dac, step_dac, centre_with, centre_response,
                        settle_s)
            steps_dac.append(step_dac)
        step_dac = np.array(steps_dac)

    middle_dac = start_dac
    for _ in range(MAX_GRIDS):
        slopes = []
        for grid_step in GRID_STEPS:
            set_control(monitor, control, middle_dac + step_dac * grid_step, step_dac,
                        centre_with, centre_response, settle_s)
            slopes.append(measure_beam_shift_per_unit(monitor, perturbing, values, settle_s))
        slopes = np.array(slopes)
        coefficients, curved, misfit = fit_grid(slopes, noise)
        zero_step = find_zero_of_fit(slopes, coefficients, curved)
        middle_dac = middle_dac + np.round(zero_step * step_dac).astype(int)
        if np.abs(zero_step).max() >= 0.99 * SEARCH_EDGE_STEPS:
            continue
        set_control(monitor, control, middle_dac, step_dac, centre_with, centre_response,
                    settle_s)
        left = measure_beam_shift_per_unit(monitor, perturbing, values, settle_s)
        slopes_per_dac = coefficients[1:3].T / step_dac
        changeable, unchangeable = split_what_is_left(left, slopes_per_dac)
        limit = find_limit_of_what_is_left(max(noise, misfit), slopes_per_dac)
        print_value_and_what_is_left(name, middle_dac, changeable, unchangeable, limit, noise)
        if np.linalg.norm(changeable) < limit:
            return middle_dac, {
                "perturbation_dac": perturbation_dac.tolist(),
                "steps_dac": [int(v) for v in step_dac],
                "response_per_dac": slopes_per_dac.tolist(),
                "noise": float(max(noise, misfit)),
            }
        step_dac = np.maximum(step_dac // 2, 1)
    set_control(monitor, control, start_dac, step_dac, centre_with, centre_response, settle_s)
    raise RuntimeError(f"{name} did not reach its limit in {MAX_GRIDS} grids")


def load_calibration(path, name):
    """Return the saved calibration of one alignment, such as "TiltBal", or None."""
    if not path.exists():
        return None
    return json.loads(path.read_text()).get(name)


def save_calibration(path, name, calibration):
    """Save the calibration of one alignment, with today's date, beside the others in path."""
    saved = json.loads(path.read_text()) if path.exists() else {}
    saved[name] = calibration | {"date": time.strftime("%Y-%m-%d")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1))


def anode_oscillation(monitor, settle_s):
    """Run the anode (A2) wobbler for two frames and return how far the beam moves between them.

    In px, x and y. The simulated wobbler changes side at each frame. A real one may not keep step.
    """
    print("anode wobbler -> on")
    set_value(monitor, "gun.a2_wobbler", True)
    time.sleep(settle_s)
    one_side = np.array(find_beam(take_frame(monitor))[:2])
    other_side = np.array(find_beam(take_frame(monitor))[:2])
    print("anode wobbler -> off")
    set_value(monitor, "gun.a2_wobbler", False)
    time.sleep(settle_s)
    return one_side - other_side


def centre_beam(monitor, deflector, trial_dac, settle_s, response=None):
    """Bring the beam to the middle of the SightX with ``deflector``, such as CLA1.

    Two trial kicks measure how the deflector moves the beam, unless ``response`` (px per DAC unit,
    from an earlier call) is given. Return the response.
    """
    value = np.array(read_value(monitor, f"deflectors.{deflector}"), dtype=int)
    beam_before = np.array(find_beam(take_frame(monitor))[:2])
    if np.isnan(beam_before).any():
        raise RuntimeError(f"no whole beam on the SightX before centring with {deflector}")
    if response is not None:
        change = np.linalg.solve(np.array(response).T, -beam_before)
        centred = tuple(int(round(v)) for v in value + change)
        print(f"{deflector} -> {centred}")
        set_value(monitor, f"deflectors.{deflector}", centred)
        time.sleep(settle_s)
        return response
    response = []
    for direction in ((1, 0), (0, 1)):
        kick = trial_dac
        # A trial kick halves while it loses the beam and doubles while it moves the beam less
        # than SMALLEST_TRIAL_MOVE_PX. Once it lost the beam it does not grow again.
        lost_once = False
        while True:
            kicked = tuple(int(v) for v in value + kick * np.array(direction))
            print(f"{deflector} -> {kicked} (trial)")
            set_value(monitor, f"deflectors.{deflector}", kicked)
            time.sleep(settle_s)
            moved = np.array(find_beam(take_frame(monitor))[:2])
            if np.isnan(moved).any() and kick > 1:
                kick //= 2
                lost_once = True
            elif (
                not np.isnan(moved).any()
                and not lost_once
                and np.hypot(*(moved - beam_before)) < SMALLEST_TRIAL_MOVE_PX
                and kick < LARGEST_TRIAL_DAC
            ):
                kick *= 2
            else:
                break
        if np.isnan(moved).any():
            print(f"{deflector} -> {tuple(int(v) for v in value)}")
            set_value(monitor, f"deflectors.{deflector}", tuple(int(v) for v in value))
            raise RuntimeError(f"one unit of {deflector} takes the beam off the SightX")
        response.append((moved - beam_before) / kick)
    change = np.linalg.solve(np.array(response).T, -beam_before)
    centred = tuple(int(round(v)) for v in value + change)
    print(f"{deflector} -> {centred}")
    set_value(monitor, f"deflectors.{deflector}", centred)
    time.sleep(settle_s)
    return response


# feature_shift removes the light's slow variation across the frame before it compares two frames.
# It subtracts the frame blurred over this many pixels (rms). Only the specimen's edges remain. The
# grating's period is 35 px at MAG X30k on the simulated NEOARM. The value is a choice.
ILLUMINATION_BLUR_PX = 20.0


def feature_shift(first, second):
    """Return how far the specimen's features moved from ``first`` to ``second`` (x, y), in px.

    The cross-correlation of the two frames gives it. A shift of more than half the specimen's
    period looks like a smaller one.
    """
    rows, columns = first.shape
    # A multiplication of the frame's Fourier transform blurs the frame with a Gaussian.
    ky = np.fft.fftfreq(rows)[:, None]
    kx = np.fft.rfftfreq(columns)[None, :]
    blur = np.exp(-2 * (np.pi * ILLUMINATION_BLUR_PX) ** 2 * (kx**2 + ky**2))
    taper = np.outer(np.hanning(rows), np.hanning(columns))
    spectra = []
    for frame in (first, second):
        frame = frame.astype(float)
        edges = frame - np.fft.irfft2(np.fft.rfft2(frame) * blur, frame.shape)
        spectra.append(np.fft.rfft2(edges * taper))
    correlation = np.fft.fftshift(np.fft.irfft2(np.conj(spectra[0]) * spectra[1], first.shape))
    row, column = np.unravel_index(np.argmax(correlation), correlation.shape)
    # A parabola through the peak and its two neighbours, along each axis, places the peak between
    # pixels.
    offsets = []
    for before, peak, after in (
        correlation[row - 1 : row + 2, column],
        correlation[row, column - 1 : column + 2],
    ):
        offsets.append(0.5 * (before - after) / (before - 2 * peak + after))
    return column + offsets[1] - columns // 2, row + offsets[0] - rows // 2


def shifted(frame, shift_px):
    """Return ``frame`` with its features shifted by ``shift_px`` (x, y), in px, through its Fourier
    transform. The frame wraps round at its edges."""
    ky = np.fft.fftfreq(frame.shape[0])[:, None]
    kx = np.fft.fftfreq(frame.shape[1])[None, :]
    phase = np.exp(-2j * np.pi * (kx * shift_px[0] + ky * shift_px[1]))
    return np.real(np.fft.ifft2(np.fft.fft2(frame) * phase))


def image_shift(reference, frame):
    """Return how far the features of ``frame`` lie from those of ``reference`` (x, y), in px.

    feature_shift's taper pulls a large shift about 1.5 % towards zero. So the frame goes back by
    the first answer, and a second pass measures the small rest.
    """
    shift = np.array(feature_shift(reference, frame))
    return shift + np.array(feature_shift(reference, shifted(frame, -shift)))


def enter_mode(monitor, mode, settle_s):
    """Switch to function mode ``mode`` (0 MAG, 4 DIFF) and return its selector and PLA at entry.

    The console keeps a selector and a PLA value for each mode. leave_mode sets them back.
    """
    set_value(monitor, "eos.function_mode", mode)
    time.sleep(settle_s)
    return {
        "eos.current_mag_selector_id": int(read_value(monitor, "eos.current_mag_selector_id")),
        "deflectors.PLA": tuple(int(v) for v in read_value(monitor, "deflectors.PLA")),
    }


def leave_mode(monitor, mode, at_entry):
    """Set the selector and PLA of function mode ``mode`` back to ``at_entry``.

    None means that the script never entered the mode. Call it before reset_to_start, in a finally
    clause, because a failure here must not stop reset_to_start.
    """
    if at_entry is None or int(read_value(monitor, "eos.function_mode")) != mode:
        return
    for key, value in at_entry.items():
        print(f"{key} -> {value}, this mode's value at the start")
        set_value(monitor, key, value)


# Every lens comes to a value from this far below, as in record_lens_changes.py. The fitted model
# assumes that each lens has this history.
APPROACH_DAC = 2000


def set_lens_from_below(monitor, name, dac, settle_s):
    """Set lens ``name`` under free lens control to ``dac``, from APPROACH_DAC units below."""
    print(f"{name} -> {dac - APPROACH_DAC} -> {dac}")
    set_value(monitor, f"lens.{name}", int(dac) - APPROACH_DAC)
    set_value(monitor, f"lens.{name}", int(dac))
    time.sleep(settle_s)


def cl3_from_below(monitor, cl3_dac):
    """Take CL3 to APPROACH_DAC below ``cl3_dac``, its value at the start of a script.

    reset_to_start then brings CL3 back from below. The fitted model assumes that CL3 has this
    history. A direct drop from a higher value would bring CL3 from above.
    """
    below = int(cl3_dac) - APPROACH_DAC
    print(f"CL3 -> {below}")
    set_value(monitor, "lens.CL3", below)


# converge_beam raises CL3 from this far below the spot table's value, in steps of
# CONVERGE_STEP_DAC. On the simulated NEOARM the beam is smallest about 750 units below the table
# at spot size 5. At spot size 1 it is smallest about 1600 units above. The values are choices.
CONVERGE_FROM_DAC, CONVERGE_STEP_DAC = 1000, 250


def converge_beam(monitor, table_cl3_dac, settle_s):
    """Raise CL3 from below its spot table's value (DAC) until the beam is smallest. Return CL3.

    The beam's lit pixels fall as CL3 rises towards the crossover, also while the edge cuts it. An
    astigmatic beam is smallest as a line. CL3 stays at the value returned.
    """
    cl3_dac = table_cl3_dac - CONVERGE_FROM_DAC
    set_lens_from_below(monitor, "CL3", cl3_dac, settle_s)
    lit_px = np.count_nonzero(beam_pixels(take_frame(monitor))[0])
    while True:
        # A rise of CL3 brings it to the new value from below.
        print(f"CL3 -> {cl3_dac + CONVERGE_STEP_DAC}")
        set_value(monitor, "lens.CL3", cl3_dac + CONVERGE_STEP_DAC)
        time.sleep(settle_s)
        higher_lit_px = np.count_nonzero(beam_pixels(take_frame(monitor))[0])
        if not higher_lit_px < lit_px:
            set_lens_from_below(monitor, "CL3", cl3_dac, settle_s)
            return cl3_dac
        cl3_dac, lit_px = cl3_dac + CONVERGE_STEP_DAC, higher_lit_px


def search_for_beam(monitor, setting, step_dac, max_rings, settle_s):
    """Change ``setting`` (such as deflectors.CLA1) until a whole beam is on the SightX.

    The setting walks out on square rings of values ``step_dac`` apart, as an operator looks in
    widening circles. Without a beam it goes back and raises an error.
    """
    name = setting.split(".")[-1]
    value = np.array(read_value(monitor, setting), dtype=int)
    if not np.isnan(find_beam(take_frame(monitor))[0]):
        return
    for ring in range(1, max_rings + 1):
        for i in range(-ring, ring + 1):
            for j in range(-ring, ring + 1):
                if max(abs(i), abs(j)) != ring:
                    continue  # The search uses only the trial values on this ring.
                trial = tuple(int(v) for v in value + step_dac * np.array([i, j]))
                print(f"{name} -> {trial} (search)")
                set_value(monitor, setting, trial)
                time.sleep(settle_s)
                if not np.isnan(find_beam(take_frame(monitor))[0]):
                    return
    print(f"{name} -> {tuple(int(v) for v in value)}")
    set_value(monitor, setting, tuple(int(v) for v in value))
    raise RuntimeError(f"no beam within {max_rings} rings of {name} trial values")


def find_lost_beam(
    monitor, deflector, step_dac, max_rings, settle_s, trial_dac=CENTRING_TRIAL_DAC
):
    """Bring a beam that is off the SightX back to its middle with ``deflector``, such as CLA1.

    ``step_dac`` must be less than the SightX's width in DAC units.
    """
    if np.isnan(find_beam(take_frame(monitor))[0]):
        search_for_beam(monitor, f"deflectors.{deflector}", step_dac, max_rings, settle_s)
        centre_beam(monitor, deflector, trial_dac, settle_s)


def run_script_quietly(script):
    """Run the microscope script ``script`` (such as "tilt_balance.py") and return what it printed.

    A notebook that runs several scripts in turn shows only the lines it needs.
    """
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        runpy.run_path(str(Path(__file__).parent / script), run_name="__main__")
    return printed.getvalue()


# The gold film in DIFF: its direct beam and its rings. The gold ruler of record_rulers.py and
# calibrate_cla2_tilt.py both measure them.

# ring_radius leaves out DIRECT_BEAM_PX pixels about the direct beam. It compares the profile with
# rings of the widths RING_WIDTHS_PX (rms). On the simulated NEOARM at 80 cm, the smallest
# direct beam is about 15 px wide. The rings there are about 5 px wide. The values are choices.
DIRECT_BEAM_PX = 20
# A best match within EDGE_RADII steps of a quarter pixel from DIRECT_BEAM_PX is no ring. A wide
# direct beam falls off there and matches a ring at the inner edge best. The value is a choice.
EDGE_RADII = 8
RING_WIDTHS_PX = (2.0, 4.0, 6.0, 9.0)
# The ratios of the gold rings' radii (111, 200, 220) and their strengths, as in TemGym's
# PolycrystallineFilm.gold. A ratio is d(111) / d(hkl) for a cubic lattice. A strength is the
# multiplicity times a guess of the structure factor.
GOLD_RATIOS = (1.0, 2 / np.sqrt(3), np.sqrt(8 / 3))
GOLD_WEIGHTS = (8.0, 4.8, 6.0)

# The gold's 111 ring at 200 kV lies at the angle wavelength / d(111), about 10.65 mrad. The
# constants and gold's lattice constant are TemGym's, so that the script needs no TemGym. The
# wavelength is relativistic: h / p, with (pc)^2 = E (E + 2 m c^2) for the kinetic energy E.
PLANCK_J_S, ELECTRON_MASS_KG = 6.62607004e-34, 9.10938356e-31
ELEMENTARY_CHARGE_C, SPEED_OF_LIGHT_M_S = 1.6021766208e-19, 299792458.0
GOLD_LATTICE_M = 0.40782e-9
kinetic_energy_j = 200e3 * ELEMENTARY_CHARGE_C
rest_energy_j = ELECTRON_MASS_KG * SPEED_OF_LIGHT_M_S**2
momentum_kg_m_s = np.sqrt(kinetic_energy_j * (kinetic_energy_j + 2 * rest_energy_j))
momentum_kg_m_s /= SPEED_OF_LIGHT_M_S
GOLD_111_MRAD = float(PLANCK_J_S / momentum_kg_m_s / (GOLD_LATTICE_M / np.sqrt(3)) * 1e3)


def direct_beam(frame):
    """Return the centre (row, column) of the direct beam in a DIFF frame and its area in px.

    The direct beam is the largest patch of touching pixels at half the brightest pixel or more.
    Saturated diffracted spots of the gold can be as bright as the direct beam. They are smaller.
    """
    bright = frame >= 0.5 * frame.max()
    seen = np.zeros(frame.shape, bool)
    largest = []
    for first_pixel in zip(*np.nonzero(bright)):
        if seen[first_pixel]:
            continue
        # Walk through the pixels that touch the patch, side by side, until none is new.
        seen[first_pixel] = True
        patch, to_visit = [], [first_pixel]
        while to_visit:
            row, column = to_visit.pop()
            patch.append((row, column))
            sides = ((row + 1, column), (row - 1, column), (row, column + 1), (row, column - 1))
            for near in sides:
                inside = 0 <= near[0] < frame.shape[0] and 0 <= near[1] < frame.shape[1]
                if inside and bright[near] and not seen[near]:
                    seen[near] = True
                    to_visit.append(near)
        if len(patch) > len(largest):
            largest = patch
    rows, columns = np.array(largest).T
    counts = frame[rows, columns]
    centre = ((counts * rows).sum() / counts.sum(), (counts * columns).sum() / counts.sum())
    return centre, len(largest)


def ring_radius(frame, ratios, weights):
    """Return the radius (px) of a powder pattern's first ring about the direct beam, and the match.

    ``ratios`` and ``weights`` are the rings' radii over the first radius and their strengths. The
    match is the correlation of the radial profile with Gaussian rings, 1 for a perfect match.
    """
    frame = frame.astype(float)
    rows, columns = np.indices(frame.shape)
    (centre_row, centre_column), _ = direct_beam(frame)
    radius = np.hypot(rows - centre_row, columns - centre_column)
    counts = np.bincount(radius.astype(int).ravel())
    profile = np.bincount(radius.astype(int).ravel(), frame.ravel()) / np.maximum(counts, 1)
    # Circles of which at least a quarter lies on the frame, and none inside the direct beam.
    on_frame = counts / np.maximum(2 * np.pi * np.arange(len(counts)), 1)
    largest = int(np.flatnonzero(on_frame >= 0.25)[-1])
    # Bin r holds the pixels from r to r + 1 px from the centre. Its middle is r + 0.5.
    r = np.arange(DIRECT_BEAM_PX, largest) + 0.5
    observed = profile[DIRECT_BEAM_PX:largest]
    observed = observed - observed.mean()
    first_radii = np.arange(DIRECT_BEAM_PX, largest / max(ratios), 0.25)
    best = (-np.inf, None)
    match = []
    for width in RING_WIDTHS_PX:
        scores = []
        for first in first_radii:
            model = sum(
                w * np.exp(-0.5 * ((r - first * q) / width) ** 2) for q, w in zip(ratios, weights)
            )
            model -= model.mean()
            scores.append(model @ observed / np.linalg.norm(model) / np.linalg.norm(observed))
        scores = np.array(scores)
        if scores.max() > best[0]:
            best = (scores.max(), width)
            match = scores
    k = int(np.argmax(match))
    # A best match among the last three radii tried means that the outer ring falls off the frame.
    if k > len(match) - 4:
        raise RuntimeError(
            "the rings do not fit on the frame: centre the pattern or use a shorter camera length"
        )
    if k < EDGE_RADII:
        raise RuntimeError("no rings: the profile falls off from the direct beam only")
    before, peak, after = match[k - 1 : k + 2]
    radius = first_radii[k] + 0.25 * 0.5 * (before - after) / (before - 2 * peak + after)
    return float(radius), float(best[0])


def smallest_spot(monitor, name, offsets_dac, settle_s):
    """Return the value of lens ``name`` (DAC) where a gold film's diffraction spot is smallest.

    The lens goes from below to its value plus each of ``offsets_dac``, and ends at its start value.
    Only frames that show the gold's rings count. The spot is the direct beam's bright patch.
    """
    dac_at_start = int(read_value(monitor, f"lens.{name}"))
    values = dac_at_start + np.asarray(offsets_dac)
    areas = []
    for dac in values:
        set_lens_from_below(monitor, name, dac, settle_s)
        frame = take_frame(monitor).astype(float)
        if np.isnan(find_beam(frame)[2]):
            set_lens_from_below(monitor, name, dac_at_start, settle_s)
            raise RuntimeError(f"no beam on the SightX with {name} at {dac}")
        _, area_px = direct_beam(frame)
        try:
            radius, match = ring_radius(frame, GOLD_RATIOS, GOLD_WEIGHTS)
            print(f"{name} {dac}: spot {area_px} px, rings match {match:.3f}, ring {radius:.2f} px")
        except RuntimeError as problem:
            area_px = np.inf
            print(f"{name} {dac}: {problem}")
        areas.append(area_px)
    set_lens_from_below(monitor, name, dac_at_start, settle_s)
    if np.isinf(min(areas)):
        raise RuntimeError(f"no rings at any value of {name} tried")
    best = int(values[np.argmin(areas)])
    if best in (values.min(), values.max()):
        print(f"the smallest spot lies at the edge of the values tried, {best}: try others")
    return best
