"""Functions that more than one microscope script needs.

`record_lens_changes.py` and `centre_beam.py` both find the beam in a SightX frame. The two
pivot-point scripts, `tilt_balance.py` and `shift_balance.py`, both wobble a deflector, set a
balance and centre the beam. These functions live here once (rule 5 of the pyjem skill). The file
has plain functions and no state. Each function that handles the microscope takes the monitor first.
"""

import time

import numpy as np
from jemwrap.control import read_value, set_value, take_frame

# The trial kicks of the centring deflector that measure how it moves the beam (centre_with). On
# the fitted model of notebook 2, 20 units of CLA1 move the beam about 20 px at X120k and 90 px at
# X500k (neoarm_response.json). The value is a choice.
CENTRING_TRIAL_DAC = 20
# A trial kick doubles while it moves the beam less than this, up to LARGEST_TRIAL_DAC. The values
# are choices.
SMALLEST_TRIAL_MOVE_PX = 2.0
LARGEST_TRIAL_DAC = 8192
# The most steps that set_balance takes toward one balance before it stops. The value is a choice,
# tried on the simulated NEOARM. tilt_balance.py says why it starts at a low magnification, where
# fewer steps are needed.
BALANCE_STEPS = 150
# set_balance probes a balance with a change of BALANCE_PROBE_DAC. One change of a balance moves the
# beam by at most LARGEST_MOVE_PX. This limit keeps the whole beam on the SightX (half its width is
# 240 px). A change of a balance is also never more than LARGEST_BALANCE_DAC. At X500k the beam is
# wide, and on the simulated NEOARM a move of 60 px took it off the SightX. The values are choices.
BALANCE_PROBE_DAC = 10
LARGEST_MOVE_PX = 30
LARGEST_BALANCE_DAC = 2000
# set_balance stops, and sets the balance back, if it moves a balance further than this in all.
# The value is a choice, more than ten times the largest pivot error of the simulated NEOARM.
LARGEST_BALANCE_TOTAL_DAC = 8000
# set_balance leaves a balance alone where the wobble swings the beam less than this. find_beam
# places a beam to about 0.1 px on the simulated SightX. The value is a choice.
SETTLED_SWING_PX = 0.5
# A step of set_balance or bring_to_zero fails when the swing or the measured vector stays above
# this fraction of the smallest so far. The value is a choice.
SHRINKING = 0.9
# The most steps of bring_to_zero before it stops. Each step measures the response anew. The value
# is a choice.
MOST_ZEROING_STEPS = 30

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
# A whole beam has at least this many beam pixels per square pixel of its rms radius. A round beam
# has about 10 (a Gaussian, cut at a fifth of its peak) to 12. A beam that spreads over the whole
# frame gives scattered bright pixels, and these have far fewer (a rehearsal on the simulated
# NEOARM).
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

    The beam is every pixel above the background by more than a fifth of the brightest pixel. A
    lower limit lets the noise of the background into the sums. A border of BORDER_PX pixels gives
    the background (its median) and the noise width. find_beam and beam_shape both use these pixels.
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
    """Return the beam's centre (x, y) from the middle of the frame and its rms radius, in px.

    The rms radius is along one axis, as in the recordings on the real NEOARM. The beam is the
    pixels of beam_pixels.

    A frame can show a whole beam, light but no whole beam, or no light. With light but no whole
    beam, the beam touches the edge of the frame and the edge cuts it. Or the beam spreads so wide
    that only scattered pixels are bright. Then the centre is NaN and the rms radius is infinite.
    This result means that the beam is too large to measure. With no light, all three values are
    NaN. This result means that the beam is off the SightX.
    """
    beam, noise = beam_pixels(frame)
    if beam.max() < SMALLEST_BEAM_NOISE * noise:
        return np.nan, np.nan, np.nan
    rows, columns = np.indices(frame.shape)
    total = beam.sum()
    x = (columns * beam).sum() / total
    y = (rows * beam).sum() / total
    rms = np.sqrt((((columns - x) ** 2 + (rows - y) ** 2) * beam).sum() / total / 2)
    touches_edge = beam[[0, -1], :].any() or beam[:, [0, -1]].any()
    if touches_edge or np.count_nonzero(beam) < BEAM_PIXELS_PER_RMS2 * rms**2:
        return np.nan, np.nan, np.inf
    # The middle of a frame of 479 pixels is pixel 239.
    return x - (frame.shape[1] - 1) / 2, y - (frame.shape[0] - 1) / 2, rms


def beam_shape(frame):
    """Return the beam's ellipticity (e1, e2) from its second moments, or NaN without a whole beam.

    e1 is (sxx - syy) / (sxx + syy) and e2 is 2 sxy / (sxx + syy), from the moments of the pixels
    of beam_pixels. A round beam has (0, 0). A line along x has (1, 0), and a line along the
    diagonal x = y has (0, 1).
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


def wobble(monitor, deflector, axis, amplitude_dac, settle_s):
    """Wobble one axis of a deflector by +-amplitude_dac and return how far the beam swings (px).

    The function does the work of the console's wobbler step by step. The deflector goes to its
    value plus the amplitude, and the function takes a frame. Then the deflector goes to its value
    minus the amplitude, and the function takes a frame. Then the deflector goes back. The function
    returns the beam centre at plus minus the centre at minus, as (x, y). A frame without a whole
    beam stops the script.
    """
    # PyJEM gives the values as 16-bit integers. Python integers do not wrap below zero.
    value = [int(v) for v in read_value(monitor, f"deflectors.{deflector}")]
    centres = []
    for sign in (+1, -1):
        moved = list(value)
        moved["xy".index(axis)] += sign * amplitude_dac
        print(f"{deflector} -> {tuple(moved)}")
        set_value(monitor, f"deflectors.{deflector}", tuple(moved))
        time.sleep(settle_s)
        x, y, _ = find_beam(take_frame(monitor))
        if np.isnan(x):
            print(f"{deflector} -> {tuple(int(v) for v in value)}")
            set_value(monitor, f"deflectors.{deflector}", tuple(value))
            raise RuntimeError(f"the wobble of {deflector} {axis} took the beam off the SightX")
        centres.append((x, y))
    print(f"{deflector} -> {tuple(value)}")
    set_value(monitor, f"deflectors.{deflector}", tuple(value))
    time.sleep(settle_s)
    return np.subtract(centres[0], centres[1])


def set_balance(
    monitor, balance, axis, wobbled, centring, amplitude_dac, settle_s, centring_trial_dac=None
):
    """Set one axis of a balance where a wobble of ``wobbled`` moves the beam least.

    The swing is a difference of two frames at one balance. A change of the balance that moves the
    whole beam does not change it. The function wobbles at the balance's value and at a
    trial value. It steps to where the straight line through the two swings comes closest to no
    swing. It repeats this from the new value until the swing is under SETTLED_SWING_PX. A change of
    a balance can also move the beam. The amount differs from axis to axis and from one
    magnification to the next. So a small probe first measures this movement, and every change of
    the balance moves the beam by at most LARGEST_MOVE_PX. After each change, the deflector
    ``centring`` brings the beam back to the middle. Its first trial kick is
    ``centring_trial_dac``, with CENTRING_TRIAL_DAC as the default. In the same way, an operator
    turns a knob slowly and follows the beam.

    A step fails when the swing stays above SHRINKING times the smallest swing so far, or when it
    rounds to no change. Then the balance goes back to the value with the smallest swing, and the
    largest step halves. A swing that is not a straight line in the balance needs these smaller
    steps. When the largest step is under one unit, the search ends. The function then prints how
    much of the swing lies across the direction in which the balance changes it. The balance cannot
    remove that part. A large part may need the console's ANGLE BALANCE. The function returns the
    smallest swing, in px as (x, y).
    """
    index = "xy".index(axis)
    first = [int(v) for v in read_value(monitor, f"deflectors.{balance}")]
    # The balance value with the smallest swing so far, that swing, and how the swing changed per
    # unit of the balance at the last trial.
    best_value, best_swing, swing_per_dac = None, None, None
    step_limit_dac = LARGEST_BALANCE_DAC
    for _ in range(BALANCE_STEPS):
        value = [int(v) for v in read_value(monitor, f"deflectors.{balance}")]
        if abs(value[index] - first[index]) > LARGEST_BALANCE_TOTAL_DAC:
            print(f"{balance} -> {tuple(first)}")
            set_value(monitor, f"deflectors.{balance}", tuple(first))
            raise RuntimeError(
                f"{balance} {axis} moved more than {LARGEST_BALANCE_TOTAL_DAC} units "
                "without settling"
            )
        # A probe of BALANCE_PROBE_DAC measures how far one unit of the balance moves the beam. The
        # probe halves while it takes the beam off the SightX.
        before = np.array(find_beam(take_frame(monitor))[:2])
        if np.isnan(before).any():
            raise RuntimeError(f"no whole beam on the SightX before the probe of {balance}")
        probe_dac = BALANCE_PROBE_DAC
        while True:
            probe = list(value)
            probe[index] += probe_dac
            print(f"{balance} -> {tuple(probe)} (probe)")
            set_value(monitor, f"deflectors.{balance}", tuple(probe))
            time.sleep(settle_s)
            moved = np.hypot(*(np.array(find_beam(take_frame(monitor))[:2]) - before))
            if not np.isnan(moved) or probe_dac == 1:
                break
            probe_dac //= 2
        print(f"{balance} -> {tuple(value)}")
        set_value(monitor, f"deflectors.{balance}", tuple(value))
        time.sleep(settle_s)
        if np.isnan(moved):
            raise RuntimeError(f"one unit of {balance} {axis} takes the beam off the SightX")
        # The 1e-3 px stops a division by zero when the probe does not move the beam.
        largest_dac = max(
            1, min(step_limit_dac, int(LARGEST_MOVE_PX * probe_dac / max(moved, 1e-3)))
        )

        swing = wobble(monitor, wobbled, axis, amplitude_dac, settle_s)
        if np.hypot(*swing) < SETTLED_SWING_PX:
            # The wobble does not move the beam measurably. The balance stays as it is, since a
            # step from noise would only wander.
            return swing
        failed = (
            best_swing is not None
            and value != best_value
            and np.hypot(*swing) > SHRINKING * np.hypot(*best_swing)
        )
        if failed:
            print(f"{balance} -> {tuple(best_value)}")
            set_value(monitor, f"deflectors.{balance}", tuple(best_value))
            centre_with(monitor, centring, centring_trial_dac or CENTRING_TRIAL_DAC, settle_s)
            step_limit_dac //= 2
            if step_limit_dac < 1:
                break
            continue
        if best_swing is None or np.hypot(*swing) < np.hypot(*best_swing):
            best_value, best_swing = value, swing
        # The trial change halves while the wobble at it takes the beam off the SightX. A balance
        # that hardly moves the beam can still change the swing a lot.
        while True:
            trial = list(value)
            trial[index] += largest_dac
            print(f"{balance} -> {tuple(trial)}")
            set_value(monitor, f"deflectors.{balance}", tuple(trial))
            centre_with(monitor, centring, centring_trial_dac or CENTRING_TRIAL_DAC, settle_s)
            try:
                trial_swing = wobble(monitor, wobbled, axis, amplitude_dac, settle_s)
                break
            except RuntimeError:
                if largest_dac == 1:
                    raise
                largest_dac //= 2
                print(f"{balance} -> {tuple(value)}")
                set_value(monitor, f"deflectors.{balance}", tuple(value))
                centre_with(monitor, centring, centring_trial_dac or CENTRING_TRIAL_DAC, settle_s)
        swing_per_dac = (trial_swing - swing) / largest_dac
        if swing_per_dac @ swing_per_dac == 0:
            raise RuntimeError(f"{balance} {axis} does not change the swing of {wobbled}")
        step = -(swing @ swing_per_dac) / (swing_per_dac @ swing_per_dac)
        stepped = list(value)
        stepped[index] += int(round(np.clip(step, -largest_dac, largest_dac)))
        print(f"{balance} -> {tuple(stepped)}")
        set_value(monitor, f"deflectors.{balance}", tuple(stepped))
        centre_with(monitor, centring, centring_trial_dac or CENTRING_TRIAL_DAC, settle_s)
        if stepped == value:
            # A step of less than one unit fails too. The next trial is smaller, so it gives the
            # slope more exactly where the swing is not a straight line in the balance.
            step_limit_dac //= 2
            if step_limit_dac < 1:
                break
    else:
        raise RuntimeError(f"{balance} {axis} still moving after {BALANCE_STEPS} steps")
    print(f"{balance} -> {tuple(best_value)}")
    set_value(monitor, f"deflectors.{balance}", tuple(best_value))
    centre_with(monitor, centring, centring_trial_dac or CENTRING_TRIAL_DAC, settle_s)
    # The balance changes the swing along swing_per_dac only. It cannot change the rest.
    along = swing_per_dac / np.hypot(*swing_per_dac)
    across = np.hypot(*(best_swing - (best_swing @ along) * along))
    print(
        f"{balance} {axis} cannot lower the swing of {np.hypot(*best_swing):.1f} px further. "
        f"{across:.1f} px of it is a part that the balance does not change."
    )
    return best_swing


def centre_with(monitor, deflector, trial_dac, settle_s):
    """Bring the beam to the middle of the SightX with ``deflector``, from a measured response.

    Two trial kicks, along x and along y, give how far the deflector moves the beam. A trial kick
    starts at trial_dac. It halves while it takes the beam off the SightX, because the same kick
    moves the beam further at a higher magnification. It doubles while it moves the beam less than
    SMALLEST_TRIAL_MOVE_PX. This doubling keeps the measurement of a weak deflector above the noise.
    The deflector then changes by the amount that moves the beam to the middle. Because the function
    needs no model, it also works after a balance changes how the deflector acts.
    """
    value = np.array(read_value(monitor, f"deflectors.{deflector}"), dtype=int)
    beam_before = np.array(find_beam(take_frame(monitor))[:2])
    if np.isnan(beam_before).any():
        raise RuntimeError(f"no whole beam on the SightX before centring with {deflector}")
    response = []
    for direction in ((1, 0), (0, 1)):
        kick = trial_dac
        # A kick that once lost the beam does not grow again, so the search cannot go to and fro.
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


def set_deflectors(monitor, deflectors, values, settle_s):
    """Set each deflector in ``deflectors`` to its (x, y) pair in ``values`` (DAC units, flat)."""
    for name, pair in zip(deflectors, np.reshape(values, (-1, 2))):
        print(f"{name} -> {tuple(int(round(v)) for v in pair)}")
        set_value(monitor, f"deflectors.{name}", tuple(int(round(v)) for v in pair))
    time.sleep(settle_s)


def bring_to_zero(monitor, deflectors, measure, trial_dac, largest_step_dac, limit, settle_s):
    """Change ``deflectors`` until the vector that ``measure()`` returns is under ``limit``.

    ``measure`` takes no arguments. It returns a measured vector, with NaN where the beam was lost.
    The function measures how the x and y of each deflector change the vector. It nudges each by
    ``trial_dac`` and measures again, and a nudge that loses the beam halves. It then moves all the
    deflectors together to where this straight-line response gives the smallest vector, by at most
    ``largest_step_dac`` units in each value. A step fails when the vector's size stays above
    SHRINKING times the smallest size so far, or when it rounds to no change. Then the deflectors go
    back to the values with the smallest vector, and the largest step halves. The search ends when
    the size is under ``limit``, or when the largest step is under one unit. The function returns
    the smallest vector. The deflectors keep the values that gave it.
    """
    values = np.array([read_value(monitor, f"deflectors.{name}") for name in deflectors], float)
    best_values = values.ravel()
    best = measure()
    if np.isnan(best).any():
        raise RuntimeError(f"no beam to measure before the change of {', '.join(deflectors)}")
    step_limit_dac = largest_step_dac
    for _ in range(MOST_ZEROING_STEPS):
        if np.linalg.norm(best) < limit:
            return best
        response = []
        for index in range(best_values.size):
            nudge = trial_dac
            while True:
                nudged = best_values.copy()
                nudged[index] += nudge
                set_deflectors(monitor, deflectors, nudged, settle_s)
                moved = measure()
                if not np.isnan(moved).any() or nudge == 1:
                    break
                nudge //= 2
            if np.isnan(moved).any():
                set_deflectors(monitor, deflectors, best_values, settle_s)
                raise RuntimeError(f"one unit of {deflectors[index // 2]} loses the beam")
            response.append((moved - best) / nudge)
        step = -np.linalg.lstsq(np.array(response).T, best, rcond=None)[0]
        # The step keeps its direction. Its largest value is at most step_limit_dac.
        step *= min(1.0, step_limit_dac / np.abs(step).max())
        stepped = best_values + np.round(step)
        if np.array_equal(stepped, best_values):
            moved = best
        else:
            set_deflectors(monitor, deflectors, stepped, settle_s)
            moved = measure()
        if not np.isnan(moved).any() and np.linalg.norm(moved) < SHRINKING * np.linalg.norm(best):
            best_values, best = stepped, moved
        else:
            step_limit_dac //= 2
            if step_limit_dac < 1:
                break
    else:
        raise RuntimeError(f"{', '.join(deflectors)} still moving after {MOST_ZEROING_STEPS} steps")
    set_deflectors(monitor, deflectors, best_values, settle_s)
    print(f"{', '.join(deflectors)} cannot lower {np.round(best, 2)} further")
    return best


# feature_shift removes the light's slow variation across the frame before it compares two frames.
# It subtracts the frame blurred over this many pixels (rms). Only the specimen's edges remain. The
# grating's period is 35 px at MAG X30k on the simulated NEOARM. The value is a choice.
ILLUMINATION_BLUR_PX = 20.0


def feature_shift(first, second):
    """Return how far the specimen's features moved from ``first`` to ``second`` (x, y), in px.

    The shift is the peak of the two frames' cross-correlation, to a fraction of a pixel. Before
    that, the function removes each frame's slow variation (the illumination). It also tapers each
    frame to zero at its edges. Neither the beam's own movement nor the frame's border sets the
    peak. The function mistakes a shift of more than half the specimen's period for a smaller one.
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


def enter_mode(monitor, mode, settle_s):
    """Switch to function mode ``mode`` (0 MAG, 4 DIFF) and return its values at entry.

    The console keeps a selector and a PLA value for MAG and others for DIFF. A script's
    values_at_start, from read_values, hold only those of the mode at the start. The returned dict
    holds this mode's selector and PLA, and leave_mode sets them back with it.
    """
    set_value(monitor, "eos.function_mode", mode)
    time.sleep(settle_s)
    return {
        "eos.current_mag_selector_id": int(read_value(monitor, "eos.current_mag_selector_id")),
        "deflectors.PLA": tuple(int(v) for v in read_value(monitor, "deflectors.PLA")),
    }


def leave_mode(monitor, mode, at_entry):
    """Set the selector and PLA of function mode ``mode`` back to ``at_entry``.

    A script calls this function before reset_to_start.

    The function acts only while the microscope is in that mode, because these values belong to the
    mode that the microscope is in. ``at_entry`` None means that the script had not entered the
    mode. Then the function does nothing. A failure here must not stop reset_to_start, so the
    callers call reset_to_start in a finally clause.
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


def find_lost_beam(monitor, deflector, step_dac, most_rings, settle_s):
    """Bring a beam that is off the SightX back to its middle with ``deflector``.

    The deflector walks out from its value on square rings of trial values, ``step_dac`` apart.
    It goes ring after ring, up to ``most_rings`` rings. In the same way, an operator turns the
    knobs in widening circles.
    At the first trial value that shows a whole beam, centre_with takes the beam to the middle.
    The step must be smaller than the SightX in deflector units, so that no beam slips between
    two trial values. If no ring shows a beam, the deflector goes back and the function raises.
    """
    value = np.array(read_value(monitor, f"deflectors.{deflector}"), dtype=int)
    if not np.isnan(find_beam(take_frame(monitor))[0]):
        return
    for ring in range(1, most_rings + 1):
        for i in range(-ring, ring + 1):
            for j in range(-ring, ring + 1):
                if max(abs(i), abs(j)) != ring:
                    continue  # The search uses only the trial values on this ring.
                trial = tuple(int(v) for v in value + step_dac * np.array([i, j]))
                print(f"{deflector} -> {trial} (search)")
                set_value(monitor, f"deflectors.{deflector}", trial)
                time.sleep(settle_s)
                if not np.isnan(find_beam(take_frame(monitor))[0]):
                    centre_with(monitor, deflector, CENTRING_TRIAL_DAC, settle_s)
                    return
    print(f"{deflector} -> {tuple(int(v) for v in value)}")
    set_value(monitor, f"deflectors.{deflector}", tuple(int(v) for v in value))
    raise RuntimeError(f"no beam within {most_rings} rings of {deflector} trial values")
