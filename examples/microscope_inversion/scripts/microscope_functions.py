"""Functions that more than one microscope script needs.

`record_lens_changes.py` and `centre_beam.py` both find the beam in a SightX frame. The two
pivot-point scripts, `tilt_balance.py` and `shift_balance.py`, both wobble a deflector, set a
balance and centre the beam. `record_rulers.py` and `calibrate_cla2_tilt.py` both measure a gold
film's rings. The check notebooks run the scripts with run_script_quietly. These
functions live here once (rule 5 of the pyjem skill). The file
has plain functions and no state. Each function that handles the microscope takes the monitor first.
"""

import contextlib
import io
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
# find_pivot_point changes a balance by BALANCE_TRIAL_DAC to learn how the oscillation follows it.
# On the simulated NEOARM 100 units change the oscillation by about 3 px at X200k and 11 px at
# 150 cm. The noise is about 0.1 px. The value is a choice.
BALANCE_TRIAL_DAC = 100
# A change of a balance can move the beam with the wobbler off. On the simulated NEOARM 100 units
# of TiltBal move it about 37 px at X200k. So a balance moves BALANCE_STEP_DAC units at a time,
# and the beam is centred after each step. The value is a choice: about 10 to 25 px a step.
BALANCE_STEP_DAC = 25
# find_pivot_point changes a balance at most this far in one go, so that a noisy estimate cannot
# send it far away. The value is a choice, more than the pivot errors of the simulated NEOARM.
LARGEST_BALANCE_CHANGE_DAC = 2000
# remove_misalignment makes at most MAX_STEPS estimates. A step that lowers the measurement below
# SUCCESS_FRACTION of the one before is worth another. The values are choices.
MAX_STEPS = 10
SUCCESS_FRACTION = 0.9
# When a wobble throws the beam off the SightX, a smaller wobble measures the oscillation, down to
# 1 / SMALLEST_WOBBLE_FRACTION of the script's amplitude. The value is a choice.
SMALLEST_WOBBLE_FRACTION = 8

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


def oscillation(monitor, wobbler, kick, settle_s):
    """Move ``wobbler`` (such as CLA2) by +kick and -kick, with a frame at each, then back.

    Return how far the beam moves on the SightX from the - side to the + side (px, x and y). NaN
    means that a frame had no whole beam. This is one cycle of the console's wobbler.
    """
    rest = np.array(read_value(monitor, f"deflectors.{wobbler}"), dtype=int)
    sides = []
    for side in (rest + kick, rest - kick):
        print(f"{wobbler} -> {tuple(int(v) for v in side)}")
        set_value(monitor, f"deflectors.{wobbler}", tuple(int(v) for v in side))
        time.sleep(settle_s)
        sides.append(np.array(find_beam(take_frame(monitor))[:2]))
    print(f"{wobbler} -> {tuple(int(v) for v in rest)}")
    set_value(monitor, f"deflectors.{wobbler}", tuple(int(v) for v in rest))
    time.sleep(settle_s)
    return sides[0] - sides[1]


def change_setting_keeping_beam_centred(
    monitor, setting, change, step_dac, centring, response, settle_s
):
    """Change ``setting`` (such as deflectors.TiltBal) by ``change`` (x, y), ``step_dac`` at a time.

    After each step ``centring`` (CLA1 or PLA) brings the beam back to the middle of the SightX, as
    an operator follows the beam with BEAM SHIFT. ``response`` is how ``centring`` moves the beam.
    """
    value = np.array(read_value(monitor, setting), dtype=int)
    target = value + np.asarray(change, dtype=int)
    while (value != target).any():
        value = value + np.clip(target - value, -step_dac, step_dac)
        print(f"{setting.split('.')[-1]} -> {tuple(int(v) for v in value)}")
        set_value(monitor, setting, tuple(int(v) for v in value))
        time.sleep(settle_s)
        centre_beam(monitor, centring, CENTRING_TRIAL_DAC, settle_s, response)


def move_setting_to(monitor, setting, value, step_dac, centring, response, settle_s):
    """Move ``setting`` to ``value`` in steps, with the beam centred after each. False if lost.

    A lost beam leaves the setting at the step where the beam was lost.
    """
    change = np.asarray(value) - np.array(read_value(monitor, setting), dtype=int)
    try:
        change_setting_keeping_beam_centred(
            monitor, setting, change, step_dac, centring, response, settle_s
        )
    except RuntimeError as error:
        print(error)
        return False
    return True


def return_setting_to(monitor, setting, value, centring, centring_trial_dac, settle_s):
    """Set ``setting`` straight back to ``value``, where the beam was, and centre the beam again."""
    print(f"{setting.split('.')[-1]} -> {tuple(int(v) for v in value)}, back")
    set_value(monitor, setting, tuple(int(v) for v in value))
    time.sleep(settle_s)
    centre_beam(monitor, centring, centring_trial_dac, settle_s)


def print_what_is_left(name, left, change_per_dac, along):
    """Say that ``name`` cannot lower ``left`` further, and for one direction which part it misses.

    A change along one direction moves the measurement along one line (``change_per_dac``). The part
    across that line is one that this setting cannot change.
    """
    print(f"{name} cannot lower {np.round(left, 2)} further")
    if len(along) == 1 and change_per_dac is not None:
        line = change_per_dac[:, 0]
        across = abs(np.cross(left, line)) / np.hypot(*line)
        print(f"{across:.1f} of it is a part that {name} does not change along this direction")


def remove_misalignment(
    monitor, *, setting, measure_misalignment, along=(X, Y), trial_dac, largest_dac, step_dac,
    centring, centring_trial_dac=CENTRING_TRIAL_DAC, settle_s, good_enough,
):
    """Change ``setting`` (such as deflectors.GunA2) until the misalignment is smallest.

    ``measure_misalignment()`` gives it (x, y), such as how far the anode wobbler moves the beam.
    The setting changes along ``along`` and ends where the misalignment was smallest. NaN: no beam.
    """
    response = centre_beam(monitor, centring, centring_trial_dac, settle_s)
    name = setting.split(".")[-1]
    smallest_at = np.array(read_value(monitor, setting), dtype=int)
    smallest = measure_misalignment()
    if np.isnan(smallest).any():
        raise RuntimeError(f"no beam to measure before {name} changed")
    change_per_dac = None
    for _ in range(MAX_STEPS):
        if np.hypot(*smallest) < good_enough:
            return smallest
        # A trial change along each direction gives how the measurement follows the setting. A trial
        # that loses the beam goes the other way instead.
        values, trials = [smallest], []
        for direction in along:
            start = np.array(read_value(monitor, setting), dtype=int)
            for trial in (trial_dac, -trial_dac):
                kept = move_setting_to(monitor, setting, start + trial * direction, step_dac,
                                       centring, response, settle_s)
                value = measure_misalignment() if kept else np.full(2, np.nan)
                if not np.isnan(value).any():
                    break
                return_setting_to(monitor, setting, start, centring, centring_trial_dac, settle_s)
            if np.isnan(value).any():
                print(f"{name} stops: a trial change either way loses the beam")
                return_setting_to(
                    monitor, setting, smallest_at, centring, centring_trial_dac, settle_s
                )
                return smallest
            values.append(value)
            trials.append(trial)
        change_per_dac = np.column_stack(
            [(values[k + 1] - values[k]) / trials[k] for k in range(len(along))]
        )
        # The measurement changes in a straight line with the setting, so the trials give the change
        # that leaves the least.
        amounts = -np.linalg.lstsq(change_per_dac, values[-1], rcond=None)[0]
        change = sum(amount * direction for amount, direction in zip(amounts, along))
        change = change * min(1.0, largest_dac / max(np.abs(change).max(), 1.0))
        target = np.array(read_value(monitor, setting), dtype=int) + np.round(change).astype(int)
        kept = move_setting_to(monitor, setting, target, step_dac, centring, response, settle_s)
        here = measure_misalignment() if kept else np.full(2, np.nan)
        # A step that loses the beam or raises the measurement goes back. A step that hardly
        # lowers it is the last one.
        if np.isnan(here).any() or np.hypot(*here) > np.hypot(*smallest):
            print_what_is_left(name, smallest, change_per_dac, along)
            return_setting_to(monitor, setting, smallest_at, centring, centring_trial_dac, settle_s)
            return smallest
        hardly_lower = np.hypot(*here) > SUCCESS_FRACTION * np.hypot(*smallest)
        smallest_at, smallest = np.array(read_value(monitor, setting), dtype=int), here
        if hardly_lower:
            print_what_is_left(name, smallest, change_per_dac, along)
            return smallest
    print(f"{name} still changing after {MAX_STEPS} steps: it keeps its smallest value")
    return smallest


def wobble_oscillation(monitor, wobbler, kick, settle_s):
    """Return the oscillation (px, x and y) of a wobble of ``kick`` of ``wobbler``, such as CLA2.

    When the wobble throws the beam off the SightX, a smaller one measures it. Its oscillation,
    scaled up to ``kick``, stands for that of the whole wobble.
    """
    fraction = 1
    while fraction <= SMALLEST_WOBBLE_FRACTION:
        moved = oscillation(monitor, wobbler, kick // fraction, settle_s)
        if not np.isnan(moved).any():
            return moved * np.abs(kick).max() / np.abs(kick // fraction).max()
        fraction *= 2
        print(f"the wobble of {wobbler} lost the beam: it is now 1/{fraction} as large")
    return np.full(2, np.nan)


def find_pivot_point(
    monitor, balance, direction, wobbler, wobble_dac, centring, centring_trial_dac, settle_s,
    good_enough_px,
):
    """Change TiltBal (or ShiftBal) along ``direction`` (X or Y) until the wobble of CLA2 (or CLA1)
    hardly moves the beam on the SightX. Return how far the beam still moves (px, x and y).
    """
    return remove_misalignment(
        monitor, setting=f"deflectors.{balance}",
        measure_misalignment=lambda: wobble_oscillation(
            monitor, wobbler, wobble_dac * direction, settle_s),
        along=(direction,), trial_dac=BALANCE_TRIAL_DAC, largest_dac=LARGEST_BALANCE_CHANGE_DAC,
        step_dac=BALANCE_STEP_DAC, centring=centring, centring_trial_dac=centring_trial_dac,
        settle_s=settle_s, good_enough=good_enough_px,
    )


# move_through_crossover takes CL3 this far below and above its value. A larger step moves the beam
# from an aperture off the axis further through the crossover, so that a small error shows. The
# value is a choice, tried on the simulated NEOARM at X50k.
APERTURE_CL3_STEP_DAC = 4000
# find_aperture_centre moves the aperture TRIAL_APERTURE_DAC to learn how the beam follows it,
# at most LARGEST_APERTURE_DAC in one go, APERTURE_STEP_DAC at a time. One Apt3 unit is about
# 0.1 um on the simulated NEOARM. A step stays well under the 10 um hole, so CLA1 can follow the
# beam. The values are choices.
TRIAL_APERTURE_DAC, LARGEST_APERTURE_DAC, APERTURE_STEP_DAC = 50, 150, 20


def move_through_crossover(monitor, settle_s):
    """Return how far the beam moves on the SightX as CL3 goes from below to above its crossover.

    In px, x and y. CL3 goes APERTURE_CL3_STEP_DAC below and above its value, then back.
    """
    cl3 = int(read_value(monitor, "lens.CL3"))
    centres = []
    for step in (-APERTURE_CL3_STEP_DAC, APERTURE_CL3_STEP_DAC):
        set_lens_from_below(monitor, "CL3", cl3 + step, settle_s)
        centres.append(np.array(find_beam(take_frame(monitor))[:2]))
    set_lens_from_below(monitor, "CL3", cl3, settle_s)
    return centres[1] - centres[0]


def find_aperture_centre(monitor, settle_s, good_enough_px):
    """Move the condenser aperture until the beam stays put as CL3 takes it through its crossover.

    CLA1 keeps the beam centred. Return how far the beam still moves (px, x and y).
    """
    return remove_misalignment(
        monitor, setting="apertures.position",
        measure_misalignment=lambda: move_through_crossover(monitor, settle_s),
        trial_dac=TRIAL_APERTURE_DAC,
        largest_dac=LARGEST_APERTURE_DAC, step_dac=APERTURE_STEP_DAC, centring="CLA1",
        settle_s=settle_s, good_enough=good_enough_px,
    )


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
