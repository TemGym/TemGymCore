"""Set DIFF FOCUS so that a beam shift leaves the transmitted beam in place, as the guide asks.

Goal of the guide: IL1 images the diffraction plane, so the transmitted beam in the pattern stays
in place under a real-space beam shift. The script works in DIFF at 80 cm, with PLA keeping the
spot in the middle. It sets CLA1 ± a wobble and records how far the spot lies from rest, the part
in proportion to the wobble. It turns the DIFF FOCUS knob to 5 settings and fits that part as a
straight line in the knob's steps. Then it sets the knob where the line is zero. A tilt that
comes with the shift moves the spot too, so shift_balance.py must run first, in MAG.

Every knob setting comes from APPROACH_DAC of IL1 below, for the lens's hysteresis. At the end
every value goes back except the DIFF FOCUS knob, after an error the knob too.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python diff_focus.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

SIMULATED = True

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    install_simulated_neoarm()
from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import read_value, read_values, reset_to_start, set_value  # noqa: E402
from microscope_functions import (  # noqa: E402
    APPROACH_DAC,
    GOOD_ENOUGH_PX,
    centre_beam,
    check_binning,
    enter_mode,
    find_lost_beam,
    find_wobble_size,
    leave_mode,
    measure_beam_offsets_under_wobble,
    split_by_wobble_power,
)
from PyJEM import TEM3, detector, sightx  # noqa: E402

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

DIFF = 4
SHORTEST_SELECTOR, CM80_SELECTOR = 6, 10
KNOB_SETTINGS = np.array([-2, -1, 0, 1, 2])
TRIAL_KNOB_STEPS = 10

FIRST_WOBBLE_DAC = 10
LARGEST_WOBBLE_DAC = 4000
FIRST_KNOB_STEP = 1
LARGEST_KNOB_STEP = 1024
CLEAR_CHANGE_PX = 20
MAX_LINES = 8

PLA_TRIAL_DAC = 1000
LOST_BEAM_STEP_DAC = 8000
LOST_BEAM_RINGS = 4

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


def set_knob_from_below(knob_steps):
    """Turn the DIFF FOCUS knob to knob_steps from at least APPROACH_DAC of IL1 below."""
    below = knob_steps - int(np.ceil(APPROACH_DAC / il1_dac_per_step))
    print(f"DIFF FOCUS knob -> {below} -> {knob_steps} steps")
    set_value(monitor, "eos.diff_focus_steps", below)
    set_value(monitor, "eos.diff_focus_steps", knob_steps)
    time.sleep(SETTLE_S)


def measure_spot_under_shift(knob_steps):
    """Turn the knob from below and centre the spot with PLA. Return how far the CLA1 wobble puts
    the spot from rest, the part in proportion to the wobble (px, 4 numbers)."""
    set_knob_from_below(knob_steps)
    centre_beam(monitor, "PLA", PLA_TRIAL_DAC, SETTLE_S, pla_response)
    offsets_px = measure_beam_offsets_under_wobble(monitor, "CLA1", wobble_dac, SETTLE_S)
    return split_by_wobble_power(offsets_px)[0].ravel()


def find_knob_step(knob_steps, at_start):
    """Double a step of the knob from FIRST_KNOB_STEP until the spot changes CLEAR_CHANGE_PX."""
    step = FIRST_KNOB_STEP
    while np.linalg.norm(measure_spot_under_shift(knob_steps + step) - at_start) < CLEAR_CHANGE_PX:
        if 2 * step > LARGEST_KNOB_STEP:
            raise RuntimeError(f"{step} steps of DIFF FOCUS change the spot too little")
        step *= 2
    return step


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "deflectors.CLA1",
    "deflectors.PLA",
    "eos.diff_focus_steps",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
mode_values = None

try:
    print("function mode -> DIFF")
    mode_values = enter_mode(monitor, DIFF, SETTLE_MODE_S)
    start_selector = int(read_value(monitor, "eos.current_mag_selector_id"))
    first_selector = min(max(start_selector, SHORTEST_SELECTOR), CM80_SELECTOR)
    for selector in range(first_selector, CM80_SELECTOR + 1):
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        find_lost_beam(monitor, "PLA", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, PLA_TRIAL_DAC)
        pla_response = centre_beam(monitor, "PLA", PLA_TRIAL_DAC, SETTLE_S)

    wobble_dac = find_wobble_size(monitor, "CLA1", FIRST_WOBBLE_DAC, LARGEST_WOBBLE_DAC, SETTLE_S)
    table_il1 = int(read_value(monitor, "lens.IL1"))
    print(f"DIFF FOCUS knob -> {TRIAL_KNOB_STEPS} steps")
    set_value(monitor, "eos.diff_focus_steps", TRIAL_KNOB_STEPS)
    il1_dac_per_step = abs(int(read_value(monitor, "lens.IL1")) - table_il1) / TRIAL_KNOB_STEPS
    if il1_dac_per_step == 0:
        raise RuntimeError("the DIFF FOCUS knob does not change IL1")

    knob = 0
    first, second = measure_spot_under_shift(knob), measure_spot_under_shift(knob)
    noise_px = max(np.sqrt(np.mean((first - second) ** 2) / 2), 1e-3)
    step = find_knob_step(knob, (first + second) / 2)

    for _ in range(MAX_LINES):
        parts_px = np.array([measure_spot_under_shift(knob + step * k) for k in KNOB_SETTINGS])
        line = np.polyfit(KNOB_SETTINGS, parts_px, 1)
        zero_step = -np.dot(line[0], line[1]) / np.dot(line[0], line[0])
        knob = int(round(knob + np.clip(zero_step, -3, 3) * step))
        if abs(zero_step) >= 3:
            continue
        left_px = measure_spot_under_shift(knob)
        changeable_px = abs(np.dot(left_px, line[0])) / np.linalg.norm(line[0])
        limit_px = GOOD_ENOUGH_PX
        if changeable_px < limit_px:
            break
        step = max(step // 2, 1)
    else:
        raise RuntimeError(f"DIFF FOCUS did not reach its limit in {MAX_LINES} lines")

    il1 = int(read_value(monitor, "lens.IL1"))
    print(f"DIFF FOCUS: step {step}, {il1_dac_per_step:g} IL1 units a step, CLA1 ± {wobble_dac}, "
          f"noise {noise_px:.3g}")
    print(f"DIFF FOCUS now {knob:+d} steps, IL1 {il1} ({il1 - table_il1:+d}): {changeable_px:.3g} "
          f"left, within the limit {limit_px:.3g}")

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, DIFF, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but the DIFF FOCUS knob -> its value at the start")
try:
    leave_mode(monitor, DIFF, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "eos.diff_focus_steps"},
    )
