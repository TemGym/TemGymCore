"""Align the gun with GUN TILT (GunA2) and GUN SHIFT (GunA1), as the JEOL alignment guide asks.

Goal of the guide: the beam enters CL1 on the axis and parallel to it. The script:

1. converges the beam with CL3 at spot sizes 5 and 1, at X25k.
2. sets GunA2 where the anode wobbler leaves the spot-1 beam in place on the SightX, at X50k.
3. sets GunA1 where spot size 1 leaves the beam where spot size 5 put it, at X25k. If spot size
   1 puts the beam off the SightX there, GunA1 is set first at a lower magnification.

Each setting is found by a 3 x 3 grid and a fit (align_setting). The guide adjusts GUN TILT and
GUN SHIFT by hand instead, at magnifications that rise. Which GunA is the tilt is not known at
the NEOARM, and its anode wobbler must keep step with the frames.
At the end only GunA1 and GunA2 keep their new values, after an error none.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python gun_alignment.py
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
from jemwrap.control import (  # noqa: E402
    read_value,
    read_values,
    reset_to_start,
    set_value,
    take_frame,
)
from microscope_functions import (  # noqa: E402
    CENTRING_TRIAL_DAC,
    GOOD_ENOUGH_PX,
    align_setting,
    anode_oscillation,
    centre_beam,
    check_binning,
    cl3_from_below,
    converge_beam,
    enter_mode,
    find_beam,
    find_calibration_file,
    find_lost_beam,
    leave_mode,
    load_calibration,
    save_calibration,
    set_lens_from_below,
)
from PyJEM import TEM3, detector, sightx  # noqa: E402

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X25K_SELECTOR, X50K_SELECTOR = 11, 14
COARSE_SHIFT_SELECTORS = (11, 8, 5, 2)
SPOT_1, SPOT_5 = 0, 4

TILT_CL3_BELOW_POINT_DAC = 600
FIRST_STEP_DAC = 1
LARGEST_STEP_DAC = 8192
CLEAR_CHANGE_PX = 20

LOST_BEAM_STEP_DAC = 400
LOST_BEAM_RINGS = 6

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "eos.spot_size",
    "deflectors.CLA1",
    "deflectors.GunA1",
    "deflectors.GunA2",
    "gun.a2_wobbler",
    "lens.CL3",
)


def go_to_selector(selector):
    """Set the magnification selector, wait, and bring a lost beam back with CLA1."""
    print(f"selector -> {selector}")
    set_value(monitor, "eos.current_mag_selector_id", selector)
    time.sleep(SETTLE_SELECTOR_S)
    find_lost_beam(monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S)


def go_to_spot(spot, cl3_dac):
    """Set the spot size (0 is the guide's spot size 1), then CL3 from below to cl3_dac."""
    print(f"spot size -> {spot + 1}")
    set_value(monitor, "eos.spot_size", spot)
    time.sleep(SETTLE_SELECTOR_S)
    set_lens_from_below(monitor, "CL3", cl3_dac, SETTLE_S)


def measure_spot_1_offset():
    """Centre the converged spot-5 beam with CLA1, and return where spot 1 puts it (px, x, y).

    The microscope ends at spot size 5.
    """
    go_to_spot(SPOT_5, point_cl3_dac[SPOT_5])
    find_lost_beam(monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S)
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    go_to_spot(SPOT_1, point_cl3_dac[SPOT_1])
    offset_px = np.array(find_beam(take_frame(monitor))[:2])
    go_to_spot(SPOT_5, point_cl3_dac[SPOT_5])
    return offset_px


check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
cl3 = int(read_value(monitor, "lens.CL3"))
calibrations = find_calibration_file(SIMULATED)
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    go_to_selector(X25K_SELECTOR)

    table_cl3_dac = {}
    for spot in (SPOT_5, SPOT_1):
        print(f"spot size -> {spot + 1}")
        set_value(monitor, "eos.spot_size", spot)
        time.sleep(SETTLE_SELECTOR_S)
        table_cl3_dac[spot] = int(read_value(monitor, "lens.CL3"))

    point_cl3_dac = {}
    for spot in (SPOT_5, SPOT_1):
        print(f"spot size -> {spot + 1}")
        set_value(monitor, "eos.spot_size", spot)
        time.sleep(SETTLE_SELECTOR_S)
        point_cl3_dac[spot] = converge_beam(
            monitor, table_cl3_dac[spot], SETTLE_S, LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS
        )

    go_to_spot(SPOT_1, point_cl3_dac[SPOT_1] - TILT_CL3_BELOW_POINT_DAC)
    for selector in range(X25K_SELECTOR, X50K_SELECTOR + 1):
        go_to_selector(selector)
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    left_px, calibration = align_setting(
        monitor, "deflectors.GunA2", lambda: anode_oscillation(monitor, SETTLE_S),
        first_dac=FIRST_STEP_DAC,
        largest_dac=LARGEST_STEP_DAC,
        clear_change=CLEAR_CHANGE_PX,
        good_enough=GOOD_ENOUGH_PX,
        centring="CLA1",
        settle_s=SETTLE_S,
        calibration=load_calibration(calibrations, "GunA2"),
    )
    save_calibration(calibrations, "GunA2", calibration)

    for selector in COARSE_SHIFT_SELECTORS:
        go_to_selector(selector)
        if not np.isnan(measure_spot_1_offset()).any():
            break
    else:
        raise RuntimeError("spot size 1 puts the beam off the SightX at every magnification tried")

    if selector != X25K_SELECTOR:
        align_setting(
            monitor, "deflectors.GunA1", measure_spot_1_offset,
            first_dac=FIRST_STEP_DAC,
            largest_dac=LARGEST_STEP_DAC,
            clear_change=CLEAR_CHANGE_PX,
            good_enough=GOOD_ENOUGH_PX,
            centring="CLA1",
            settle_s=SETTLE_S,
        )
        go_to_selector(X25K_SELECTOR)

    left_px, calibration = align_setting(
        monitor, "deflectors.GunA1", measure_spot_1_offset,
        first_dac=FIRST_STEP_DAC,
        largest_dac=LARGEST_STEP_DAC,
        clear_change=CLEAR_CHANGE_PX,
        good_enough=GOOD_ENOUGH_PX,
        centring="CLA1",
        settle_s=SETTLE_S,
        calibration=load_calibration(calibrations, "GunA1"),
    )
    save_calibration(calibrations, "GunA1", calibration)

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but GunA1 and GunA2 -> its value at the start")
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {
            key: value
            for key, value in values_at_start.items()
            if key not in ("deflectors.GunA1", "deflectors.GunA2")
        },
    )
