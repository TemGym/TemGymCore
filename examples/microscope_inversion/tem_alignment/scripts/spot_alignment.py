"""Set SPOT ALIGN (SpotA) at each spot size so that the beam stays in place when the spot changes.

The guide has no procedure for the spot alignment. The principal's goal: the converged beam lies
at the same place on the SightX at every spot size. At X25k the script converges the beam with
CL3 at each spot size. It centres the beam with CLA1 at spot size 3 and keeps that place. At spot
sizes 1, 2, 4 and 5 it sets SpotA at 3 x 3 values and fits where the beam lies. Then it sets SpotA
where the beam lies at the kept place. The console keeps a SpotA for each spot size.

Run it after gun_alignment.py. At the end every value goes back except SpotA, after an error
SpotA too.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python spot_alignment.py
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
X25K_SELECTOR = 11
REFERENCE_SPOT = 2
SPOTS = (0, 1, 3, 4)

FIRST_STEP_DAC = 1
LARGEST_STEP_DAC = 8192
CLEAR_CHANGE_PX = 20

LOST_BEAM_STEP_DAC = 400
LOST_BEAM_RINGS = 6

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


def go_to_spot(spot):
    """Set the spot size (0 is the guide's spot size 1), then CL3 from below to its point."""
    print(f"spot size -> {spot + 1}")
    set_value(monitor, "eos.spot_size", spot)
    time.sleep(SETTLE_SELECTOR_S)
    set_lens_from_below(monitor, "CL3", point_cl3_dac[spot], SETTLE_S)


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "eos.spot_size",
    "deflectors.CLA1",
    "lens.CL3",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
cl3 = int(read_value(monitor, "lens.CL3"))
calibrations = find_calibration_file(SIMULATED)
spot_alignment_at_start = {}
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    print(f"selector -> {X25K_SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", X25K_SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)

    table_cl3_dac = {}
    for spot in (REFERENCE_SPOT, *SPOTS):
        print(f"spot size -> {spot + 1}")
        set_value(monitor, "eos.spot_size", spot)
        time.sleep(SETTLE_SELECTOR_S)
        table_cl3_dac[spot] = int(read_value(monitor, "lens.CL3"))
        spot_alignment_at_start[spot] = read_value(monitor, "deflectors.SpotA")

    point_cl3_dac = {}
    for spot in (REFERENCE_SPOT, *SPOTS):
        print(f"spot size -> {spot + 1}")
        set_value(monitor, "eos.spot_size", spot)
        time.sleep(SETTLE_SELECTOR_S)
        point_cl3_dac[spot] = converge_beam(
            monitor, table_cl3_dac[spot], SETTLE_S, LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS
        )

    go_to_spot(REFERENCE_SPOT)
    find_lost_beam(monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S)
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    kept_place = np.array(find_beam(take_frame(monitor))[:2])

    for spot in SPOTS:
        go_to_spot(spot)
        name = f"SpotA, spot size {spot + 1}"
        left_px, calibration = align_setting(
            monitor, "deflectors.SpotA",
            lambda: np.array(find_beam(take_frame(monitor))[:2]) - kept_place,
            first_dac=FIRST_STEP_DAC,
            largest_dac=LARGEST_STEP_DAC,
            clear_change=CLEAR_CHANGE_PX,
            good_enough=GOOD_ENOUGH_PX,
            settle_s=SETTLE_S,
            calibration=load_calibration(calibrations, name),
            name=name,
        )
        save_calibration(calibrations, name, calibration)

    for spot in (REFERENCE_SPOT, *SPOTS):
        go_to_spot(spot)
        offset_px = np.array(find_beam(take_frame(monitor))[:2]) - kept_place
        print(f"spot size {spot + 1}: the beam lies {np.hypot(*offset_px):.1f} px from spot 3's")

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        for spot, value in spot_alignment_at_start.items():
            print(f"spot size -> {spot + 1}")
            set_value(monitor, "eos.spot_size", spot)
            time.sleep(SETTLE_SELECTOR_S)
            print(f"SpotA -> {tuple(int(v) for v in value)}")
            set_value(monitor, "deflectors.SpotA", tuple(int(v) for v in value))
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but SpotA -> its value at the start")
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(monitor, values_at_start)
