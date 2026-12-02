"""Set TILT BALANCE so that CLA2 tilts the beam about a point on the specimen.

The script goes up to X200k one magnification at a time, with CLA1 keeping the beam in the middle
of the SightX. There it sets CLA2 ± a wobble at 3 x 3 settings of TiltBal. It records how far
the beam lies from rest on the SightX. It sets TiltBal where the part in proportion to the wobble
is zero. If that zero lies beyond the grid, a new grid goes around it, up to 8 grids.
The guide adjusts TILT BALANCE by hand instead. How far one unit of TiltBal raises or lowers the
pivot point is not known. So the script first doubles the wobble and the TiltBal step until
the beam answers. The objective must be in focus on the specimen.

Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python tilt_balance.py
"""

import time

SIMULATED = True

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    install_simulated_neoarm()
from PyJEM import TEM3, detector, sightx  # noqa: E402

from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import read_value, read_values, reset_to_start, set_value  # noqa: E402
from microscope_functions import (  # noqa: E402
    CENTRING_TRIAL_DAC,
    align_setting,
    find_calibration_file,
    centre_beam,
    check_binning,
    enter_mode,
    find_lost_beam,
    find_wobble_size,
    leave_mode,
    load_calibration,
    measure_beam_offsets_under_wobble,
    save_calibration,
    split_by_wobble_power,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X200K_SELECTOR = 20

FIRST_WOBBLE_DAC = 10
LARGEST_WOBBLE_DAC = 8000
FIRST_BALANCE_STEP_DAC = 1
LARGEST_BALANCE_STEP_DAC = 16384
CLEAR_CHANGE_PX = 20

LOST_BEAM_STEP_DAC = 50
LOST_BEAM_RINGS = 6


SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "deflectors.CLA1",
    "deflectors.CLA2",
    "deflectors.TiltBal",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)

    start_selector = int(read_value(monitor, "eos.current_mag_selector_id"))
    for selector in range(min(start_selector + 1, X200K_SELECTOR), X200K_SELECTOR + 1):
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        find_lost_beam(
            monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, CENTRING_TRIAL_DAC
        )
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    calibration = load_calibration(find_calibration_file(SIMULATED), "TiltBal")
    if calibration is None:
        wobble_dac = find_wobble_size(
            monitor, "CLA2", FIRST_WOBBLE_DAC, LARGEST_WOBBLE_DAC, SETTLE_S
        )
    else:
        wobble_dac = calibration["wobble_dac"]

    def measure_proportional_offsets():
        offsets_px = measure_beam_offsets_under_wobble(monitor, "CLA2", wobble_dac, SETTLE_S)
        return split_by_wobble_power(offsets_px)[0].ravel()

    left_px, calibration = align_setting(
        monitor, "deflectors.TiltBal", measure_proportional_offsets,
        first_dac=FIRST_BALANCE_STEP_DAC,
        largest_dac=LARGEST_BALANCE_STEP_DAC,
        clear_change=CLEAR_CHANGE_PX,
        centring="CLA1",
        settle_s=SETTLE_S,
        calibration=calibration,
    )
    calibration["wobble_dac"] = wobble_dac
    save_calibration(find_calibration_file(SIMULATED), "TiltBal", calibration)

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but TiltBal -> its value at the start")
try:
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.TiltBal"},
    )
