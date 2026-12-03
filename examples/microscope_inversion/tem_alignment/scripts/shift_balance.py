"""Set SHIFT BALANCE so that CLA1 shifts the beam on the specimen without a tilt.

In DIFF the SightX shows the diffraction pattern. The script assumes that IL1 images it
perfectly, so a pure shift leaves the transmitted spot in place and a tilt moves it. The script
perturbs CLA1 on a 3 x 3 grid and fits how far the spot shifts per CLA1 unit. It sets ShiftBal
where that shift is zero (align in microscope_functions.py). DIFF FOCUS stays where it is.
A wrong DIFF FOCUS also shifts the spot under a beam shift, so diff_focus.py follows this script.

The script works in DIFF at 80 cm, with PLA keeping the spot in the middle of the SightX. At the
end every value goes back except ShiftBal, after an error ShiftBal too.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python shift_balance.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

SIMULATED = True

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    install_simulated_neoarm()
from PyJEM import TEM3, detector, sightx  # noqa: E402

from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import read_value, read_values, reset_to_start, set_value  # noqa: E402
from microscope_functions import (  # noqa: E402
    align,
    centre_beam,
    check_binning,
    enter_mode,
    find_calibration_file,
    find_lost_beam,
    leave_mode,
    load_calibration,
    save_calibration,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

DIFF = 4
SHORTEST_SELECTOR, CM80_SELECTOR = 6, 10

CLEAR_CHANGE_PX = 5
PLA_TRIAL_DAC = 1000
LOST_BEAM_STEP_DAC = 8000
LOST_BEAM_RINGS = 4

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "deflectors.CLA1",
    "deflectors.PLA",
    "deflectors.ShiftBal",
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
        centre_beam(monitor, "PLA", PLA_TRIAL_DAC, SETTLE_S)
    calibration = align(
        monitor, "deflectors.ShiftBal", perturbing="deflectors.CLA1", settle_s=SETTLE_S,
        calibration=load_calibration(find_calibration_file(SIMULATED), "ShiftBal"),
        centre_with="PLA", clear_change=CLEAR_CHANGE_PX,
    )
    save_calibration(find_calibration_file(SIMULATED), "ShiftBal", calibration)

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, DIFF, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but ShiftBal -> its value at the start")
try:
    leave_mode(monitor, DIFF, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.ShiftBal"},
    )
