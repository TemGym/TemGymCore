"""Set TILT BALANCE so that CLA2 tilts the beam about a point on the specimen.

The script converges the beam with CL3 at X50k, as the guide asks. It then goes up to X200k one
magnification at a time, with CLA1 keeping the beam in the middle of the SightX. The condenser
stigmator must be right first, or the converged beam is a line. At X200k the script perturbs CLA2
on a 3 x 3 grid and fits how far the beam shifts on the SightX per CLA2 unit. It sets TiltBal at
3 x 3 values, fits that shift, and sets TiltBal where it is zero (align in microscope_functions.py).
The guide adjusts TILT BALANCE by hand instead. How far one unit of TiltBal raises or lowers the
pivot point is not known. So the first run doubles the CLA2 grid and the TiltBal step from 1 unit
until the beam answers. Later runs take them, and the fitted shift, from the calibration file and
jump to the zero. The objective must be in focus on the specimen.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python tilt_balance.py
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
    CENTRING_TRIAL_DAC,
    align,
    centre_beam,
    check_beam_on_sightx,
    check_binning,
    cl3_from_below,
    converge_beam,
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

MAG = 0
X50K_SELECTOR, X200K_SELECTOR = 14, 20

LOST_BEAM_STEP_DAC = 50
LOST_BEAM_RINGS = 6


SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA1",
    "deflectors.CLA2",
    "deflectors.TiltBal",
)
check_binning(monitor)
check_beam_on_sightx(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)

    print(f"selector -> {X50K_SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", X50K_SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)
    converge_beam(monitor, cl3, SETTLE_S, LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS)
    find_lost_beam(
        monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, CENTRING_TRIAL_DAC
    )
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    for selector in range(X50K_SELECTOR + 1, X200K_SELECTOR + 1):
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        find_lost_beam(
            monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, CENTRING_TRIAL_DAC
        )
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    calibration = align(
        monitor, "deflectors.TiltBal", perturbing="deflectors.CLA2", settle_s=SETTLE_S,
        calibration=load_calibration(find_calibration_file(SIMULATED), "TiltBal"),
        centre_with="CLA1",
    )
    save_calibration(find_calibration_file(SIMULATED), "TiltBal", calibration)

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but TiltBal -> its value at the start")
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.TiltBal"},
    )
