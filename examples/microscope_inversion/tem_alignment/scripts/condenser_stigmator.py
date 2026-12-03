"""Make the converged beam round with the condenser stigmator (CLs), as the JEOL guide asks.

Goal of the guide: the beam is circular. An astigmatic beam focuses along one direction before the
other, so near its crossover the spot is an ellipse. Close to the focus it is a line, whose shape
CLs hardly changes. So at X100k the script lowers CL3 in steps of CL3_STEP_DAC until the spot is
SPREAD_RMS_PX wide. It sets CLs at 3 x 3 values, fits the spot's ellipticity (two numbers,
beam_shape), and sets CLs where it is zero. Then it prints the ellipticity as far above the
console's CL3.
The guide works at X200k and converges the beam. An exact focus shows no shape, and at X200k the
ellipse overfills the SightX on the simulated NEOARM, so the script works at X100k.

The objective stigmator (OLs) also stretches the spot. It must be right first, or CLs makes up for
it. At the end every changed value goes back except CLs, after an error that too.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python condenser_stigmator.py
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
from PyJEM import TEM3, detector, sightx  # noqa: E402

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
    align_setting,
    beam_shape,
    centre_beam,
    check_beam_on_sightx,
    check_binning,
    cl3_from_below,
    enter_mode,
    find_beam,
    find_calibration_file,
    find_lost_beam,
    leave_mode,
    load_calibration,
    save_calibration,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X50K_TO_X100K_SELECTORS = range(14, 18)
CL3_STEP_DAC = 100

LOST_BEAM_STEP_DAC = 50
LOST_BEAM_RINGS = 6
SPREAD_RMS_PX = 60
LARGEST_CL3_STEPS = 30

FIRST_STEP_DAC = 1
LARGEST_STEP_DAC = 8192
CLEAR_CHANGE = 0.1
GOOD_ENOUGH_ELLIPTICITY = 0.05

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA1",
    "deflectors.CLs",
)


def measure_centred_shape():
    """Centre the spot with CLA1 and return its ellipticity (e1, e2), NaN without a whole beam."""
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    return beam_shape(take_frame(monitor))


check_binning(monitor)
check_beam_on_sightx(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    cl3_under = cl3
    set_lens_from_below(monitor, "CL3", cl3_under, SETTLE_S)
    for selector in X50K_TO_X100K_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        find_lost_beam(monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S)
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    while find_beam(take_frame(monitor))[2] < SPREAD_RMS_PX:
        if cl3 - cl3_under >= LARGEST_CL3_STEPS * CL3_STEP_DAC:
            raise RuntimeError(f"the spot stays under {SPREAD_RMS_PX} px rms to CL3 {cl3_under}")
        cl3_under -= CL3_STEP_DAC
        set_lens_from_below(monitor, "CL3", cl3_under, SETTLE_S)
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    calibrations = find_calibration_file(SIMULATED)
    left, calibration = align_setting(
        monitor, "deflectors.CLs", lambda: beam_shape(take_frame(monitor)),
        first_dac=FIRST_STEP_DAC,
        largest_dac=LARGEST_STEP_DAC,
        clear_change=CLEAR_CHANGE,
        good_enough=GOOD_ENOUGH_ELLIPTICITY,
        centring="CLA1",
        settle_s=SETTLE_S,
        calibration=load_calibration(calibrations, "CLs"),
    )
    save_calibration(calibrations, "CLs", calibration)

    set_lens_from_below(monitor, "CL3", 2 * cl3 - cl3_under, SETTLE_S)
    if np.isnan(find_beam(take_frame(monitor))[0]):
        print("above the crossover the spot is too large to measure at X100k")
    else:
        ellipticity = np.hypot(*measure_centred_shape())
        print(f"above the crossover the spot's ellipticity is {ellipticity:.3f}")

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but CLs -> its value at the start")
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.CLs"},
    )
