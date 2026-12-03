"""Set the HT centre with the beam tilt CLA2, as the JEOL alignment guide asks.

Goal of the guide: with the HT wobbler on, the image breathes about the middle of the screen and
does not oscillate to the side. A beam tilted against the objective's axis lands elsewhere when
the high tension changes, so the image oscillates. The script works at X30k with CL3 spreading
the beam over a specimen with features. It measures how far the features oscillate over FRAMES
frames with the HT wobbler on. The square of that oscillation is a quadratic in CLA2. The script
fits it over 3 x 3 values of CLA2 and sets CLA2 where it is smallest.
The guide works at X500k and adjusts CLA2 by hand. A frame does not say on which side of the
wobble it was taken, so the script uses only the size of the oscillation.

At the end every changed value goes back except CLA2, after an error that too.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python ht_centre.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

SIMULATED = True

if SIMULATED:
    from simulated_neoarm import CROSS_GRATING, install_simulated_neoarm

    install_simulated_neoarm(specimen=CROSS_GRATING)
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
    align_setting,
    check_binning,
    cl3_from_below,
    enter_mode,
    feature_shift,
    leave_mode,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X30K_SELECTOR = 12
CL3_SPREAD_DAC = 3000
FRAMES = 6

FIRST_STEP_DAC = 1
LARGEST_STEP_DAC = 1024
CLEAR_CHANGE_PX2 = 4

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


def measure_oscillation_squared():
    """Return the square of how far the features oscillate with the HT wobbler (px²).

    The features' positions in FRAMES frames lie along a line. Twice their standard deviation
    along it is the distance between the sides of the wobble.
    """
    frames = [take_frame(monitor) for _ in range(FRAMES)]
    positions = np.array([feature_shift(frames[0], frame) for frame in frames])
    largest_variance = np.linalg.eigvalsh(np.cov(positions.T, bias=True))[-1]
    return np.array([4 * largest_variance])


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA2",
    "gun.ht_wobbler",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    print(f"selector -> {X30K_SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", X30K_SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)
    set_lens_from_below(monitor, "CL3", int(read_value(monitor, "lens.CL3")) + CL3_SPREAD_DAC,
                        SETTLE_S)
    print("HT wobbler -> on")
    set_value(monitor, "gun.ht_wobbler", True)

    left_px2, _ = align_setting(
        monitor, "deflectors.CLA2", measure_oscillation_squared,
        first_dac=FIRST_STEP_DAC,
        largest_dac=LARGEST_STEP_DAC,
        clear_change=CLEAR_CHANGE_PX2,
        settle_s=SETTLE_S,
        smallest=True,
    )
    print(f"the HT wobbler oscillates the image {np.sqrt(left_px2[0]):.1f} px")

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but CLA2 -> its value at the start")
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.CLA2"},
    )
