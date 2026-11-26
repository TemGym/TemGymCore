"""Set the condenser's tilt pivot point with the tilt balance, as the JEOL alignment guide does.

The guide has this goal. The beam tilts on the specimen without a shift. The script works in MAG
from X15k to X500k, one magnification at a time. At each magnification, it centres the beam with
CLA1. Then it wobbles the beam tilt CLA2 along x, as the console's Tilt X wobbler does. It sets
TILT BALANCE x where the beam swings least. Then it does the same along y. At the highest
magnification, it wobbles once more and prints the swing, to check the balance.

The script changes the function mode, the selector, CLA1, CLA2 and TiltBal. It keeps the new TiltBal
at the end, because that is its purpose. Every other value goes back to its value at the start.
After an error or Ctrl-C, every value goes back, TiltBal too. It saves nothing. A new TiltBal also
moves the beam. At the magnification of the start, with CLA1 and CLA2 back at their start values,
the beam can be off the SightX. Centre it again, as after any balance change.

The guide also asks for a beam converged with CL3. The script leaves CL3 at the console's value. On
the simulated NEOARM, this value gives a beam of rms radius about 7 px.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder scripts/:
JAX_PLATFORMS=cpu python tilt_balance.py
"""

import time

import numpy as np

SIMULATED = True  # False at the microscope

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    install_simulated_neoarm()
from PyJEM import TEM3, detector, sightx  # noqa: E402

from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import read_value, read_values, reset_to_start, set_value  # noqa: E402
from microscope_functions import (  # noqa: E402
    CENTRING_TRIAL_DAC,
    centre_with,
    check_binning,
    enter_mode,
    leave_mode,
    set_balance,
    wobble,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
# The console's magnification selector, from 9 (X15k) to 24 (X500k). The script sets the balance
# at each of these magnifications in turn.
#
# The script starts at X15k. set_balance changes the balance in steps. Each step may move the beam
# by at most LARGEST_MOVE_PX, so that the beam stays on the SightX. At low magnification, a step of
# the balance moves the beam fewer pixels. So at X15k the steps can be larger, and a few steps
# remove a large error of the balance. At each higher magnification, only a small error is left. A
# few small steps remove it. The guide starts at X200k. There a large error would need more than
# BALANCE_STEPS small steps.
#
# The script goes up one selector at a time. One step raises the magnification about 1.3 times, and
# the beam that CLA1 centred stays on the SightX. A larger jump can take the beam off the SightX.
MAG_SELECTORS = range(9, 25)
# The wobble of CLA2, in DAC units each way. The amplitude of the NEOARM's own tilt wobbler is not
# known. The value is a choice, tried on the simulated NEOARM.
WOBBLE_DAC = 2000
# The script waits after each change before a frame, after a change of the selector, and after a
# change between MAG and DIFF. The last wait is the longest, because then every lens changes. The
# waits are choices.
SETTLE_S = 0.2
SETTLE_SELECTOR_S = 1.0
SETTLE_MODE_S = 2.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_SELECTOR_S = SETTLE_MODE_S = 0.0

# The largest swing at the highest magnification that counts as aligned. The value is a choice.
LARGEST_SWING_PX = 10

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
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
    for selector in MAG_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        print(f"magnification selector {selector}: {read_value(monitor, 'eos.mag')}")
        centre_with(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
        for axis in "xy":
            swing = set_balance(
                monitor,
                "TiltBal",
                axis,
                "CLA2",
                "CLA1",
                WOBBLE_DAC,
                SETTLE_S,
            )
            print(f"tilt {axis} wobble after the balance: swing {np.round(swing, 1)} px")

    # At the highest magnification, the script wobbles once more with the new balance, to check it.
    for axis in "xy":
        swing = np.hypot(*wobble(monitor, "CLA2", axis, WOBBLE_DAC, SETTLE_S))
        verdict = "under" if swing < LARGEST_SWING_PX else "not under"
        print(
            f"tilt {axis} wobble at the highest magnification: the beam swings {swing:.1f} px, "
            f"{verdict} {LARGEST_SWING_PX} px"
        )
    print(f"TiltBal now {tuple(int(v) for v in read_value(monitor, 'deflectors.TiltBal'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but TiltBal -> its value at the start")
# reset_to_start runs even if a step before it fails.
try:
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.TiltBal"},
    )
