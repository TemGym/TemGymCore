"""Set the condenser's shift pivot point with the shift balance, as the JEOL alignment guide does.

The guide has this goal. The beam shifts on the specimen without a tilt. In DIFF, the SightX shows
the beam's angle. A pure shift does not move the diffraction spot. The script works in DIFF from
30 cm to 150 cm, one camera length at a time. At each camera length, it centres the spot with the
projector deflector PLA (diffraction shift). Then it wobbles the beam shift CLA1 along x, as the
console's Shift X wobbler does. It sets SHIFT BALANCE x where the spot swings least. Then it does
the same along y. At the longest camera length, it wobbles once more and prints the swing, to
check the balance. Run the script after tilt_balance.py, as the guide does.

The script changes the function mode, the selector, CLA1, PLA and ShiftBal. It keeps the new
ShiftBal at the end, because that is its purpose. Every other value goes back to its value at the
start. After an error or Ctrl-C, every value goes back, ShiftBal too. It saves nothing. A new
ShiftBal also moves the beam. At the camera length of the start, with CLA1 and PLA back at their
start values, the beam can be off the SightX. Centre it again, as after any balance change.

The guide also asks for the smallest diffraction spot with CL3 and a focused caustic with DIFF
FOCUS (IL1). It also asks for ANGLE BALANCE where the swing is oval. The script leaves CL3 and IL1
at the console's values. It does not touch AngBal, because jemwrap does not let a script set it.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder scripts/:
JAX_PLATFORMS=cpu python shift_balance.py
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

DIFF = 4
# The console's camera length selector, from 6 (30 cm) to 13 (150 cm). The script sets the balance
# at each of these camera lengths in turn, from short to long, as the guide does. In DIFF the spot
# moves by the camera length times the tilt that the shift wobble leaves. So a longer camera length
# shows a smaller tilt, and the balance gets more exact at each step. One selector at a time keeps
# the centred spot on the SightX.
DIFF_SELECTORS = range(6, 14)
# The wobble of CLA1, in DAC units each way. The value is a choice, tried on the simulated NEOARM.
WOBBLE_DAC = 70
# The projector deflector PLA (diffraction shift) keeps the pattern in the middle. PLA does not
# change the illumination. Beam tilt (CLA2) would change it. PLA_TRIAL_DAC is the first trial kick
# of PLA. The value is a choice, tried on the simulated NEOARM.
PLA_TRIAL_DAC = 1000
# The script waits after each change before a frame, after a change of the selector, and after a
# change between MAG and DIFF. The last wait is the longest, because then every lens changes. The
# waits are choices.
SETTLE_S = 0.2
SETTLE_SELECTOR_S = 1.0
SETTLE_MODE_S = 2.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_SELECTOR_S = SETTLE_MODE_S = 0.0

# The largest swing at the longest camera length that counts as aligned. The value is a choice.
LARGEST_SWING_PX = 10

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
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
    for selector in DIFF_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        print(f"camera length selector {selector}: {read_value(monitor, 'eos.mag')} cm")
        centre_with(monitor, "PLA", PLA_TRIAL_DAC, SETTLE_S)
        for axis in "xy":
            swing = set_balance(
                monitor,
                "ShiftBal",
                axis,
                "CLA1",
                "PLA",
                WOBBLE_DAC,
                SETTLE_S,
                centring_trial_dac=PLA_TRIAL_DAC,
            )
            print(f"shift {axis} wobble after the balance: swing {np.round(swing, 1)} px")

    # At the longest camera length, the script wobbles once more with the new balance, to check it.
    for axis in "xy":
        swing = np.hypot(*wobble(monitor, "CLA1", axis, WOBBLE_DAC, SETTLE_S))
        verdict = "under" if swing < LARGEST_SWING_PX else "not under"
        print(
            f"shift {axis} wobble at the longest camera length: the spot swings {swing:.1f} px, "
            f"{verdict} {LARGEST_SWING_PX} px"
        )
    print(f"ShiftBal now {tuple(int(v) for v in read_value(monitor, 'deflectors.ShiftBal'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, DIFF, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but ShiftBal -> its value at the start")
# reset_to_start runs even if a step before it fails.
try:
    leave_mode(monitor, DIFF, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.ShiftBal"},
    )
