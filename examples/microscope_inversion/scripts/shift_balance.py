"""Set the condenser's shift pivot point with SHIFT BALANCE, as the JEOL alignment guide does.

Goal of the guide: the beam shifts on the specimen without a tilt. In DIFF the SightX shows the
beam's angle, so a pure shift does not move the spot. The guide says "Increase Camera Length and
repeat". So at each camera length from 30 cm to 150 cm, one at a time, the script does this:

1. PLA (diffraction shift) centres the spot.
2. CLA1 goes 70 units to each side along x, with a frame at each side. This is the Shift X
   wobbler, step by step. ShiftBal x changes until the spot is at the same place in both frames.
3. The same along y. Then x and y again, until the x wobble is still after y (at most 3 rounds).

At 150 cm a last wobble checks the result and prints whether the spot moves less than 10 px.
ShiftBal stays either way. Run it after tilt_balance.py, as the guide does.

The script changes the function mode, the selector, CLA1, PLA and ShiftBal. At the end every value
goes back except ShiftBal. After an error or Ctrl-C, ShiftBal goes back too. It leaves CL3, DIFF
FOCUS (IL1) and ANGLE BALANCE as they are, which jemwrap does not let a script set.

Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python shift_balance.py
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
    X,
    Y,
    centre_beam,
    check_binning,
    enter_mode,
    find_lost_beam,
    leave_mode,
    find_pivot_point,
    oscillation,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

DIFF = 4
# The camera length selectors 6 (30 cm) to 13 (150 cm), short to long. The spot moves by the camera
# length times the tilt that the wobble leaves, so each longer camera length shows a smaller tilt.
DIFF_SELECTORS = range(6, 14)
# CLA1 goes this many DAC units to each side. The value is a choice, tried on the simulated NEOARM.
WOBBLE_DAC = 70
# At each camera length ShiftBal stops changing once the spot moves less than this between the two
# sides. The value is a choice, a third of the limit at 150 cm.
GOOD_ENOUGH_PX = 3.0
# A spot that is off the SightX after a step up in camera length is looked for on rings of PLA
# values LOST_BEAM_STEP_DAC apart. 8000 units of PLA move the spot about 120 px on the simulated
# NEOARM, a quarter of the SightX. The values are choices.
LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS = 8000, 4
# The largest number of rounds of x and y at one camera length. The value is a choice.
MAX_ROUNDS = 3
# PLA (diffraction shift) keeps the pattern in the middle without a change of the illumination.
# PLA_TRIAL_DAC is its first trial kick. The value is a choice, tried on the simulated NEOARM.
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

# The largest oscillation at the longest camera length that counts as aligned. The value is a
# choice.
LARGEST_OSCILLATION_PX = 10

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
        find_lost_beam(monitor, "PLA", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, PLA_TRIAL_DAC)
        centre_beam(monitor, "PLA", PLA_TRIAL_DAC, SETTLE_S)
        # The guide iterates x and y: a change of ShiftBal y can move the x oscillation again. A
        # round ends with a check of x, and the rounds end when that check is under GOOD_ENOUGH_PX.
        for round_number in range(1, MAX_ROUNDS + 1):
            for axis, direction in (("x", X), ("y", Y)):
                left = find_pivot_point(
                    monitor, "ShiftBal", direction, "CLA1", WOBBLE_DAC, "PLA", PLA_TRIAL_DAC,
                    SETTLE_S, GOOD_ENOUGH_PX,
                )
                print(f"round {round_number}, shift {axis}: oscillation {np.round(left, 1)} px")
            x_left = np.hypot(*oscillation(monitor, "CLA1", WOBBLE_DAC * X, SETTLE_S))
            print(f"round {round_number}, shift x after y: oscillation {x_left:.1f} px")
            if x_left < GOOD_ENOUGH_PX:
                break

    # At the longest camera length, the script wobbles once more with the new balance, to check it.
    for axis, direction in (("x", X), ("y", Y)):
        left = np.hypot(*oscillation(monitor, "CLA1", WOBBLE_DAC * direction, SETTLE_S))
        verdict = "under" if left < LARGEST_OSCILLATION_PX else "not under"
        print(
            f"shift {axis} wobble at the longest camera length: the spot oscillates {left:.1f} px, "
            f"{verdict} {LARGEST_OSCILLATION_PX} px"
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
