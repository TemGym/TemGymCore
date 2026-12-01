"""Set the condenser's tilt pivot point with TILT BALANCE, as the JEOL alignment guide does.

Goal of the guide: the beam tilts on the specimen without a shift. The guide starts at 200K and
says "Increase Magnification and repeat". So the script goes to X200k. If the beam is off the
SightX there, it goes up from the start one magnification at a time, with the beam centred. Then
at each magnification from X200k up to X500k, while the beam stays small enough for the SightX:

1. CLA1 centres the beam.
2. CLA2 goes 2000 units to each side along x, with a frame at each side. This is the Tilt X
   wobbler, step by step. TiltBal x changes until the beam is at the same place in both frames.
3. The same along y. Then x and y again, until the x wobble is still after y (at most 3 rounds).

At the last magnification a wobble checks the result and prints whether the beam moves less than
10 px.
TiltBal stays either way. A balance cannot remove an oscillation across its own direction.

The script changes the function mode, the selector, CLA1, CLA2 and TiltBal. At the end every
value goes back except TiltBal. After an error or Ctrl-C, TiltBal goes back too. CL3 stays at the
console's value. Centre the beam again afterwards, as after any balance change.

Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python tilt_balance.py
"""

import time

import numpy as np

SIMULATED = True  # False at the microscope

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
    X,
    Y,
    centre_beam,
    check_binning,
    enter_mode,
    find_beam,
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

MAG = 0
# The magnification selectors 20 (X200k) to 24 (X500k), one step at a time, as the guide does. A
# step raises the magnification about 1.25 times, so the beam that CLA1 centred stays on the SightX.
MAG_SELECTORS = range(20, 25)
# CLA2 goes this many DAC units to each side. The amplitude of the NEOARM's own tilt wobbler is
# not known. The value is a choice, tried on the simulated NEOARM.
WOBBLE_DAC = 2000
# At each magnification TiltBal stops changing once the beam moves less than this between the two
# sides. The value is a choice, a third of the 10 px limit. On the simulated NEOARM the balance
# cannot change 1 to 2 px of the oscillation. A smaller value only adds frames.
GOOD_ENOUGH_PX = 3.0
# A beam that is off the SightX after a step up in magnification is looked for on rings of CLA1
# values LOST_BEAM_STEP_DAC apart. At X500k 20 units of CLA1 move the beam about 90 px
# (neoarm_response.json), so 50 units are about half the SightX. The values are choices.
LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS = 50, 6
# The largest number of rounds of x and y at one magnification. The value is a choice.
MAX_ROUNDS = 3
# The script waits after each change before a frame, after a change of the selector, and after a
# change between MAG and DIFF. The last wait is the longest, because then every lens changes. The
# waits are choices.
SETTLE_S = 0.2
SETTLE_SELECTOR_S = 1.0
SETTLE_MODE_S = 2.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_SELECTOR_S = SETTLE_MODE_S = 0.0

# The script goes up only while the beam's rms radius at the next magnification stays at most
# this. 2 rms is about the edge of a round beam. About 70 px of the SightX's 239 px half width then
# remain for the wobble and the centring. The value is a choice.
LARGEST_BEAM_RMS_PX = 85
# The largest oscillation at the last magnification that counts as aligned. The value is a choice.
LARGEST_OSCILLATION_PX = 10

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
    # Straight to X200k. If the beam is off the SightX there, the script goes back to the start.
    # Then it goes up one selector at a time and centres the beam at each.
    start_selector = int(read_value(monitor, "eos.current_mag_selector_id"))
    print(f"selector -> {MAG_SELECTORS[0]}")
    set_value(monitor, "eos.current_mag_selector_id", MAG_SELECTORS[0])
    time.sleep(SETTLE_SELECTOR_S)
    if np.isnan(find_beam(take_frame(monitor))[0]):
        if start_selector >= MAG_SELECTORS[0]:
            raise RuntimeError("no whole beam on the SightX at X200k: centre it there, then start")
        print("the beam is off the SightX at the first magnification: up from the start instead")
        for selector in range(start_selector, MAG_SELECTORS[0]):
            print(f"selector -> {selector}")
            set_value(monitor, "eos.current_mag_selector_id", selector)
            time.sleep(SETTLE_SELECTOR_S)
            print(f"magnification selector {selector}: {read_value(monitor, 'eos.mag')}")
            centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    # The beam's rms radius at the last magnification, and that magnification.
    beam_rms_px, last_magnification = None, None
    for selector in MAG_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        magnification = read_value(monitor, "eos.mag")
        if last_magnification is not None:
            next_rms_px = beam_rms_px * magnification / last_magnification
            if next_rms_px > LARGEST_BEAM_RMS_PX:
                print(
                    f"at X{magnification // 1000}k the beam would be about {next_rms_px:.0f} px "
                    f"rms, larger than {LARGEST_BEAM_RMS_PX} px: the script stops at "
                    f"X{last_magnification // 1000}k"
                )
                print(f"selector -> {selector - 1}")
                set_value(monitor, "eos.current_mag_selector_id", selector - 1)
                time.sleep(SETTLE_SELECTOR_S)
                break
        print(f"magnification selector {selector}: {magnification}")
        find_lost_beam(
            monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, CENTRING_TRIAL_DAC
        )
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
        # The guide iterates x and y: a change of TiltBal y can move the x oscillation again. A
        # round ends with a check of x, and the rounds end when that check is under GOOD_ENOUGH_PX.
        for round_number in range(1, MAX_ROUNDS + 1):
            for axis, direction in (("x", X), ("y", Y)):
                left = find_pivot_point(
                    monitor, "TiltBal", direction, "CLA2", WOBBLE_DAC, "CLA1", CENTRING_TRIAL_DAC,
                    SETTLE_S, GOOD_ENOUGH_PX,
                )
                print(f"round {round_number}, tilt {axis}: oscillation {np.round(left, 1)} px")
            x_left = np.hypot(*oscillation(monitor, "CLA2", WOBBLE_DAC * X, SETTLE_S))
            print(f"round {round_number}, tilt x after y: oscillation {x_left:.1f} px")
            if x_left < GOOD_ENOUGH_PX:
                break
        beam_rms_px = find_beam(take_frame(monitor))[2]
        last_magnification = magnification
        print(f"at X{magnification // 1000}k the beam is {beam_rms_px:.0f} px rms")

    # At the last magnification, the script wobbles once more with the new balance, to check it.
    for axis, direction in (("x", X), ("y", Y)):
        left = np.hypot(*oscillation(monitor, "CLA2", WOBBLE_DAC * direction, SETTLE_S))
        verdict = "under" if left < LARGEST_OSCILLATION_PX else "not under"
        print(
            f"tilt {axis} wobble at X{last_magnification // 1000}k, the highest magnification "
            f"used: the beam oscillates {left:.1f} px, "
            f"{verdict} {LARGEST_OSCILLATION_PX} px"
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
