"""Align the gun with its shift and tilt, as the JEOL alignment guide does.

The guide has two goals. The beam leaves the gun parallel to the axis (gun tilt), and it leaves
on the axis (gun shift). It has a test for each:

- Gun tilt: the anode (A2) wobbler changes the gun lens to and fro. A beam that is off the axis
  there moves with it. At the end the beam only grows and shrinks about a fixed point.
- Gun shift: a change from spot size 5 to spot size 1 moves the beam. At the end it does not.

The guide adjusts the tilt (GUN2) with the first test and the shift (GUN1) with the second, and
goes between them. On the simulated NEOARM each test depends on both. Which of GunA1 and GunA2 is
the tilt is not known at the NEOARM either. So the script measures both tests at once, four
numbers, and changes GunA1 and GunA2 together until all four are small (bring_to_zero). It works
from X25k to X50k, as the guide starts. At each magnification, the measurement is this:

1. Spot size 5. CLA1 centres the beam.
2. Spot size 1. The beam's distance from the middle is the move of the spot-size test.
3. The anode wobbler goes on for two frames. The beam's move between them is the swing.

The swing keeps its sign only if the two frames see the two sides of the wobbler in the same order
each time. The simulated wobbler changes side at each frame. A real wobbler swings continuously,
and a frame may catch any point of the swing. Check at the NEOARM that the wobbler and the frames
keep step before trusting the gun's result.

At X50k the script prints the move and the swing, to check the gun.

The script changes the function mode, the selector, the spot size, CL3 (through the spot
size), CLA1, GunA1, GunA2 and the anode wobbler. It keeps the new GunA1 and GunA2 at the end,
because that is its purpose. Every other value goes back to its value at the start, CL3 from
below. After an error or Ctrl-C, every value goes back, the gun too. It saves nothing. A new gun
alignment moves the beam, so centre it again afterwards.

On the simulated NEOARM the tests also see CL1 and CL3, which sit off the axis. So the gun ends
where the two tests are small, up to about 550 units from the gun's own error.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder scripts/:
JAX_PLATFORMS=cpu python gun_alignment.py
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
    bring_to_zero,
    centre_with,
    check_binning,
    cl3_from_below,
    enter_mode,
    find_beam,
    leave_mode,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
# The console's magnification selector 11 is X25k and 14 is X50k, the guide's magnifications. At
# X25k a large gun error still leaves the beam on the SightX at both spot sizes.
MAG_SELECTORS = (11, 14)
# PyJEM counts the spot sizes from 0. The guide's spot size 1 is 0, and its spot size 5 is 4.
SPOT_1, SPOT_5 = 0, 4
# The first nudge of GunA1 and GunA2 that measures how they change the two tests, and the largest
# change in one step, in DAC units. The values are choices, tried on the simulated NEOARM.
TRIAL_DAC = 200
LARGEST_STEP_DAC = 2000
# The gun counts as aligned when the four numbers are this small together (px). The value is a
# choice.
SETTLED_PX = 1.0
# The largest move and swing at X50k that count as aligned. The value is a choice.
LARGEST_MOVE_PX = 10
# The script waits before a frame after each change. It waits longer after a change of the
# selector or the spot size. It waits longest after a change between MAG and DIFF, because then
# every lens changes. The waits are choices.
SETTLE_S = 0.2
SETTLE_SELECTOR_S = 1.0
SETTLE_MODE_S = 2.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_SELECTOR_S = SETTLE_MODE_S = 0.0

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "eos.spot_size",
    "deflectors.CLA1",
    "deflectors.GunA1",
    "deflectors.GunA2",
    "gun.a2_wobbler",
    "lens.CL3",
)


def gun_tests():
    """Return the beam's move from spot size 5 to 1 and its swing under the anode wobbler (px).

    The result is (move x, move y, swing x, swing y). It is NaN where the beam left the SightX.
    """
    print("spot size -> 5")
    set_value(monitor, "eos.spot_size", SPOT_5)
    time.sleep(SETTLE_SELECTOR_S)
    try:
        centre_with(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    except RuntimeError as error:
        print(f"spot size 5: {error}")
        return np.full(4, np.nan)
    print("spot size -> 1")
    set_value(monitor, "eos.spot_size", SPOT_1)
    time.sleep(SETTLE_SELECTOR_S)
    move = np.array(find_beam(take_frame(monitor))[:2])
    print("anode wobbler -> on")
    set_value(monitor, "gun.a2_wobbler", True)
    time.sleep(SETTLE_S)
    one_side = np.array(find_beam(take_frame(monitor))[:2])
    other_side = np.array(find_beam(take_frame(monitor))[:2])
    print("anode wobbler -> off")
    set_value(monitor, "gun.a2_wobbler", False)
    time.sleep(SETTLE_S)
    return np.concatenate([move, one_side - other_side])


check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# CL3's lens value at the start. A change of spot size moves CL3 with the spot table. At the end
# the script brings CL3 back to this value from below.
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    for selector in MAG_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        print(f"magnification selector {selector}: {read_value(monitor, 'eos.mag')}")
        tests = bring_to_zero(
            monitor,
            ("GunA1", "GunA2"),
            gun_tests,
            TRIAL_DAC,
            LARGEST_STEP_DAC,
            SETTLED_PX,
            SETTLE_S,
        )
        print(f"spot size 5 to 1 moves the beam {np.round(tests[:2], 1)} px")
        print(f"the anode wobbler swings the beam {np.round(tests[2:], 1)} px")

    tests = gun_tests()
    for name, pair in (
        ("spot size 5 to 1 moves", tests[:2]),
        ("the anode wobbler swings", tests[2:]),
    ):
        size = np.hypot(*pair)
        verdict = "under" if size < LARGEST_MOVE_PX else "not under"
        print(f"at X50k {name} the beam {size:.1f} px, {verdict} {LARGEST_MOVE_PX} px")
    for name in ("GunA1", "GunA2"):
        print(f"{name} now {tuple(int(v) for v in read_value(monitor, f'deflectors.{name}'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but GunA1 and GunA2 -> its value at the start")
# reset_to_start runs even if a step before it fails. It brings CL3 back from below.
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {
            key: value
            for key, value in values_at_start.items()
            if key not in ("deflectors.GunA1", "deflectors.GunA2")
        },
    )
