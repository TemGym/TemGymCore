"""Align the gun with GUN TILT and GUN SHIFT, as the JEOL alignment guide does.

Goal of the guide: the beam enters CL1 on the axis and parallel to it. First CL3 converges the
beam at spot sizes 5 and 1, at X25k. Then in each round:

1. Gun tilt, at spot size 1 with CL3 a little below the point, X12k up to X50k. The anode
   wobbler moves the crossover along the axis, so a tilted beam moves. GUN2 (GunA2) changes until
   the beam stays still.
2. Gun shift, X25k up to X200k. CLA1 centres the converged beam at spot size 5. GUN1 (GunA1)
   changes until spot size 1 leaves it in place.

Departures from the guide. The guide tilts at X50k. A gun far off swings the beam off the SightX
there, so the script starts lower. The guide centres spot size 1 with GUN1, which overshoots here.
The guide converges once, but under free lens control a new spot size keeps CL3, so the script
converges each. A converged beam hides the anode wobbler, and the table's CL3 spreads it too far.
A change of spot size also changes CL1 and SPOT ALIGN, so a perfect gun can leave a move. Which
GunA is the tilt is not known at the NEOARM, and its anode wobbler must keep step with the frames.
At the end only GunA1 and GunA2 keep their new values, after an error none.
Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python gun_alignment.py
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
    anode_oscillation,
    centre_beam,
    check_binning,
    cl3_from_below,
    converge_beam,
    enter_mode,
    find_beam,
    find_lost_beam,
    leave_mode,
    remove_misalignment,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
# The magnification selectors: 8 is X12k, 11 is X25k, 14 is X50k and 20 is X200k. The gun tilt
# goes up to the guide's X50k. At X12k the anode wobbler swings the beam about a quarter as far.
TILT_SELECTORS = (8, 11, 14)
# The guide raises the magnification "progressively" for the gun shift: X25k, X50k, X100k and
# X200k. The steps between are a choice.
SHIFT_SELECTORS = (11, 14, 17, 20)
# The guide's GUN2 is the tilt and GUN1 the shift. On the simulated NEOARM these are GunA2 and
# GunA1. At the NEOARM this is not known yet.
GUN_TILT, GUN_SHIFT = "deflectors.GunA2", "deflectors.GunA1"
# PyJEM counts the spot sizes from 0. The guide's spot size 1 is 0, and its spot size 5 is 4.
SPOT_1, SPOT_5 = 0, 4
# Each setting first changes by a trial amount, then at most its largest change, a step at a time.
# On the simulated NEOARM 100 units of GUN TILT change the anode test by about 70 px at X50k. 300
# units move the beam off the SightX. 200 units of GUN SHIFT change the spot test by about 30 px at
# X25k. The values are choices.
TILT_TRIAL_DAC, TILT_STEP_DAC, LARGEST_TILT_DAC = 100, 50, 3000
SHIFT_TRIAL_DAC, SHIFT_STEP_DAC, LARGEST_SHIFT_DAC = 200, 200, 3000
SHIFT_START_MAG = 25000
# A beam that is off the SightX is looked for on rings of CLA1 values LOST_BEAM_STEP_DAC apart. At
# X25k 400 units move the beam about a third of the SightX (simulated NEOARM). The values are
# choices. The gun shift divides its steps by the magnification over X25k.
LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS = 400, 6
# A test passes when it moves the beam less than this. The value is a choice.
GOOD_ENOUGH_PX = 2.0
# The gun tilt sets CL3 this far below the point. At X50k the spot-1 beam is then about 28 px rms,
# and the anode wobbler keeps it on the SightX (simulated NEOARM). The value is a choice.
TILT_CL3_BELOW_POINT_DAC = 600
# The largest number of rounds of tilt and shift. The value is a choice.
MAX_ROUNDS = 3
# The script waits after each change, longer after a change of the selector or the spot size.
# It waits longest after a change between MAG and DIFF, because then every lens changes. The waits
# are choices.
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


def go_to(selector):
    """Set the magnification selector and wait."""
    print(f"selector -> {selector}")
    set_value(monitor, "eos.current_mag_selector_id", selector)
    time.sleep(SETTLE_SELECTOR_S)


def go_to_spot(spot, cl3_dac):
    """Set the spot size, then CL3 from below to ``cl3_dac``."""
    print(f"spot size -> {spot + 1}")
    set_value(monitor, "eos.spot_size", spot)
    time.sleep(SETTLE_SELECTOR_S)
    set_lens_from_below(monitor, "CL3", cl3_dac, SETTLE_S)


def spot_size_move(lost_beam_step_dac):
    """Centre the converged beam at spot size 5 and return where spot size 1 puts it (px, x and y).

    A spot-5 beam off the SightX is looked for on rings of CLA1 ``lost_beam_step_dac`` apart.
    """
    go_to_spot(SPOT_5, point_cl3_dac[SPOT_5])
    find_lost_beam(monitor, "CLA1", lost_beam_step_dac, LOST_BEAM_RINGS, SETTLE_S)
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    go_to_spot(SPOT_1, point_cl3_dac[SPOT_1])
    return np.array(find_beam(take_frame(monitor))[:2])


def find_gun_tilt():
    """Change GUN TILT until the anode wobbler leaves the beam in place. Return its move (px)."""
    return remove_misalignment(
        monitor, setting=GUN_TILT,
        measure_misalignment=lambda: anode_oscillation(monitor, SETTLE_S),
        trial_dac=TILT_TRIAL_DAC, largest_dac=LARGEST_TILT_DAC, step_dac=TILT_STEP_DAC,
        centring="CLA1", settle_s=SETTLE_S, good_enough=GOOD_ENOUGH_PX,
    )


def find_gun_shift(magnification):
    """Change GUN SHIFT until spot size 1 leaves the beam where spot size 5 had it. Return the move.

    The trial change, the steps and the search for a lost beam shrink as ``magnification`` grows.
    """
    shrink = SHIFT_START_MAG / magnification
    return remove_misalignment(
        monitor, setting=GUN_SHIFT,
        measure_misalignment=lambda: spot_size_move(round(LOST_BEAM_STEP_DAC * shrink)),
        trial_dac=round(SHIFT_TRIAL_DAC * shrink), largest_dac=LARGEST_SHIFT_DAC,
        step_dac=round(SHIFT_STEP_DAC * shrink),
        centring="CLA1", settle_s=SETTLE_S, good_enough=GOOD_ENOUGH_PX,
    )


check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# CL3's lens value at the start. A change of spot size moves CL3 with the spot table. At the end
# the script brings CL3 back to this value from below.
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    # The spot table's CL3 at each spot size. It must be read before the first change of CL3,
    # because free lens control then holds CL3.
    go_to(SHIFT_SELECTORS[0])
    table_cl3_dac = {}
    for spot in (SPOT_5, SPOT_1):
        print(f"spot size -> {spot + 1}")
        set_value(monitor, "eos.spot_size", spot)
        time.sleep(SETTLE_SELECTOR_S)
        table_cl3_dac[spot] = int(read_value(monitor, "lens.CL3"))
    point_cl3_dac = {}
    for spot in (SPOT_5, SPOT_1):
        print(f"spot size {spot + 1}: CL3 converges the beam at X25k")
        print(f"spot size -> {spot + 1}")
        set_value(monitor, "eos.spot_size", spot)
        time.sleep(SETTLE_SELECTOR_S)
        point_cl3_dac[spot] = converge_beam(monitor, table_cl3_dac[spot], SETTLE_S)
        print(f"spot size {spot + 1}: the beam is smallest at CL3 {point_cl3_dac[spot]}")

    for round_number in range(1, MAX_ROUNDS + 1):
        print(f"gun tilt, round {round_number}, from X12k up to X50k at spot size 1")
        go_to_spot(SPOT_1, point_cl3_dac[SPOT_1] - TILT_CL3_BELOW_POINT_DAC)
        for selector in TILT_SELECTORS:
            go_to(selector)
            print(f"magnification selector {selector}: {read_value(monitor, 'eos.mag')}")
            find_lost_beam(monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S)
            left = find_gun_tilt()
            print(f"gun tilt: the anode wobbler moves the beam {np.round(left, 1)} px")

        print(f"gun shift, round {round_number}, from X25k up to X200k")
        for selector in SHIFT_SELECTORS:
            go_to(selector)
            magnification = read_value(monitor, "eos.mag")
            print(f"magnification selector {selector}: {magnification}")
            move = find_gun_shift(magnification)
            print(f"gun shift: spot size 5 to 1 moves the beam {np.round(move, 1)} px")

        go_to(TILT_SELECTORS[-1])
        go_to_spot(SPOT_1, point_cl3_dac[SPOT_1] - TILT_CL3_BELOW_POINT_DAC)
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
        wobble = np.hypot(*anode_oscillation(monitor, SETTLE_S))
        move = np.hypot(*spot_size_move(round(LOST_BEAM_STEP_DAC * SHIFT_START_MAG / 50000)))
        print(f"round {round_number} at X50k: the anode wobbler moves the beam {wobble:.1f} px, "
              f"spot size 5 to 1 moves it {move:.1f} px")
        if wobble < GOOD_ENOUGH_PX:
            break
    else:
        print(f"after {MAX_ROUNDS} rounds the anode wobbler still moves the beam {wobble:.1f} px")
    if not move < GOOD_ENOUGH_PX:
        print(f"spot size 5 to 1 still moves the beam {move:.1f} px at X50k. If this is large, "
              "check SPOT ALIGN and CL1.")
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
