"""Centre the condenser aperture, as the JEOL alignment guide does.

Goal of the guide: passing through the crossover does not shift the beam. An aperture off the
axis lets through a beam that leans. CL3 below its crossover then puts it on one side, and above
on the other. At X50k, with CLA1 keeping the beam centred:

1. If the hole misses the beam, as after a new gun alignment, the aperture looks for it. It then
   steps to where the beam is brightest.
2. CL3 goes APERTURE_CL3_STEP_DAC below and above its value. The aperture moves until the beam's
   centre is the same at both, after a trial move along x and one along y.

Select the aperture on the console before the script starts: jemwrap does not change the
selection. The test needs a hole that limits the beam, on the simulated NEOARM the 10 um hole. The
simulated gun starts misaligned. Rehearse after gun_alignment.py, as alignment.ipynb does.

At the end every changed value goes back except the aperture position, after an error that too.
Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python centre_aperture.py
"""

import time

import numpy as np

SIMULATED = True  # False at the microscope

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    # The operator chooses the 10 um hole, the one that limits the simulated beam.
    install_simulated_neoarm(condenser_hole=4)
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
    find_aperture_centre,
    centre_beam,
    check_binning,
    cl3_from_below,
    enter_mode,
    leave_mode,
    move_through_crossover,
    search_for_beam,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

# The console's magnification selector 14 is X50k, as the guide asks.
MAG, SELECTOR = 0, 14
# When the hole misses the beam, as after a new gun alignment, the aperture looks for it on rings
# of positions APERTURE_SEARCH_DAC apart. Then it steps that far to where the beam is brightest.
# 30 units are 3 um on the simulated NEOARM, less than the 10 um hole. The values are choices.
APERTURE_SEARCH_DAC, APERTURE_SEARCH_RINGS = 30, 6
# The brightest position is found within this many steps. The value is a choice.
MAX_BRIGHTNESS_STEPS = 10
# The aperture counts as centred when the beam moves less than this through the crossover. The
# value is a choice, a tenth of LARGEST_MOVE_PX.
GOOD_ENOUGH_PX = 1.0
# The largest move through the crossover, after the script, that counts as aligned. The value is
# a choice.
LARGEST_MOVE_PX = 10
# The script waits after each change, longer after a change of the selector. It waits longest
# after a change between MAG and DIFF, because then every lens changes. The waits are choices.
SETTLE_S = 0.2
SETTLE_SELECTOR_S = 1.0
SETTLE_MODE_S = 2.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_SELECTOR_S = SETTLE_MODE_S = 0.0



def beam_counts():
    """Return the counts of the beam on the SightX above the background."""
    frame = take_frame(monitor).astype(float)
    return float((frame - np.median(frame)).sum())


def move_aperture_to_brightest():
    """Step the aperture along x and y, APERTURE_SEARCH_DAC at a time, while the beam brightens."""
    for _ in range(MAX_BRIGHTNESS_STEPS):
        position = np.array(read_value(monitor, "apertures.position"), dtype=int)
        counts = {tuple(position): beam_counts()}
        for step in (X, -X, Y, -Y):
            trial = tuple(int(v) for v in position + APERTURE_SEARCH_DAC * step)
            set_value(monitor, "apertures.position", trial)
            time.sleep(SETTLE_S)
            counts[trial] = beam_counts()
        brightest = max(counts, key=counts.get)
        print(f"aperture -> {brightest} (brightest)")
        set_value(monitor, "apertures.position", brightest)
        time.sleep(SETTLE_S)
        if brightest == tuple(position):
            return


# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA1",
    "apertures.position",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# CL3's lens value at the start. The script brings CL3 back to it from below.
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    print(f"selector -> {SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)
    # CL3 comes to its value from below, as every later change of CL3 does.
    set_lens_from_below(monitor, "CL3", int(read_value(monitor, "lens.CL3")), SETTLE_S)
    search_for_beam(
        monitor, "apertures.position", APERTURE_SEARCH_DAC, APERTURE_SEARCH_RINGS, SETTLE_S
    )
    move_aperture_to_brightest()
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    print(f"aperture selected: {read_value(monitor, 'apertures.selected')}")
    left = find_aperture_centre(monitor, SETTLE_S, GOOD_ENOUGH_PX)
    print(f"the beam moves {np.round(left, 1)} px through the crossover")

    move = np.hypot(*move_through_crossover(monitor, SETTLE_S))
    verdict = "under" if move < LARGEST_MOVE_PX else "not under"
    print(f"at X50k the beam moves {move:.1f} px through the crossover, {verdict} "
          f"{LARGEST_MOVE_PX} px")
    print(f"aperture now {tuple(int(v) for v in read_value(monitor, 'apertures.position'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but the aperture position -> its value at the start")
# reset_to_start runs even if a step before it fails. It brings CL3 back from below.
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "apertures.position"},
    )
