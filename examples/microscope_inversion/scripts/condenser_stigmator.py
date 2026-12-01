"""Make the converged beam round with the condenser stigmator, as the JEOL alignment guide does.

Goal of the guide: the beam is circular. At X200k CL3 converges the beam, the condenser
stigmator (CLs) makes the spot round, and the spot is checked on both sides of the crossover.
An astigmatic beam focuses along one direction before the other. Near its crossover the spot is
then an ellipse, turned by 90 degrees between the two sides.

1. The script goes up from X50k to X100k, one magnification at a time. CLA1 centres the spot at
   each, so that it stays on the SightX. CL3 sits CL3_UNDER_DAC below the console's value, about
   400 units below the focus. The guide converges the beam instead: an exact focus shows no shape.
2. The spot's ellipticity is two numbers (beam_shape). The script adjusts CLs until both are near
   zero. CLA1 centres the spot before each measurement.
3. CL3 goes CL3_OVER_DAC above its value, and the script prints the spot's ellipticity there.

Departure from the guide. The guide works at X200k. Close to the focus the astigmatic spot is a
line, and a change of CLs does not change a line's shape. Far enough from the focus for an ellipse,
the spot at X200k overfills the SightX on the simulated NEOARM. So the script works at X100k.

The objective stigmator (OLs) waits with the other alignments of the objective lens. Its error
also stretches the spot on the SightX, and the stretch also turns through the crossover. So CLs
makes up for it, and the objective stigmator must be right first. alignment.ipynb and the console
set it right before they run the script.

At the end every changed value goes back except CLs, after an error that too.
Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python condenser_stigmator.py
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
    beam_shape,
    centre_beam,
    check_binning,
    cl3_from_below,
    enter_mode,
    find_beam,
    leave_mode,
    set_lens_from_below,
    remove_misalignment,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
# The console's magnification selectors, from 14 (X50k) to 17 (X100k).
MAG_SELECTORS = range(14, 18)
# How far CL3 goes below and above its value (DAC). The console's CL3 sits about 110 units above
# the focus (simulated NEOARM, matched to the real one). So the spot is about 400 units from the
# focus on each side, 50 px rms at X100k. 200 units from the focus it is a line. Choices.
CL3_UNDER_DAC = 500
CL3_OVER_DAC = 300
# CLs first changes by TRIAL_DAC, then at most LARGEST_CHANGE_DAC in one go, STEP_DAC at a time. The
# values are choices, tried on the simulated NEOARM.
TRIAL_DAC, LARGEST_CHANGE_DAC, STEP_DAC = 200, 2000, 500
# The spot counts as round when its ellipticity is under this. The value is a choice.
GOOD_ENOUGH_ELLIPTICITY = 0.05
# The script waits after each change, longer after a change of the selector. It waits longest
# after a change between MAG and DIFF, because then every lens changes. The waits are choices.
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
    "lens.CL3",
    "deflectors.CLA1",
    "deflectors.CLs",
)


def centred_shape():
    """Centre the spot with CLA1 and return its ellipticity (e1, e2), NaN without a whole beam."""
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    return beam_shape(take_frame(monitor))


def find_stigmator_setting():
    """Change COND STIG until the spot below the crossover is round. Return its ellipticity."""
    return remove_misalignment(
        monitor, setting="deflectors.CLs", measure_misalignment=centred_shape,
        trial_dac=TRIAL_DAC, largest_dac=LARGEST_CHANGE_DAC, step_dac=STEP_DAC, centring="CLA1",
        settle_s=SETTLE_S, good_enough=GOOD_ENOUGH_ELLIPTICITY,
    )


check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# CL3's lens value at the start. The script brings CL3 back to it from below.
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    set_lens_from_below(monitor, "CL3", cl3 - CL3_UNDER_DAC, SETTLE_S)
    for selector in MAG_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        print(f"magnification selector {selector}: {read_value(monitor, 'eos.mag')}")
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    print(f"the spot before the crossover: ellipticity {np.round(centred_shape(), 3)}")
    shape = find_stigmator_setting()
    size = np.hypot(*shape)
    print(f"the spot before the crossover: ellipticity {size:.3f}, "
          f"{'under' if size < GOOD_ENOUGH_ELLIPTICITY else 'not under'} {GOOD_ENOUGH_ELLIPTICITY}")
    set_lens_from_below(monitor, "CL3", cl3 + CL3_OVER_DAC, SETTLE_S)
    if np.isnan(find_beam(take_frame(monitor))[0]):
        print("the spot after the crossover is too large to measure at this magnification")
    else:
        size = np.hypot(*centred_shape())
        print(f"the spot after the crossover: ellipticity {size:.3f}, "
              f"{'under' if size < GOOD_ENOUGH_ELLIPTICITY else 'not under'} "
              f"{GOOD_ENOUGH_ELLIPTICITY}")
    print(f"CLs now {tuple(int(v) for v in read_value(monitor, 'deflectors.CLs'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but CLs -> its value at the start")
# reset_to_start runs even if a step before it fails. It brings CL3 back from below.
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.CLs"},
    )
