"""Remove the astigmatism of the condenser and of the objective lens with their stigmators.

The JEOL alignment guide has two steps. The condenser stigmator makes the converged beam round on
both sides of its crossover. The objective stigmator makes the rings in the FFT of an image of
amorphous carbon round. On the simulated NEOARM the FFT shows no rings. The rings need a defocus
of several micrometres, and the simulated objective does not follow OLf that far. So this script
measures the objective's astigmatism with the beam itself. It takes two shapes, in MAG at X200k:

1. The condenser's spot. CL3 goes CL3_UNDER_DAC units below its value, where the beam is a small
   spot before its crossover.
2. The objective's part. CL3 converges the beam onto the specimen, and OLf goes OLF_DEFOCUS_DAC
   units below and above its value. The spot is then the shadow of the beam's cone. Objective
   astigmatism stretches it along one direction before the focus and along the other after it.
   Half the difference of the two shapes is the objective's part.

Each shape gives two numbers (beam_shape). Each stigmator changes both shapes, because the image
of the condenser's spot passes the objective. So the script changes CLs and OLs together until all
four numbers are small (bring_to_zero). At the end it prints the condenser's spot as far above its
crossover, to check the other side.

The spot can lie off the SightX at X200k. So the script goes up from X50k one magnification at a
time, and CLA1 centres the spot at each. CLA1 centres it again after each change of CL3 or OLf.

The script changes the function mode, the selector, CL3, OLf, CLA1, CLs and OLs. It keeps the new
CLs and OLs at the end, because that is their purpose. Every other value goes back to its value at
the start. After an error or Ctrl-C, every value goes back, the stigmators too. It saves nothing.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder scripts/:
JAX_PLATFORMS=cpu python stigmators.py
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
    bring_to_zero,
    centre_with,
    check_binning,
    enter_mode,
    cl3_from_below,
    find_beam,
    leave_mode,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
# The console's magnification selectors, from 14 (X50k) to 20 (X200k, the guide's magnification).
MAG_SELECTORS = range(14, 21)
# How far CL3 goes below and above its value for the condenser's spot, in DAC units. Below, the
# spot is small and still shows its shape. Above, the beam grows fast, so the check goes less far.
# The values are choices, tried on the simulated NEOARM.
CL3_UNDER_DAC = 600
CL3_OVER_DAC = 200
# How far OLf goes below and above its value for the objective's part, in DAC units. The spot then
# has about twice its size in focus. The value is a choice, tried on the simulated NEOARM.
OLF_DEFOCUS_DAC = 200
# The first nudge of CLs and OLs, and the largest change in one step, in DAC units. The values are
# choices, tried on the simulated NEOARM.
TRIAL_DAC = 200
LARGEST_STEP_DAC = 2000
# The spots count as round when the four numbers are this small together. The value is a choice.
ROUND = 0.05
# The script waits before a frame after each change. It waits longer after a change of the
# selector. It waits longest after a change between MAG and DIFF, because then every lens changes.
# The waits are choices.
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
    "lens.OLf",
    "deflectors.CLA1",
    "deflectors.CLs",
    "deflectors.OLs",
)


def centred_shape():
    """Centre the spot with CLA1 and return its ellipticity (e1, e2), NaN without a whole beam."""
    try:
        centre_with(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    except RuntimeError as error:
        print(error)
        return np.full(2, np.nan)
    return beam_shape(take_frame(monitor))


def spot_shapes():
    """Return the condenser's spot shape and the objective's part, four numbers in all."""
    set_lens_from_below(monitor, "CL3", cl3 - CL3_UNDER_DAC, SETTLE_S)
    condenser = centred_shape()
    set_lens_from_below(monitor, "CL3", cl3, SETTLE_S)
    shapes = []
    for defocus_dac in (-OLF_DEFOCUS_DAC, OLF_DEFOCUS_DAC):
        print(f"OLf -> {olf + defocus_dac}")
        set_value(monitor, "lens.OLf", olf + defocus_dac)
        time.sleep(SETTLE_S)
        shapes.append(centred_shape())
    print(f"OLf -> {olf}")
    set_value(monitor, "lens.OLf", olf)
    before, after = shapes
    return np.concatenate([condenser, (before - after) / 2])


check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# CL3's lens value at the start. The script brings CL3 back to it from below.
cl3 = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    olf = int(read_value(monitor, "lens.OLf"))
    set_lens_from_below(monitor, "CL3", cl3 - CL3_UNDER_DAC, SETTLE_S)
    for selector in MAG_SELECTORS:
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        print(f"magnification selector {selector}: {read_value(monitor, 'eos.mag')}")
        centre_with(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    shapes = spot_shapes()
    print(f"the condenser's spot {np.round(shapes[:2], 2)}")
    print(f"the objective's part {np.round(shapes[2:], 2)}")
    shapes = bring_to_zero(
        monitor, ("CLs", "OLs"), spot_shapes, TRIAL_DAC, LARGEST_STEP_DAC, ROUND, SETTLE_S
    )
    for name, pair in (("the condenser's spot", shapes[:2]), ("the objective's part", shapes[2:])):
        size = np.hypot(*pair)
        verdict = "under" if size < ROUND else "not under"
        print(f"{name}: ellipticity {size:.3f}, {verdict} {ROUND}")
    set_lens_from_below(monitor, "CL3", cl3 + CL3_OVER_DAC, SETTLE_S)
    if np.isnan(find_beam(take_frame(monitor))[0]):
        print("the spot after the crossover is too large to measure at this magnification")
    else:
        print(f"the spot after the crossover: ellipticity {np.hypot(*centred_shape()):.3f}")
    for name in ("CLs", "OLs"):
        print(f"{name} now {tuple(int(v) for v in read_value(monitor, f'deflectors.{name}'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but CLs and OLs -> its value at the start")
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
            if key not in ("deflectors.CLs", "deflectors.OLs")
        },
    )
