"""Set the HT centre with the beam tilt CLA2, as the JEOL alignment guide does.

The guide has this goal. With the HT wobbler on, the image breathes about the middle of the screen
and does not swing to the side. When the high tension changes, every lens changes its strength. A
beam with a tilt against the objective's axis then lands elsewhere. The image swings from side to
side with the wobbler. The beam tilt CLA2 sets where it swings least.

The script works at MAG X30k. CL3 spreads the beam over a specimen with features. On the simulated
NEOARM, the specimen is a cross grating in focus. The script switches the HT wobbler on and takes
FRAMES frames. The movement of the specimen's features between them (cross-correlation) gives the
size of the swing. A frame does not record on which side of the wobble the camera took it. For this
reason, the script uses only the size of the swing and does not use its direction. The swing squared
is a quadratic function of CLA2. Six trial values of CLA2 give this function. Then CLA2 goes, in
limited steps, to where the function is least. The script repeats this until the image swings less
than STOP_SWING_PX. It also stops when a step does not lower the swing. In that case, the rest of
the swing comes from something the beam tilt cannot change, and the script says so.

The script changes the function mode, the selector, CL3, CLA2 and the HT wobbler. It keeps the new
CLA2 at the end, because that is its purpose. Every other value goes back to its value at the
start (the HT wobbler off, CL3 from below). After an error or Ctrl-C, every value goes back, CLA2
too. It saves nothing.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder scripts/:
JAX_PLATFORMS=cpu python ht_centre.py
"""

import time

import numpy as np

SIMULATED = True  # False at the microscope

if SIMULATED:
    from simulated_neoarm import CROSS_GRATING, install_simulated_neoarm

    # The operator's specimen is a cross grating. The operator focuses it with stage Z.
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
    APPROACH_DAC,
    check_binning,
    cl3_from_below,
    enter_mode,
    feature_shift,
    leave_mode,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

# The console's magnification selector 12 is X30k. There the grating's period is about 35 px on the
# simulated SightX. feature_shift mistakes a swing of more than half of the period (17 px) for a
# smaller one.
MAG, SELECTOR = 0, 12
# CL3 spreads the beam over the SightX this far above its value, approached from below. The value
# is a choice, tried on the simulated NEOARM.
CL3_SPREAD_DAC = 3000
# The number of frames for one measurement of the swing. The real wobbler swings continuously, and
# more frames catch more of its swing. The value is a choice.
FRAMES = 6
# The trial move of CLA2 and its largest move at once. Both values are choices, tried on the
# simulated NEOARM.
TRIAL_CLA2_DAC = 500
LARGEST_CLA2_DAC = 1000
# The search stops when the image swings less than this. The value is a choice, half of
# LARGEST_SWING_PX.
STOP_SWING_PX = 1.0
# The script stops with an error after this many steps of CLA2. The value is a choice.
MOST_STEPS = 10
# A step of CLA2 that lowers the swing by less than this fraction ends the search. In that case,
# the rest of the swing is beyond the beam tilt. The value is a choice.
SMALLEST_GAIN = 0.1
# The script waits for the column to settle. It waits 2 s after a change between MAG and DIFF,
# because then every lens changes. The waits are choices.
SETTLE_S = 0.2
SETTLE_LENS_S = 0.5
SETTLE_MODE_S = 2.0
SETTLE_SELECTOR_S = 1.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_LENS_S = SETTLE_MODE_S = SETTLE_SELECTOR_S = 0.0

# The trial moves of CLA2, in units of TRIAL_CLA2_DAC. Six values fix a quadratic function of two
# variables.
TRIALS = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)])


def swing(monitor):
    """Return how far the image swings with the HT wobbler, in px.

    The features' positions in FRAMES frames, relative to the first frame, lie along one line.
    The swing is twice their standard deviation along that line. For frames that alternate
    between the two sides of the wobble, this value is the distance between the sides.
    """
    frames = [take_frame(monitor) for _ in range(FRAMES)]
    positions = np.array([feature_shift(frames[0], frame) for frame in frames])
    largest_variance = np.linalg.eigvalsh(np.cov(positions.T, bias=True))[-1]
    return 2 * np.sqrt(largest_variance)


def set_cla2(monitor, value):
    """Set CLA2 to ``value`` (x, y)."""
    print(f"CLA2 -> {tuple(int(v) for v in value)}")
    set_value(monitor, "deflectors.CLA2", tuple(int(v) for v in value))
    time.sleep(SETTLE_S)


def least_swing(cla2, swings):
    """Return the CLA2 where the quadratic through the six trial swings squared is least.

    The swing is the length of a vector that changes linearly with CLA2. Its square is
    d^T M d + g^T d + c in the trial move d. A quadratic without a least value (M not positive)
    shows that the measurements have too much noise. In that case, the function returns the best
    trial value.
    """
    d = TRIALS * TRIAL_CLA2_DAC
    columns = np.column_stack(
        [d[:, 0] ** 2, d[:, 0] * d[:, 1], d[:, 1] ** 2, d[:, 0], d[:, 1], np.ones(len(d))]
    )
    a, b, c, gx, gy, _ = np.linalg.solve(columns, np.square(swings))
    curvature = np.array([[2 * a, b], [b, 2 * c]])
    if np.any(np.linalg.eigvalsh(curvature) <= 0):
        return cla2 + d[np.argmin(swings)]
    step = np.linalg.solve(curvature, -np.array([gx, gy]))
    step *= min(1.0, LARGEST_CLA2_DAC / np.max(np.abs(step)))
    return cla2 + step


# The largest swing at the end that counts as aligned. Above it, the script says that the rest of
# the swing is beyond CLA2. The value is a choice.
LARGEST_SWING_PX = 2

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA2",
    "gun.ht_wobbler",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# The lens value of CL3 at the start. values_at_start holds the free lens control value of CL3.
# That value is not the lens value while free lens control is off.
cl3_at_start = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    print(f"selector -> {SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)
    cl3_spread = int(read_value(monitor, "lens.CL3")) + CL3_SPREAD_DAC
    print(f"CL3 -> {cl3_spread - APPROACH_DAC} -> {cl3_spread}")
    set_value(monitor, "lens.CL3", cl3_spread - APPROACH_DAC)
    set_value(monitor, "lens.CL3", cl3_spread)
    time.sleep(SETTLE_LENS_S)
    print("HT wobbler -> on")
    set_value(monitor, "gun.ht_wobbler", True)

    cla2 = np.array(read_value(monitor, "deflectors.CLA2"), dtype=float)
    best = (np.inf, cla2)
    for _ in range(MOST_STEPS):
        swings = []
        for trial in TRIALS:
            set_cla2(monitor, cla2 + trial * TRIAL_CLA2_DAC)
            swings.append(swing(monitor))
        print(f"CLA2 at {tuple(int(v) for v in cla2)}: the image swings {swings[0]:.1f} px")
        if swings[0] < STOP_SWING_PX:
            best = (swings[0], cla2)
            break
        if swings[0] > (1 - SMALLEST_GAIN) * best[0]:
            # CLA2 does not lower the swing. The rest of the swing is beyond the beam tilt.
            break
        best = (swings[0], cla2)
        cla2 = np.round(least_swing(cla2, np.array(swings)))
    else:
        raise RuntimeError(f"the swing still fell after {MOST_STEPS} steps")

    cla2 = best[1]
    set_cla2(monitor, cla2)
    final_swing = swing(monitor)
    if final_swing < LARGEST_SWING_PX:
        print(
            f"the HT wobbler swings the image {final_swing:.1f} px, under {LARGEST_SWING_PX} px"
        )
    else:
        print(
            f"CLA2 is at its least swing. The HT wobbler still swings the image {final_swing:.1f} "
            "px. The beam tilt cannot take this swing away."
        )
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3_at_start)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but CLA2 -> its value at the start")
# reset_to_start runs even if a step before it fails.
try:
    cl3_from_below(monitor, cl3_at_start)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.CLA2"},
    )
