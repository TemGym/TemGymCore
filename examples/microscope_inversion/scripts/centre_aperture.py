"""Centre the condenser aperture, as the JEOL alignment guide does.

The guide has this goal. When CL3 takes the beam through its crossover, the beam does not move. An
aperture off the beam's axis lets through a beam that leans. On one side of the crossover, the beam
lands on one side. On the other side of the crossover, it lands on the other side. The script works
at MAG X50k, as the guide asks. It centres the beam with CLA1. Then it takes the beam centre with
CL3 a step below and a step above its value. The difference of the two centres is how far the beam
moves through the crossover. Two trial moves of the aperture give how that difference changes with
the aperture's position. Then the aperture goes, in limited steps, to where the difference vanishes.
The script repeats this until the beam moves less than CENTRED_SHIFT_PX through the crossover.

The script centres the aperture that the console selects. Select the condenser aperture to centre
before the script starts. jemwrap does not let a script change the selection.

The script changes the function mode, the selector, CL3, CLA1 and the aperture position. It keeps
the new aperture position at the end, because that is its purpose. Every other value goes back to
its value at the start. After an error or Ctrl-C, every value goes back, the aperture too. It saves
nothing.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder scripts/:
JAX_PLATFORMS=cpu python centre_aperture.py

The simulated NEOARM starts with its gun drifted from the alignment. Alone on it, this script
finds no beam. Rehearse it after gun_alignment.py on the same simulated NEOARM, as
alignment.ipynb does.
"""

import time

import numpy as np

SIMULATED = True  # False at the microscope

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    # The operator chooses the 10 um hole of the simulated condenser aperture. Of its holes, only
    # this one limits the simulated beam, as an alignment aperture does.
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
    centre_with,
    check_binning,
    enter_mode,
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

# The console's magnification selector 14 is X50k, as the guide asks. There the spread beam stays on
# the SightX.
MAG, SELECTOR = 0, 14
# CL3 goes this far below and above its value, from below each time. A larger step moves a beam
# from an aperture off the axis further through the crossover, so that a small error shows. The
# value is a choice, tried on the simulated NEOARM at X50k.
CL3_STEP_DAC = 4000
# The trial move of the aperture and its largest move at once, in Apt3 units. Both values are
# choices, tried on the simulated NEOARM.
TRIAL_APERTURE_DAC = 50
LARGEST_APERTURE_DAC = 150
# The aperture counts as centred when the beam moves less than this through the crossover. The
# value is a choice, ten times smaller than LARGEST_SHIFT_PX.
CENTRED_SHIFT_PX = 1.0
# The script stops with an error after this many steps of the aperture. The value is a choice.
MOST_STEPS = 20
# The script waits for the column to settle. It waits 2 s after a change between MAG and DIFF,
# because then every lens changes. The waits are choices.
SETTLE_S = 0.2
SETTLE_LENS_S = 0.5
SETTLE_MODE_S = 2.0
SETTLE_SELECTOR_S = 1.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_S = SETTLE_LENS_S = SETTLE_MODE_S = SETTLE_SELECTOR_S = 0.0

# The largest movement through the crossover, after the script, that counts as aligned. The value
# is a choice.
LARGEST_SHIFT_PX = 10


def shift_through_crossover(monitor, cl3):
    """Return the beam centre with CL3 above its value minus the centre below it, in px."""
    centres = []
    for step in (-CL3_STEP_DAC, CL3_STEP_DAC):
        set_lens_from_below(monitor, "CL3", cl3 + step, SETTLE_LENS_S)
        x, y, _ = find_beam(take_frame(monitor))
        if np.isnan(x):
            raise RuntimeError("the beam left the SightX with CL3 away from its value")
        centres.append((x, y))
    set_lens_from_below(monitor, "CL3", cl3, SETTLE_LENS_S)
    return np.subtract(centres[1], centres[0])


def move_aperture(monitor, position):
    """Move the selected aperture to ``position`` (Apt3 units) and centre the beam again."""
    print(f"aperture -> {position}")
    set_value(monitor, "apertures.position", position)
    time.sleep(SETTLE_S)
    centre_with(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)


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
mode_values = None
try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    print(f"selector -> {SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)
    cl3 = int(read_value(monitor, "lens.CL3"))
    set_lens_from_below(monitor, "CL3", cl3, SETTLE_LENS_S)
    centre_with(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    print(f"aperture selected: {read_value(monitor, 'apertures.selected')}")

    for _ in range(MOST_STEPS):
        position = np.array(read_value(monitor, "apertures.position"), dtype=int)
        shift = shift_through_crossover(monitor, cl3)
        print(
            f"aperture at {tuple(int(v) for v in position)}: the beam moves "
            f"{np.round(shift, 1)} px through the crossover"
        )
        if np.hypot(*shift) < CENTRED_SHIFT_PX:
            break
        # The trial moves measure how the shift changes per unit of aperture move, along x and y.
        response = []
        for direction in ((1, 0), (0, 1)):
            move_aperture(
                monitor, tuple(int(v) for v in position + TRIAL_APERTURE_DAC * np.array(direction))
            )
            response.append((shift_through_crossover(monitor, cl3) - shift) / TRIAL_APERTURE_DAC)
        step = np.linalg.solve(np.array(response).T, -shift)
        step *= min(1.0, LARGEST_APERTURE_DAC / np.max(np.abs(step)))
        move_aperture(monitor, tuple(int(round(v)) for v in position + step))
    else:
        raise RuntimeError(f"the aperture was not centred after {MOST_STEPS} steps")

    shift = np.hypot(*shift_through_crossover(monitor, cl3))
    verdict = "under" if shift < LARGEST_SHIFT_PX else "not under"
    print(
        f"the beam moves {shift:.1f} px through the crossover, {verdict} {LARGEST_SHIFT_PX} px"
    )
    print(f"aperture now {tuple(int(v) for v in read_value(monitor, 'apertures.position'))}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
print("every value but the aperture position -> its value at the start")
# reset_to_start runs even if a step before it fails.
try:
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "apertures.position"},
    )
