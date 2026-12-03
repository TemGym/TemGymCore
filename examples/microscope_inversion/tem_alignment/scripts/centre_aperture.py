"""Centre the condenser aperture at X50k, as the JEOL alignment guide asks.

Goal of the guide: passing through the crossover does not shift the beam. An aperture off the
axis lets through a beam that leans, so the beam travels across the SightX as CL3 rises through
the crossover. The script converges the beam with CL3, perturbs CL3 below and above the
crossover, and fits how far the beam shifts per CL3 unit. It sets the aperture (Apt3) at 3 x 3
positions, fits that shift, and sets Apt3 where it is zero (align in microscope_functions.py).
The guide moves the aperture by hand instead. The size of one Apt3 unit is not known, so the
first trial step is 1 unit and doubles until the shift changes. Later runs jump to the zero with
the calibration file. Every Apt3 value is reached from 50 units below in x and y, so the drive's
backlash acts the same each time.

Select the 100 um condenser aperture on the console and bring the beam onto the SightX at X50k
first. jemwrap moves the aperture selected. At the end every value goes back except the aperture
position, after an error that too.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python centre_aperture.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

SIMULATED = True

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
)
from microscope_functions import (  # noqa: E402
    CENTRING_TRIAL_DAC,
    align,
    centre_beam,
    check_beam_on_sightx,
    check_binning,
    cl3_from_below,
    converge_beam,
    enter_mode,
    find_calibration_file,
    find_lost_beam,
    leave_mode,
    load_calibration,
    save_calibration,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X50K_SELECTOR = 14

LOST_BEAM_STEP_DAC = 50
LOST_BEAM_RINGS = 6

APT3_APPROACH_DAC = 50
LARGEST_APT3 = 4095

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA1",
    "apertures.position",
)
check_binning(monitor)
check_beam_on_sightx(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
cl3 = int(read_value(monitor, "lens.CL3"))
calibrations = find_calibration_file(SIMULATED)
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)
    print(f"selector -> {X50K_SELECTOR}")
    set_value(monitor, "eos.current_mag_selector_id", X50K_SELECTOR)
    time.sleep(SETTLE_SELECTOR_S)
    aperture = read_value(monitor, "apertures.selected")
    print(f"aperture selected: {aperture}")

    converge_beam(monitor, cl3, SETTLE_S, LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS)
    find_lost_beam(monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S)
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    calibration = align(
        monitor, "apertures.position", perturbing="lens.CL3", settle_s=SETTLE_S,
        calibration=load_calibration(calibrations, f"Apt3, aperture {aperture}"),
        approach_dac=APT3_APPROACH_DAC, largest_value=LARGEST_APT3, name="Apt3",
    )
    save_calibration(calibrations, f"Apt3, aperture {aperture}", calibration)

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        cl3_from_below(monitor, cl3)
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but the aperture position -> its value at the start")
try:
    cl3_from_below(monitor, cl3)
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "apertures.position"},
    )
