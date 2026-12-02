"""Centre the condenser aperture at X50k, as the JEOL alignment guide asks.

Goal of the guide: passing through the crossover does not shift the beam. An aperture off the
axis lets through a beam that leans, so the beam travels across the SightX as CL3 rises through
the crossover. The script measures that travel by raising CL3 in steps through the crossover. It
sets the aperture (Apt3) at 3 x 3 positions, fits the travel, and sets Apt3 where it is zero.
The guide moves the aperture by hand instead. The size of one Apt3 unit is not known, so the
first trial step is 1 unit and doubles until the travel changes. Every Apt3 value is reached from
APPROACH_DAC below in x and y, so the drive's backlash acts the same each time.

Select the 100 um condenser aperture on the console and bring the beam onto the SightX at X50k
first. jemwrap moves the aperture selected. At the end every value goes back except the aperture
position, after an error that too.

Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python centre_aperture.py
"""

import time

import numpy as np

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
    take_frame,
)
from microscope_functions import (  # noqa: E402
    CENTRING_TRIAL_DAC,
    align_setting,
    find_calibration_file,
    centre_beam,
    check_binning,
    cl3_from_below,
    enter_mode,
    find_beam,
    leave_mode,
    load_calibration,
    save_calibration,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X50K_SELECTOR = 14

SWEEP_HALF_WIDTH_DAC = 3000
SWEEP_STEP_DAC = 250
LARGEST_BEAM_RMS_PX = 85

FIRST_STEP_DAC = 1
LARGEST_STEP_DAC = 1024
APPROACH_DAC = 50
LARGEST_APT3 = 4095
CLEAR_CHANGE_PX = 20

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


def sweep_through_crossover(middle_cl3_dac):
    """Raise CL3 in steps from SWEEP_HALF_WIDTH_DAC below middle_cl3_dac to as far above.

    Return the CL3 of the smallest beam and how far the beam travels on the SightX over the
    sweep (px, x and y). NaN when the beam fits fewer than 3 frames.
    """
    cl3_values = np.arange(
        middle_cl3_dac - SWEEP_HALF_WIDTH_DAC, middle_cl3_dac + SWEEP_HALF_WIDTH_DAC + 1,
        SWEEP_STEP_DAC,
    )
    set_lens_from_below(monitor, "CL3", int(cl3_values[0]), SETTLE_S)
    kept_cl3, centres, rms_px = [], [], []
    for cl3_dac in cl3_values:
        print(f"CL3 -> {cl3_dac}")
        set_value(monitor, "lens.CL3", int(cl3_dac))
        time.sleep(SETTLE_S)
        x, y, rms = find_beam(take_frame(monitor))[:3]
        if not np.isnan(x) and rms <= LARGEST_BEAM_RMS_PX:
            kept_cl3.append(cl3_dac)
            centres.append((x, y))
            rms_px.append(rms)
    if len(kept_cl3) < 3:
        return middle_cl3_dac, np.full(2, np.nan)
    slope = np.polyfit(kept_cl3, np.array(centres), 1)[0]
    return int(kept_cl3[int(np.argmin(rms_px))]), slope * 2 * SWEEP_HALF_WIDTH_DAC


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    "deflectors.CLA1",
    "apertures.position",
)
check_binning(monitor)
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

    crossover_cl3_dac, _ = sweep_through_crossover(cl3)
    set_lens_from_below(monitor, "CL3", crossover_cl3_dac, SETTLE_S)
    centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)

    left_px, calibration = align_setting(
        monitor, "apertures.position", lambda: sweep_through_crossover(crossover_cl3_dac)[1],
        first_dac=FIRST_STEP_DAC,
        largest_dac=LARGEST_STEP_DAC,
        clear_change=CLEAR_CHANGE_PX,
        approach_dac=APPROACH_DAC,
        largest_value=LARGEST_APT3,
        settle_s=SETTLE_S,
        calibration=load_calibration(calibrations, f"Apt3, aperture {aperture}"),
        name="Apt3",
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
