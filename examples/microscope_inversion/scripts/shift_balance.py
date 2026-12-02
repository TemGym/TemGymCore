"""Set SHIFT BALANCE so that CLA1 shifts the beam on the specimen without a tilt.

In MAG the SightX shows the specimen plane. A pure shift moves the beam there by the same amount at
any objective focus. A tilt that comes with the shift moves it by the defocus times the tilt, so
the other way below focus than above. The script sets CLA1 ± a wobble with OLf OLF_OFFSET_DAC
above and below its value, and takes the difference: the tilt alone. It sets ShiftBal at 3 x 3
values, fits that difference, and sets ShiftBal where it is zero.
The guide does the shift balance in DIFF instead. There IL1 (DIFF FOCUS) moves the spot under a
shift wobble too, so the two cannot be told apart. diff_focus.py runs after this script.

The script goes up to X50k one magnification at a time, with CLA1 keeping the beam in the middle
of the SightX. At the end every value goes back except ShiftBal, after an error ShiftBal too.

Rehearsal on the simulated NEOARM, from scripts/: JAX_PLATFORMS=cpu python shift_balance.py
"""

import time

SIMULATED = True

if SIMULATED:
    from simulated_neoarm import install_simulated_neoarm

    install_simulated_neoarm()
from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import read_value, read_values, reset_to_start, set_value  # noqa: E402
from microscope_functions import (  # noqa: E402
    CENTRING_TRIAL_DAC,
    GOOD_ENOUGH_PX,
    align_setting,
    centre_beam,
    check_binning,
    enter_mode,
    find_calibration_file,
    find_lost_beam,
    find_wobble_size,
    leave_mode,
    load_calibration,
    measure_beam_offsets_under_wobble,
    save_calibration,
    set_lens_from_below,
    split_by_wobble_power,
)
from PyJEM import TEM3, detector, sightx  # noqa: E402

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG = 0
X50K_SELECTOR = 14
OLF_OFFSET_DAC = 16000

FIRST_WOBBLE_DAC = 10
LARGEST_WOBBLE_DAC = 4000
FIRST_BALANCE_STEP_DAC = 1
LARGEST_BALANCE_STEP_DAC = 16384
CLEAR_CHANGE_PX = 1

LOST_BEAM_STEP_DAC = 50
LOST_BEAM_RINGS = 6

SETTLE_S = 0.0 if SIMULATED else 0.2
SETTLE_SELECTOR_S = 0.0 if SIMULATED else 1.0
SETTLE_MODE_S = 0.0 if SIMULATED else 2.0


def measure_tilt_under_shift():
    """Return how far the CLA1 wobble puts the beam above focus, less below (px, 4 numbers).

    Only the part in proportion to the wobble counts. OLf goes back to its value from below.
    """
    proportional_px = []
    for olf_dac in (olf - OLF_OFFSET_DAC, olf + OLF_OFFSET_DAC):
        set_lens_from_below(monitor, "OLf", olf_dac, SETTLE_S)
        offsets_px = measure_beam_offsets_under_wobble(monitor, "CLA1", wobble_dac, SETTLE_S)
        proportional_px.append(split_by_wobble_power(offsets_px)[0].ravel())
    set_lens_from_below(monitor, "OLf", olf, SETTLE_S)
    return proportional_px[1] - proportional_px[0]


VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "deflectors.CLA1",
    "deflectors.ShiftBal",
    "lens.OLf",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
mode_values = None

try:
    print("function mode -> MAG")
    mode_values = enter_mode(monitor, MAG, SETTLE_MODE_S)

    start_selector = int(read_value(monitor, "eos.current_mag_selector_id"))
    for selector in range(min(start_selector + 1, X50K_SELECTOR), X50K_SELECTOR + 1):
        print(f"selector -> {selector}")
        set_value(monitor, "eos.current_mag_selector_id", selector)
        time.sleep(SETTLE_SELECTOR_S)
        find_lost_beam(
            monitor, "CLA1", LOST_BEAM_STEP_DAC, LOST_BEAM_RINGS, SETTLE_S, CENTRING_TRIAL_DAC
        )
        centre_beam(monitor, "CLA1", CENTRING_TRIAL_DAC, SETTLE_S)
    olf = int(read_value(monitor, "lens.OLf"))

    calibration = load_calibration(find_calibration_file(SIMULATED), "ShiftBal")
    if calibration is None:
        set_lens_from_below(monitor, "OLf", olf + OLF_OFFSET_DAC, SETTLE_S)
        wobble_dac = find_wobble_size(
            monitor, "CLA1", FIRST_WOBBLE_DAC, LARGEST_WOBBLE_DAC, SETTLE_S
        )
        set_lens_from_below(monitor, "OLf", olf, SETTLE_S)
    else:
        wobble_dac = calibration["wobble_dac"]

    left_px, calibration = align_setting(
        monitor, "deflectors.ShiftBal", measure_tilt_under_shift,
        first_dac=FIRST_BALANCE_STEP_DAC,
        largest_dac=LARGEST_BALANCE_STEP_DAC,
        clear_change=CLEAR_CHANGE_PX,
        good_enough=GOOD_ENOUGH_PX,
        centring="CLA1",
        settle_s=SETTLE_S,
        calibration=calibration,
    )
    calibration["wobble_dac"] = wobble_dac
    save_calibration(find_calibration_file(SIMULATED), "ShiftBal", calibration)

except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, MAG, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise

print("every value but ShiftBal -> its value at the start")
try:
    leave_mode(monitor, MAG, mode_values)
finally:
    reset_to_start(
        monitor,
        {key: value for key, value in values_at_start.items() if key != "deflectors.ShiftBal"},
    )
