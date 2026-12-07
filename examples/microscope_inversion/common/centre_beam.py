"""Move the beam back to the middle of the SightX with the fitted model.

The script takes one frame and finds the beam. The fitted model of neoarm_fit.ipynb (notebook 2)
gives neoarm_response.json. This file gives how far CLA1 (MAG) or the projector deflector PLA
(DIFF) moves the beam at the present magnification or camera length. The script changes that
deflector by the amount that, by the model, brings the beam to the middle. It takes one more
frame and prints how far the beam landed from the middle. This miss checks the model.

If the beam is still more than CENTRED_PX off, or the step lost it, the script acts as an operator
does. It nudges the deflector, watches where the beam goes and steps again (centre_beam,
repeated). These steps need no model, so a wrong model costs time only.

The script changes only CLA1 or PLA, keeps the new value and saves nothing. After an error or
Ctrl-C, it sets every value in VALUES_TO_RESET back to its value at the start. It needs the beam
on the SightX. For a beam off the camera, use the search of record_lens_changes.py.

neoarm_response.json holds only for the ShiftBal and TiltBal of the recording that notebook 2
fitted. After tilt_balance.py or shift_balance.py, it needs a new recording and fit. Only on the
simulated NEOARM, the script first sets these balances and then selects another magnification,
so that the beam lands off centre.

Run a rehearsal on the CPU from the folder common/: JAX_PLATFORMS=cpu python centre_beam.py
The script reads neoarm_response.json and the recording from the folder fitting/.
"""

import csv
import json
import time
from pathlib import Path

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
    centre_beam,
    check_binning,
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

# PyJEM's numbers for the two function modes.
MAG, DIFF = 0, 4
MODE_NAMES = {MAG: "MAG", DIFF: "DIFF"}
# The fitted model's px per DAC unit of the centring deflector at each magnification and camera
# length (notebook 2).
FITTING_FOLDER = Path(__file__).resolve().parents[1] / "fitting"
RESPONSE = json.loads((FITTING_FOLDER / "neoarm_response.json").read_text())
# The beam counts as centred within this many pixels of the middle. The value is a choice.
CENTRED_PX = 10
# The first nudge of each deflector for the measured steps, in DAC units. One unit of PLA moves the
# beam about a twentieth as far as one unit of CLA1 at the middle magnification
# (neoarm_response.json). The values are choices.
TRIAL_DAC = {"CLA1": 20, "PLA": 1000}
# The measured steps stop after this many. The value is a choice.
MAX_CENTRING_STEPS = 5
# The wait after the change of the deflector, before the frame. This time is a choice.
SETTLE_DEFLECTOR_S = 0.2
# The rehearsal selects the console's magnification selector 15, X60k. The fitted recording did not
# use X60k.
REHEARSAL_MODE, REHEARSAL_SELECTOR = MAG, 15
# The recording that notebook 2 fitted. The rehearsal takes the balances of its first line,
# because the values in neoarm_response.json hold only for these balances.
REHEARSAL_RECORDING = (
    FITTING_FOLDER
    / "recordings/lens_changes_simulated_equal_coils_2026-12-07.csv"
)
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_DEFLECTOR_S = 0.0

# VALUES_TO_RESET holds every value that this script or its rehearsal changes. After an error,
# reset_to_start sets them back. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "deflectors.CLA1",
    "deflectors.CLA2",
    "deflectors.PLA",
    "deflectors.ShiftBal",
    "deflectors.TiltBal",
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
mode_values = None
try:
    if SIMULATED:
        with open(REHEARSAL_RECORDING) as recording:
            first_line = next(csv.DictReader(recording))
        for balance in ("ShiftBal", "TiltBal"):
            value = (int(first_line[f"{balance}_x"]), int(first_line[f"{balance}_y"]))
            print(f"rehearsal: {balance} -> {value}, as in the fitted recording")
            set_value(monitor, f"deflectors.{balance}", value)
        print(f"rehearsal: function mode -> {MODE_NAMES[REHEARSAL_MODE]}")
        mode_values = enter_mode(monitor, REHEARSAL_MODE, 0.0)
        print(f"rehearsal: selector -> {REHEARSAL_SELECTOR}")
        set_value(monitor, "eos.current_mag_selector_id", REHEARSAL_SELECTOR)

    mode = MODE_NAMES[int(read_value(monitor, "eos.function_mode"))]
    selector = str(int(read_value(monitor, "eos.current_mag_selector_id")))
    deflector_response = RESPONSE[mode][selector]
    deflector = deflector_response["deflector"]
    print(f"{mode} selector {selector} ({deflector_response['label']}): centring with {deflector}")

    x, y, _ = find_beam(take_frame(monitor))
    if np.isnan(x):
        raise SystemExit("no whole beam on the SightX: find the beam first")
    print(f"beam centre before: ({x:.1f}, {y:.1f}) px from the middle")

    # The model moves the beam by px_per_dac times the change of the deflector. The change that
    # moves the beam from (x, y) to the middle solves that for (-x, -y).
    change = np.linalg.solve(np.array(deflector_response["px_per_dac"]), [-x, -y])
    deflector_x, deflector_y = read_value(monitor, f"deflectors.{deflector}")
    new_value = (int(round(deflector_x + change[0])), int(round(deflector_y + change[1])))
    print(f"{deflector} -> {new_value}")
    set_value(monitor, f"deflectors.{deflector}", new_value)
    time.sleep(SETTLE_DEFLECTOR_S)

    x, y, _ = find_beam(take_frame(monitor))
    if np.isnan(x):
        print("the model's step took the beam off the SightX")
        print(f"{deflector} -> {(deflector_x, deflector_y)}")
        set_value(monitor, f"deflectors.{deflector}", (deflector_x, deflector_y))
        time.sleep(SETTLE_DEFLECTOR_S)
    else:
        miss = np.hypot(x, y)
        print(f"after the model's step: ({x:.1f}, {y:.1f}) px from the middle, {miss:.1f} px off")
    if np.isnan(x) or np.hypot(x, y) > CENTRED_PX:
        for _ in range(MAX_CENTRING_STEPS):
            centre_beam(monitor, deflector, TRIAL_DAC[deflector], SETTLE_DEFLECTOR_S)
            centre = np.array(find_beam(take_frame(monitor))[:2])
            if np.hypot(*centre) <= CENTRED_PX:
                break
        print(f"after the measured steps: {np.hypot(*centre):.1f} px off")
    now = tuple(int(v) for v in read_value(monitor, f"deflectors.{deflector}"))
    print(f"{deflector} now {now}")
except BaseException:
    print("every value that the script changed -> its value at the start")
    try:
        leave_mode(monitor, REHEARSAL_MODE, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
    raise
