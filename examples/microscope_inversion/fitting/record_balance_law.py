"""Record how TILT BALANCE and SHIFT BALANCE move the beam, to learn how the real balances act.

No source gives the NEOARM's balance law, so the balance scripts are rehearsed on several versions
of it (notebooks/checks/balance_versions.ipynb). This short recording tells which version is
closest. For each balance, axis and step of STEPS_DAC, the script turns the balance there and takes
three frames:

1. at rest: the wobbler off. How far the beam moves on the SightX from step to step shows whether
   turning the balance moves the beam with the wobbler off.
2. and 3. the wobbler at + and - its amplitude along the same axis: CLA2 for TiltBal, CLA1 for
   ShiftBal. The difference is the oscillation. An oscillation along the other axis means turned
   coils.

TiltBal is recorded in MAG at X200k and ShiftBal in DIFF at 150 cm, where the balance scripts
end. The script goes there one selector at a time and centres the beam at each step. On the
simulated NEOARM, 100 units of either balance then move the beam 20 to 40 px.

The script changes the function mode, the selector, TiltBal, ShiftBal, CLA1, CLA2 and PLA. It
sets every one back at the end, also after an error or Ctrl-C. It writes table.csv, one line per
frame, to output/record_balance_law/<time>/ in the folder output/.
notebooks/checks/balance_law.ipynb reads it. About 120 frames, 60 of them in the table.

Rehearsal on the simulated NEOARM, from this folder: JAX_PLATFORMS=cpu python record_balance_law.py
"""

import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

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
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The simulated NEOARM needs no
# wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

MAG, DIFF = 0, 4
# For each balance: the mode and the selector (MAG 20 is X200k, DIFF 13 is 150 cm). Then the wobbler
# with its amplitude (DAC units), and the centring deflector with its first trial kick. The values
# are those of tilt_balance.py and shift_balance.py.
BALANCES = (
    dict(balance="TiltBal", mode=MAG, selector=20, wobbler="CLA2", amplitude=2000,
         centring="CLA1", trial_dac=20),
    dict(balance="ShiftBal", mode=DIFF, selector=13, wobbler="CLA1", amplitude=70,
         centring="PLA", trial_dac=1000),
)
# The three frames at each step: the wobbler at rest, at + and at - its amplitude.
ROLES = (("at rest", 0), ("wobbler +", 1), ("wobbler -", -1))
# The balance steps from its value at the start, in DAC units. A step that loses the beam ends that
# axis. The values are choices: 200 units moved the beam up to about 80 px on the simulated NEOARM.
STEPS_DAC = (-200, -100, 0, 100, 200)
# Waits before a frame after a change, a selector change and a change of mode. The values are
# choices. The simulated NEOARM has no time to settle.
SETTLE_S, SETTLE_SELECTOR_S, SETTLE_MODE_S = (0.0, 0.0, 0.0) if SIMULATED else (0.2, 1.0, 2.0)

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "deflectors.TiltBal",
    "deflectors.ShiftBal",
    "deflectors.CLA1",
    "deflectors.CLA2",
    "deflectors.PLA",
)
OUTPUT = (
    Path(__file__).resolve().parent
    / "output/record_balance_law"
    / datetime.now().strftime("%Y-%m-%d_%H%M%S")
)


def set_and_find_beam(deflector, value):
    """Set ``deflector`` to ``value``, take a frame and return the beam's centre (x, y) in px."""
    print(f"{deflector} -> {tuple(value)}")
    set_value(monitor, f"deflectors.{deflector}", tuple(value))
    time.sleep(SETTLE_S)
    return find_beam(take_frame(monitor))[:2]


check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
rows = []
mode, mode_values = None, None
try:
    for setting in BALANCES:
        balance, mode, selector = setting["balance"], setting["mode"], setting["selector"]
        wobbler, amplitude = setting["wobbler"], setting["amplitude"]
        centring, trial_dac = setting["centring"], setting["trial_dac"]
        print(f"function mode -> {'MAG' if mode == MAG else 'DIFF'}")
        mode_values = enter_mode(monitor, mode, SETTLE_MODE_S)
        centring_start = [int(v) for v in read_value(monitor, f"deflectors.{centring}")]
        here = int(read_value(monitor, "eos.current_mag_selector_id"))
        for step_selector in range(here, selector + 1) if here <= selector else (selector,):
            print(f"selector -> {step_selector}")
            set_value(monitor, "eos.current_mag_selector_id", step_selector)
            time.sleep(SETTLE_SELECTOR_S)
            centre_beam(monitor, centring, trial_dac, SETTLE_S)
        balance_start = [int(v) for v in read_value(monitor, f"deflectors.{balance}")]
        wobbler_start = [int(v) for v in read_value(monitor, f"deflectors.{wobbler}")]
        for index, axis in enumerate("xy"):
            for step in STEPS_DAC:
                value = list(balance_start)
                value[index] += step
                for role, side in ROLES:
                    if side == 0:
                        x, y = set_and_find_beam(balance, value)
                    else:
                        moved = list(wobbler_start)
                        moved[index] += side * amplitude
                        x, y = set_and_find_beam(wobbler, moved)
                    rows.append(dict(balance=balance, axis=axis, step_dac=step, role=role,
                                     beam_x_px=x, beam_y_px=y))
                set_and_find_beam(wobbler, wobbler_start)
                if any(np.isnan(row["beam_x_px"]) for row in rows[-3:]):
                    print(f"{balance} {axis} {step:+d}: the beam left the SightX, the axis ends")
                    break
            set_and_find_beam(balance, balance_start)
        # The centring goes back too, so that the next balance starts from the same beam.
        set_and_find_beam(centring, centring_start)
        leave_mode(monitor, mode, mode_values)
        mode_values = None
finally:
    print("every value that the script changed -> its value at the start")
    # reset_to_start runs even if leave_mode fails.
    try:
        if mode_values is not None:
            leave_mode(monitor, mode, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
        # The table is written after an error too, so that the frames up to it are kept.
        if rows:
            OUTPUT.mkdir(parents=True)
            with open(OUTPUT / "table.csv", "w", newline="") as table:
                writer = csv.DictWriter(table, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(f"saved {len(rows)} frames to {OUTPUT / 'table.csv'}")
