"""Run every alignment script in the guide's order, and repeat the chain until it settles.

Each script sets its own setting with a 3 x 3 grid and a fit, or with the saved calibration
(`output/alignment_calibration.json`). Every line the scripts print goes to a log in `output/`.
The console shows two lines a step. The chain settles when a pass changes no setting by enough
to move its response by the good-enough limit (3 px, GOOD_ENOUGH_PX). A script that stops with an
error stops the chain. That script has set its own values back, and the scripts before it keep
theirs.

The objective stigmator and image focus are not in the chain. The HT centre needs a specimen with
features in focus.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python align_all.py
"""

import contextlib
import io
import runpy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

SIMULATED = True

if SIMULATED:
    from simulated_neoarm import ALIGNED, CROSS_GRATING, HIDDEN, install_simulated_neoarm

    scope = install_simulated_neoarm()
    scope.deflectors["OLs"] = list(
        np.array(ALIGNED["OLs"]) + np.array(HIDDEN["stigmator_error_dac"]["OLs"])
    )
from PyJEM import TEM3, detector, sightx  # noqa: E402

from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import read_value  # noqa: E402
from microscope_functions import find_calibration_file, load_calibration  # noqa: E402

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

STEPS = (
    "gun_alignment.py",
    "spot_alignment.py",
    "centre_aperture.py",
    "condenser_stigmator.py",
    "tilt_balance.py",
    "shift_balance.py",
    "diff_focus.py",
    "ht_centre.py",
)
SETTINGS = {
    "GunA1": "deflectors.GunA1",
    "GunA2": "deflectors.GunA2",
    "Apt3": "apertures.position",
    "CLs": "deflectors.CLs",
    "TiltBal": "deflectors.TiltBal",
    "ShiftBal": "deflectors.ShiftBal",
}
MAX_PASSES = 3


SCRIPTS = Path(__file__).parent
for script in STEPS:
    if f"SIMULATED = {SIMULATED}\n" not in (SCRIPTS / script).read_text():
        raise SystemExit(f"set SIMULATED = {SIMULATED} in {script} first")
LOG = SCRIPTS.parent / "output" / f"align_all_{time.strftime('%Y-%m-%d_%H%M%S')}.log"
LOG.parent.mkdir(exist_ok=True)


def read_settings():
    """Return the value of each setting in SETTINGS (x, y in DAC units)."""
    return {name: np.array(read_value(monitor, key), dtype=int) for name, key in SETTINGS.items()}


def find_unsettled_settings(before, after):
    """Return the settings whose change moves their response by more than the good-enough limit."""
    aperture = read_value(monitor, "apertures.selected")
    names = []
    for name in SETTINGS:
        saved_name = f"Apt3, aperture {aperture}" if name == "Apt3" else name
        calibration = load_calibration(find_calibration_file(SIMULATED), saved_name)
        response_per_dac = np.array(calibration["response_per_dac"])
        response_change = np.linalg.norm(response_per_dac @ (after[name] - before[name]))
        if response_change > calibration["good_enough"]:
            names.append(name)
    return names


def run_step(script):
    """Run one alignment script, add all it prints to LOG, and return what it printed."""
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            runpy.run_path(str(SCRIPTS / script), run_name="__main__")
    finally:
        with LOG.open("a") as log:
            log.write(f"--- {script}\n{printed.getvalue()}")
    return printed.getvalue()


print(f"every change goes to {LOG}")
for pass_number in range(1, MAX_PASSES + 1):
    print(f"pass {pass_number}")
    pass_start = time.time()
    before = read_settings()
    for script in STEPS:
        step_start = time.time()
        if SIMULATED:
            scope.specimen = CROSS_GRATING if script == "ht_centre.py" else None
        try:
            printed = run_step(script)
        except Exception as error:
            print(f"  {script} stopped: {error}")
            raise SystemExit("the chain stops here")
        for line in printed.splitlines():
            if " now " in line or "oscillates" in line or "saved calibration" in line:
                print(f"  {line}")
        print(f"  {script}: {time.time() - step_start:.0f} s")
    print(f"pass {pass_number}: {time.time() - pass_start:.0f} s")

    changed = find_unsettled_settings(before, read_settings())
    if not changed:
        print(f"settled after pass {pass_number}")
        break
    print(f"still changing: {', '.join(changed)}")
else:
    print(f"not settled after {MAX_PASSES} passes")
