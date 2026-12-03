"""Measure how far CLA2 (BEAM TILT) tilts the beam at the specimen, in radians per DAC unit.

Before the script, the operator:
- does the condenser stigmator and the tilt balance,
- puts a gold film in and goes to DIFF at 80 cm,
- makes the beam parallel with CL3, and the rings sharp with the diffraction focus (IL1).

The script:
1. centres the pattern with PLA,
2. measures the gold's 111 ring, which lies 10.65 mrad from the direct beam at 200 kV,
3. tilts the beam with CLA2, each way along x and then y, and finds the direct beam each time,
4. fits the tilt per DAC unit, and saves it with its inverse to cla2_tilt.json.

In DIFF a tilt at the specimen moves the whole pattern on the SightX, and a beam shift does not.
The guide has no step for this, so these steps are ours. With TiltBal 600 units off, the tilt per
DAC unit is off by up to a half on the simulated NEOARM. At the microscope the script changes PLA
and CLA2 only, and sets both back at the end, also after an error or Ctrl-C. It saves its result to
output/calibrate_cla2_tilt/<time>/.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python calibrate_cla2_tilt.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

SIMULATED = True  # False at the microscope

if SIMULATED:
    from simulated_neoarm import (
        ALIGNED,
        GOLD_FILM,
        HIDDEN,
        DIFF_FOCUS_IL1_DAC,
        PARALLEL_CL3_DAC,
        install_simulated_neoarm,
    )

    # The operator's gold film. Its rings need more rays for a smooth profile.
    scope = install_simulated_neoarm(specimen=GOLD_FILM, ray_sample_power=20)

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
    GOLD_111_MRAD,
    GOLD_RATIOS,
    GOLD_WEIGHTS,
    X,
    Y,
    check_binning,
    direct_beam,
    ring_radius,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The simulated NEOARM needs no
# wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)


DIFF = 4
# The camera length 80 cm, as for the gold ruler. There the 111 ring has a radius of about 25 px
# on the simulated SightX, and the 220 ring stays on it.
DIFF_SELECTOR = 10

# PLA's trial kick. Notebook 2's fitted model gives about 0.02 px per unit at 80 cm, in
# neoarm_response.json. So 1000 units of PLA shift the pattern about 20 px on the SightX. A choice.
PLA_TRIAL_DAC = 1000

# The CLA2 kicks, each way. With TiltBal right, 1000 units of CLA2 shift the simulated direct beam
# about 3 px on the SightX. The real strength is not known. Each kick doubles the last. The script
# takes the next kick only while the beam stays within MAX_DISTANCE_PX of the middle. Choices.
KICKS_DAC = (500, 1000, 2000, 4000, 8000)
MAX_DISTANCE_PX = 100
# The fit leaves 0.1 px on the simulated NEOARM. More than MAX_LEFT_PX means a frame where the
# script found something else than the direct beam. A choice.
MAX_LEFT_PX = 1.0

# The wait after a change of a deflector. A choice. The simulated NEOARM has no time to settle.
SETTLE_DEFLECTOR_S = 0.0 if SIMULATED else 0.2

# Every value that this script changes. reset_to_start sets them back at the end.
VALUES_TO_RESET = ("deflectors.CLA2", "deflectors.PLA")
OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "output/calibrate_cla2_tilt"
    / datetime.now().strftime("%Y-%m-%d_%H%M%S")
)


def set_cla2(value):
    """Set CLA2 to ``value`` (x, y), in DAC units."""
    print(f"CLA2 -> {tuple(int(v) for v in value)}")
    set_value(monitor, "deflectors.CLA2", tuple(int(v) for v in value))
    time.sleep(SETTLE_DEFLECTOR_S)


def find_direct_beam():
    """Take a frame and return it with the direct beam's place (x, y) from its middle, in px."""
    frame = take_frame(monitor)
    (row, column), _ = direct_beam(frame.astype(float))
    return frame, np.array([column, row]) - (np.array(frame.shape[::-1]) - 1) / 2


if SIMULATED:
    # The operator's preparation on the simulated NEOARM. The condenser stigmator and TiltBal go to
    # their right values. Then DIFF at 80 cm, a parallel beam with CL3, and the diffraction focus
    # with IL1. The values are absolute, so a run from the console's Automate keeps them.
    for name, error in (("CLs", "stigmator_error_dac"), ("TiltBal", "pivot_error_dac")):
        right = np.array(ALIGNED[name]) + np.array(HIDDEN[error][name])
        set_value(monitor, f"deflectors.{name}", tuple(int(v) for v in right))
    set_value(monitor, "eos.function_mode", DIFF)
    set_value(monitor, "eos.current_mag_selector_id", DIFF_SELECTOR)
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") + PARALLEL_CL3_DAC, 0.0)
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)


check_binning(monitor)
if int(read_value(monitor, "eos.function_mode")) != DIFF:
    raise RuntimeError("go to DIFF with the gold's rings on the SightX first")
values_at_start = read_values(monitor, VALUES_TO_RESET)
cla2_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])
# The state of the run, for the record.
selector = int(read_value(monitor, "eos.current_mag_selector_id"))
cl3 = int(read_value(monitor, "lens.CL3"))
tiltbal = tuple(int(v) for v in read_value(monitor, "deflectors.TiltBal"))

try:
    # 1. PLA centres the pattern, so that the CLA2 kicks have room on both sides. Two trial kicks
    # measure how far PLA moves the direct beam on the SightX. One step then centres it.
    pla_start = np.array([int(v) for v in read_value(monitor, "deflectors.PLA")])
    _, off_middle = find_direct_beam()
    pla_px_per_dac = []
    for direction in (X, Y):
        trial = tuple(int(v) for v in pla_start + PLA_TRIAL_DAC * direction)
        print(f"PLA -> {trial} (trial)")
        set_value(monitor, "deflectors.PLA", trial)
        time.sleep(SETTLE_DEFLECTOR_S)
        pla_px_per_dac.append((find_direct_beam()[1] - off_middle) / PLA_TRIAL_DAC)

    pla_change = np.linalg.solve(np.array(pla_px_per_dac).T, -off_middle)
    centred = tuple(int(round(v)) for v in pla_start + pla_change)
    print(f"PLA -> {centred}")
    set_value(monitor, "deflectors.PLA", centred)
    time.sleep(SETTLE_DEFLECTOR_S)
    print(
        f"the direct beam was {np.hypot(*off_middle):.0f} px from the middle, "
        f"now {np.hypot(*find_direct_beam()[1]):.1f} px"
    )

    # 2. The 111 ring gives mrad per px.
    rings_frame, _ = find_direct_beam()
    radius_px, match = ring_radius(rings_frame, GOLD_RATIOS, GOLD_WEIGHTS)
    mrad_per_px = GOLD_111_MRAD / radius_px
    print(f"the 111 ring: {radius_px:.2f} px (match {match:.3f}), {mrad_per_px:.4f} mrad per px")

    # 3. CLA2 kicks each way, each twice the last, while the beam stays near the middle.
    kicks_dac, distances_px, frames = [], [], [rings_frame]
    for axis, direction in (("x", X), ("y", Y)):
        farthest_px = 0.0
        for size in KICKS_DAC:
            if 2 * farthest_px > MAX_DISTANCE_PX:
                break
            set_cla2(cla2_at_start + size * direction)
            plus_frame, plus = find_direct_beam()
            set_cla2(cla2_at_start - size * direction)
            minus_frame, minus = find_direct_beam()
            frames += [plus_frame, minus_frame]
            kicks_dac.append(2 * size * direction)
            distances_px.append(plus - minus)
            print(f"{2 * size} units along {axis}: the beam moves {np.round(plus - minus, 1)} px")
            farthest_px = max(np.hypot(*plus), np.hypot(*minus))
    set_cla2(cla2_at_start)

    # 4. The fit: distance on the SightX = px_per_dac @ kick, by least squares over every kick.
    px_per_dac = np.linalg.lstsq(np.array(kicks_dac), np.array(distances_px), rcond=None)[0].T
    rad_per_dac = px_per_dac * mrad_per_px * 1e-3
    left_px = np.array(distances_px) - np.array(kicks_dac) @ px_per_dac.T
    print(f"CLA2 tilt in urad per DAC unit (SightX x, y by CLA2 x, y):\n{rad_per_dac * 1e6}")
    print(
        f"1 unit of CLA2 x tilts {np.hypot(*rad_per_dac[:, 0]) * 1e6:.3f} urad, "
        f"1 unit of y {np.hypot(*rad_per_dac[:, 1]) * 1e6:.3f} urad"
    )
    print(f"the fit leaves {np.abs(left_px).max():.2f} px at most")
    # A kick that lost the direct beam, so that direct_beam found a gold spot instead, leaves more.
    if np.abs(left_px).max() > MAX_LEFT_PX:
        print(f"more than {MAX_LEFT_PX} px left: look at the frames before trusting the result")

    OUTPUT.mkdir(parents=True)
    np.save(OUTPUT / "frames.npy", np.array(frames))
    result = dict(
        units="rad_per_dac: the tilt (x, y) at the specimen in rad per DAC unit of CLA2 (x, y). "
        "x and y are the SightX's directions at the selector: x along the columns, "
        "y down the rows. dac_per_rad is its inverse.",
        rad_per_dac=rad_per_dac.tolist(),
        dac_per_rad=np.linalg.inv(rad_per_dac).tolist(),
        ring_111_px=radius_px,
        mrad_per_px=mrad_per_px,
        selector=selector,
        cl3=cl3,
        cla2=cla2_at_start.tolist(),
        tiltbal=tiltbal,
        kicks_dac=np.array(kicks_dac).tolist(),
        distances_px=np.array(distances_px).tolist(),
    )
    (OUTPUT / "cla2_tilt.json").write_text(json.dumps(result, indent=1))
    print(f"saved cla2_tilt.json and {len(frames)} frames to {OUTPUT}")

finally:
    print("CLA2 and PLA -> their values at the start")
    reset_to_start(monitor, values_at_start)
