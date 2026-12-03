"""Learn how PLA centres the direct beam in DIFF after CLA2 tilts it.

A tilt with CLA2 (BEAM TILT) shifts the direct beam off the middle of the camera. PLA
(DIFFRACTION SHIFT) shifts it back. The script learns the matrix of PLA units per CLA2 unit. With
each tilt, a tilted 4D-STEM run then sets PLA = centred PLA + matrix @ (CLA2 change).

Before the script, the operator takes the specimen out of the beam and goes to DIFF at 80 cm. CL3
makes the beam parallel, and the diffraction focus (IL1) makes the direct beam a small spot.

The script:
1. centres the beam with PLA. Two trial kicks give how far PLA shifts the beam on the SightX.
2. tilts the beam with CLA2 along x and y, each way, and measures how far the beam goes,
3. computes the matrix and saves it to cla2_to_pla.json,
4. tilts the beam with new CLA2 values, and centres it with PLA from the matrix each time. It
   prints how far the beam still is from the middle of the SightX.

The guide has no step for this, so these steps are ours. The matrix holds for this camera length,
this IL1 and this TiltBal. The script changes PLA and CLA2 only, and sets both back at the end,
also after an error or Ctrl-C. It saves each frame with its CLA2 and PLA values, and the matrix, to
output/calibrate_cla2_to_pla/<time>/.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python calibrate_cla2_to_pla.py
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
        DIFF_FOCUS_IL1_DAC,
        HIDDEN,
        PARALLEL_CL3_DAC,
        install_simulated_neoarm,
    )

    # The operator's specimen is out of the beam, so the beam goes through vacuum.
    scope = install_simulated_neoarm()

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
    X,
    Y,
    centre_beam,
    check_binning,
    find_beam,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The simulated NEOARM needs no
# wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)


DIFF = 4
# The camera length 80 cm. A choice. The matrix holds for this camera length only.
DIFF_SELECTOR = 10

# PLA's trial kick for the centring. Notebook 2's fitted model gives about 0.02 px per unit at
# 80 cm, so 1000 units shift the beam about 20 px on the SightX. A choice.
PLA_TRIAL_DAC = 1000

# CLA2's kicks, each way. 1000 units shift the simulated beam about 2.4 px on the SightX. The
# real strength is not known. Each kick doubles the last. The script takes the next kick only
# while the beam stays within MAX_SHIFT_PX of the middle. Choices.
CLA2_KICKS_DAC = (500, 1000, 2000, 4000, 8000)
MAX_SHIFT_PX = 15

# The new CLA2 changes (x, y) that the matrix centres, in DAC units. None is a kick of the fit,
# and the first two tilt along x and y together. A choice.
NEW_CLA2_DAC = ((3000, 3000), (-5000, 2000), (0, -6000))
# The beam counts as centred within this distance of the middle. A choice.
GOOD_ENOUGH_PX = 1.0

# The wait after a change of a deflector. A choice. The simulated NEOARM has no time to settle.
SETTLE_DEFLECTOR_S = 0.0 if SIMULATED else 0.2

# Every value that this script changes. reset_to_start sets them back at the end.
VALUES_TO_RESET = ("deflectors.CLA2", "deflectors.PLA")
OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "output/calibrate_cla2_to_pla"
    / datetime.now().strftime("%Y-%m-%d_%H%M%S")
)


def set_deflector(name, value):
    """Set the deflector ``name`` (CLA2 or PLA) to ``value`` (x, y), in DAC units."""
    value = tuple(int(round(v)) for v in value)
    print(f"{name} -> {value}")
    set_value(monitor, f"deflectors.{name}", value)
    time.sleep(SETTLE_DEFLECTOR_S)


def find_beam_centre(frames, values):
    """Take a frame and return the beam's centre (x, y) from the middle of the SightX, in px.

    The frame goes into ``frames``, and CLA2 and PLA at that frame into ``values``.
    """
    frame = take_frame(monitor)
    frames.append(frame)
    values.append(
        [[int(v) for v in read_value(monitor, f"deflectors.{name}")] for name in ("CLA2", "PLA")]
    )
    x, y, _ = find_beam(frame.astype(float))
    if np.isnan(x):
        raise RuntimeError("the beam is not whole on the SightX: make the kicks smaller")
    return np.array([x, y])


if SIMULATED:
    # The operator's preparation on the simulated NEOARM. The condenser stigmator goes to its right
    # value. TiltBal keeps the console's value, as in calibrate_cla2_to_cla1.py, because the matrix
    # holds for one TiltBal only. Then DIFF at 80 cm, a parallel beam with CL3, and the diffraction
    # focus with IL1 make the direct beam a small spot.
    right = np.array(ALIGNED["CLs"]) + np.array(HIDDEN["stigmator_error_dac"]["CLs"])
    set_value(monitor, "deflectors.CLs", tuple(int(v) for v in right))
    set_value(monitor, "deflectors.TiltBal", tuple(ALIGNED["TiltBal"]))
    set_value(monitor, "eos.function_mode", DIFF)
    set_value(monitor, "eos.current_mag_selector_id", DIFF_SELECTOR)
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") + PARALLEL_CL3_DAC, 0.0)
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)


check_binning(monitor)
if int(read_value(monitor, "eos.function_mode")) != DIFF:
    raise RuntimeError("go to DIFF with the direct beam on the SightX first")
values_at_start = read_values(monitor, VALUES_TO_RESET)
cla2_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])

try:
    frames, values = [], []

    # 1. PLA centres the beam. Its trial kicks give the beam's shift on the SightX per PLA unit.
    pla_response = centre_beam(monitor, "PLA", PLA_TRIAL_DAC, SETTLE_DEFLECTOR_S)
    pla_px_per_dac = np.array(pla_response).T
    centred_pla = np.array([int(v) for v in read_value(monitor, "deflectors.PLA")])
    print(f"the beam is {np.hypot(*find_beam_centre(frames, values)):.1f} px from the middle")

    # 2. CLA2 kicks each way along x and y, each twice the last, while the beam stays near.
    cla2_kicks_dac, cla2_shifts_px = [], []
    for direction in (X, Y):
        farthest_px = 0.0
        for size in CLA2_KICKS_DAC:
            if 2 * farthest_px > MAX_SHIFT_PX:
                break
            set_deflector("CLA2", cla2_at_start + size * direction)
            plus = find_beam_centre(frames, values)
            set_deflector("CLA2", cla2_at_start - size * direction)
            minus = find_beam_centre(frames, values)
            cla2_kicks_dac.append(2 * size * direction)
            cla2_shifts_px.append(plus - minus)
            print(f"{2 * size} units of CLA2 shift the beam {np.round(plus - minus, 1)} px")
            farthest_px = max(np.hypot(*plus), np.hypot(*minus))
    set_deflector("CLA2", cla2_at_start)

    # 3. Shift on the SightX = cla2_px_per_dac @ kick, by least squares over the kicks. The PLA
    # change that cancels a CLA2 change solves pla_px_per_dac @ pla = -cla2_px_per_dac @ cla2.
    cla2_px_per_dac = np.linalg.lstsq(np.array(cla2_kicks_dac), np.array(cla2_shifts_px))[0].T
    pla_per_cla2 = -np.linalg.inv(pla_px_per_dac) @ cla2_px_per_dac
    left_px = np.array(cla2_shifts_px) - np.array(cla2_kicks_dac) @ cla2_px_per_dac.T
    print(f"PLA units per CLA2 unit (PLA x, y by CLA2 x, y):\n{np.round(pla_per_cla2, 4)}")
    print(f"the fit of the CLA2 kicks leaves {np.abs(left_px).max():.2f} px at most")

    # 4. Each new CLA2 tilt, then PLA from the matrix centres the beam.
    from_middle_px = []
    for change in np.array(NEW_CLA2_DAC):
        set_deflector("CLA2", cla2_at_start + change)
        tilted = find_beam_centre(frames, values)
        set_deflector("PLA", centred_pla + pla_per_cla2 @ change)
        centred = find_beam_centre(frames, values)
        from_middle_px.append([tilted.tolist(), centred.tolist()])
        print(
            f"CLA2 change {tuple(change.tolist())}: the beam is {np.hypot(*tilted):.1f} px from "
            f"the middle, {np.hypot(*centred):.2f} px after PLA from the matrix"
        )
    set_deflector("CLA2", cla2_at_start)
    set_deflector("PLA", centred_pla)
    worst_px = max(np.hypot(*centred) for _, centred in from_middle_px)
    verdict = "centres" if worst_px <= GOOD_ENOUGH_PX else "does not centre"
    print(
        f"the matrix {verdict} the beam: at most {worst_px:.2f} px from the middle, "
        f"limit {GOOD_ENOUGH_PX} px"
    )

    OUTPUT.mkdir(parents=True)
    np.save(OUTPUT / "frames.npy", np.array(frames))
    result = dict(
        units="pla_per_cla2: PLA units (x, y) per CLA2 unit (x, y). A tilt run sets PLA = "
        "centred_pla + pla_per_cla2 @ (CLA2 - cla2). The px_per_dac matrices give the shift on "
        "the SightX (x along the columns, y down the rows) per DAC unit. frame_cla2_pla holds "
        "CLA2 and PLA at each frame of frames.npy.",
        pla_per_cla2=pla_per_cla2.tolist(),
        centred_pla=centred_pla.tolist(),
        cla2=cla2_at_start.tolist(),
        pla_px_per_dac=pla_px_per_dac.tolist(),
        cla2_px_per_dac=cla2_px_per_dac.tolist(),
        selector=int(read_value(monitor, "eos.current_mag_selector_id")),
        cl3=int(read_value(monitor, "lens.CL3")),
        il1=int(read_value(monitor, "lens.IL1")),
        tiltbal=[int(v) for v in read_value(monitor, "deflectors.TiltBal")],
        cla2_kicks_dac=np.array(cla2_kicks_dac).tolist(),
        cla2_shifts_px=np.array(cla2_shifts_px).tolist(),
        new_cla2_dac=[list(change) for change in NEW_CLA2_DAC],
        new_from_middle_px_tilted_and_centred=from_middle_px,
        frame_cla2_pla=values,
    )
    (OUTPUT / "cla2_to_pla.json").write_text(json.dumps(result, indent=1))
    print(f"saved cla2_to_pla.json and {len(frames)} frames to {OUTPUT}")

finally:
    print("CLA2 and PLA -> their values at the start")
    reset_to_start(monitor, values_at_start)
