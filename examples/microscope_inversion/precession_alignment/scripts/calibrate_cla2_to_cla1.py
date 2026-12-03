"""Measure how CLA1 keeps the STEM image still while CLA2 tilts the beam.

A tilt with CLA2 (BEAM TILT) also shifts the probe on the specimen when the tilt's pivot point is
not on the specimen. The ADF1 image then shifts too. CLA1 (BEAM SHIFT) can shift the probe back.
The script measures how many units of CLA1 cancel one unit of CLA2, as a 2 x 2 matrix.

Each change of CLA2 also changes PLA by the matrix of calibrate_cla2_to_pla.py, so that the
diffraction pattern stays at the middle of the screen. Run that calibration first, at the camera
length and TiltBal of this script.

Before the script, put the cross grating in, focus the probe on it, go to STEM mode and assign
ADF1 to a channel. Centre the diffraction pattern on the screen with PLA. The script then takes
15 ADF1 frames:

1. One reference frame.
2. Four frames with CLA1 at +x, -x, +y and -y of its start value.
3. Four frames with CLA2 at +x, -x, +y and -y of its start value.
4. Two frames for each of three other CLA2 values. In the first frame only CLA2 has changed. In
   the second, CLA1 has also changed by the matrix, so the image should be back in its place.

A cross-correlation with the reference gives the image's shift in each frame. The matrix is right
for this probe, this focus and this TiltBal. The script changes only CLA1, CLA2 and PLA. It sets
all three back at the end, also after an error or Ctrl-C.

Rehearsal on the simulated NEOARM, in this folder:
JAX_PLATFORMS=cpu python calibrate_cla2_to_cla1.py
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
    from simulated_neoarm import CROSS_GRATING, DIFF_FOCUS_IL1_DAC, install_simulated_neoarm

    # The 10 um condenser aperture (hole 4) gives a probe of about 7 nm rms on the simulated NEOARM.
    scope = install_simulated_neoarm(specimen=CROSS_GRATING, condenser_hole=4)

from PyJEM import TEM3, detector, sightx  # noqa: E402

from jemwrap import MicroscopeMonitor, PyJEMAdapter  # noqa: E402
from jemwrap.control import (  # noqa: E402
    read_value,
    read_values,
    reset_to_start,
    set_value,
    take_adf1_frame,
)
from microscope_functions import X, Y, centre_beam, image_shift, set_lens_from_below  # noqa: E402

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The simulated NEOARM needs no
# wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)


# CLA1 and CLA2 go this many DAC units to each side of their start values. The values were chosen
# at the NEOARM. The image must shift less than half the period of the grating on ADF1. A larger
# shift looks like a smaller shift the other way to the cross-correlation.
CLA1_KICK_DAC = 256
CLA2_KICK_DAC = 256

# Three changes of CLA2 (x, y), in DAC units, that test the matrix in step 4. They differ from the
# changes of steps 2 and 3, so that the matrix must hold for CLA2 values outside its measurement.
NEW_CLA2_DAC = ((120, 90), (-12, 75), (0, -200))
# The matrix works when step 4 brings the image within this distance of its reference place.
GOOD_ENOUGH_PX = 1.0

# The script waits this long after each change of CLA1 or CLA2, so that the deflector settles.
# The simulated NEOARM needs no wait.
SETTLE_DEFLECTOR_S = 0.0 if SIMULATED else 1.

# The script changes these values. reset_to_start sets them back at the end.
VALUES_TO_RESET = ("deflectors.CLA1", "deflectors.CLA2", "deflectors.PLA")
# calibrate_cla2_to_pla.py saves each of its matrices in a folder of its own here. The script uses
# the newest.
CLA2_TO_PLA_RESULTS = Path(__file__).resolve().parents[1] / "output/calibrate_cla2_to_pla"
OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "output/calibrate_cla2_to_cla1"
    / datetime.now().strftime("%Y-%m-%d_%H%M%S")
)


def set_deflector(name, value):
    """Set the deflector ``name`` (CLA1 or CLA2) to ``value`` (x, y), in DAC units.

    With CLA2, PLA changes too, by the PLA matrix, so that the diffraction pattern stays centred.
    """
    value = np.array(value)
    print(f"{name} -> {tuple(int(round(v)) for v in value)}")
    set_value(monitor, f"deflectors.{name}", tuple(int(round(v)) for v in value))
    if name == "CLA2":
        pla = pla_at_start + pla_per_cla2 @ (value - cla2_at_start)
        print(f"PLA -> {tuple(int(round(v)) for v in pla)}")
        set_value(monitor, "deflectors.PLA", tuple(int(round(v)) for v in pla))
    time.sleep(SETTLE_DEFLECTOR_S)


def take_frame_and_measure_shift(reference, frames, values):
    """Take an ADF1 frame and return the image's shift (x, y) from ``reference``, in pixels.

    The frame goes into ``frames``. CLA1, CLA2 and PLA at the time of the frame go into ``values``.
    """
    frame = take_adf1_frame(monitor).astype(float)
    frames.append(frame)
    values.append([
        [int(v) for v in read_value(monitor, f"deflectors.{name}")]
        for name in ("CLA1", "CLA2", "PLA")
    ])
    return image_shift(reference, frame)


pla_calibrations = sorted(CLA2_TO_PLA_RESULTS.glob("*/cla2_to_pla.json"))
if not pla_calibrations:
    raise RuntimeError(f"no PLA matrix in {CLA2_TO_PLA_RESULTS}. Run calibrate_cla2_to_pla.py.")
pla_calibration = json.loads(pla_calibrations[-1].read_text())

if SIMULATED:
    # At the NEOARM the operator sets spot size 5 and focuses the probe. The operator also sets
    # the camera length and diffraction focus of the PLA matrix, and goes to STEM mode. On the
    # simulated NEOARM the script does it. jemwrap counts spot sizes from 0, so 4 is spot size 5.
    # CL3 at 900 units below the table focuses the probe on the grating, found by ray tracing.
    # jemwrap changes the function mode in TEM mode only, so the preparation starts there.
    scope.tem_stem = 0
    set_value(monitor, "eos.spot_size", 4)
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") - 900, 0.0)
    set_value(monitor, "eos.function_mode", 4)
    set_value(monitor, "eos.current_mag_selector_id", pla_calibration["selector"])
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)
    scope.tem_stem = 1
    # The operator centres the diffraction pattern on the SightX with PLA. A trial change of 1000
    # units of PLA shifts the pattern about 15 px, as in calibrate_cla2_to_pla.py.
    centre_beam(monitor, "PLA", 1000, 0.0)

pla_per_cla2 = np.array(pla_calibration["pla_per_cla2"])
print(f"PLA units per CLA2 unit, measured {pla_calibrations[-1].parent.name}:")
print(np.round(pla_per_cla2, 4))
tiltbal = [int(v) for v in read_value(monitor, "deflectors.TiltBal")]
if tiltbal != pla_calibration["tiltbal"]:
    print(f"TiltBal is {tiltbal}, but the PLA matrix was measured at {pla_calibration['tiltbal']}")

values_at_start = read_values(monitor, VALUES_TO_RESET)
cla1_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.CLA1")])
cla2_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])
pla_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.PLA")])

try:
    frames, values = [], []
    reference = take_adf1_frame(monitor).astype(float)
    frames.append(reference)
    values.append([cla1_at_start.tolist(), cla2_at_start.tolist(), pla_at_start.tolist()])

    # Steps 2 and 3. The image's shift between the +x and -x frames, divided by twice the kick,
    # gives the shift in pixels per DAC unit along x. The same holds along y.
    px_per_dac = {}
    for name, kick_dac, at_start in (
        ("CLA1", CLA1_KICK_DAC, cla1_at_start),
        ("CLA2", CLA2_KICK_DAC, cla2_at_start),
    ):
        columns = []
        for direction in (X, Y):
            set_deflector(name, at_start + kick_dac * direction)
            plus = take_frame_and_measure_shift(reference, frames, values)
            set_deflector(name, at_start - kick_dac * direction)
            minus = take_frame_and_measure_shift(reference, frames, values)
            columns.append((plus - minus) / (2 * kick_dac))
            print(f"{2 * kick_dac} units of {name} shift the image {np.round(plus - minus, 2)} px")
        set_deflector(name, at_start)
        px_per_dac[name] = np.array(columns).T

    # A change of CLA1 cancels the image shift of a change of CLA2 when
    # px_per_dac["CLA1"] @ (CLA1 change) = -px_per_dac["CLA2"] @ (CLA2 change).
    cla1_per_cla2 = -np.linalg.inv(px_per_dac["CLA1"]) @ px_per_dac["CLA2"]
    print(f"CLA1 units per CLA2 unit (CLA1 x, y by CLA2 x, y):\n{np.round(cla1_per_cla2, 4)}")

    # Step 4. A frame with only CLA2 changed, then a frame with CLA1 also changed by the matrix.
    from_reference_px = []
    for change in np.array(NEW_CLA2_DAC):
        set_deflector("CLA2", cla2_at_start + change)
        tilted = take_frame_and_measure_shift(reference, frames, values)
        set_deflector("CLA1", cla1_at_start + cla1_per_cla2 @ change)
        held = take_frame_and_measure_shift(reference, frames, values)
        from_reference_px.append([tilted.tolist(), held.tolist()])
        print(
            f"CLA2 change {tuple(change.tolist())}: the image is {np.hypot(*tilted):.1f} px from "
            f"the reference, {np.hypot(*held):.2f} px with CLA1 from the matrix"
        )
        set_deflector("CLA1", cla1_at_start)
    set_deflector("CLA2", cla2_at_start)
    worst_px = max(np.hypot(*held) for _, held in from_reference_px)
    verdict = "holds" if worst_px <= GOOD_ENOUGH_PX else "does not hold"
    print(
        f"the matrix {verdict} the image: at most {worst_px:.2f} px from the reference, "
        f"limit {GOOD_ENOUGH_PX} px"
    )

    OUTPUT.mkdir(parents=True)
    np.save(OUTPUT / "frames.npy", np.array(frames))
    result = dict(
        units="cla1_per_cla2: CLA1 units (x, y) per CLA2 unit (x, y). A tilt run sets CLA1 = "
        "cla1 + cla1_per_cla2 @ (CLA2 - cla2). The px_per_dac matrices give the shift of the ADF1 "
        "image (x along the columns, y down the rows) per DAC unit. frame_cla1_cla2_pla holds "
        "CLA1, CLA2 and PLA at each frame of frames.npy. PLA followed CLA2 by pla_per_cla2.",
        cla1_per_cla2=cla1_per_cla2.tolist(),
        cla1=cla1_at_start.tolist(),
        cla2=cla2_at_start.tolist(),
        pla=pla_at_start.tolist(),
        pla_per_cla2=pla_per_cla2.tolist(),
        pla_calibration=pla_calibrations[-1].parent.name,
        cla1_px_per_dac=px_per_dac["CLA1"].tolist(),
        cla2_px_per_dac=px_per_dac["CLA2"].tolist(),
        cla1_kick_dac=CLA1_KICK_DAC,
        cla2_kick_dac=CLA2_KICK_DAC,
        cl3=int(read_value(monitor, "lens.CL3")),
        tiltbal=tiltbal,
        new_cla2_dac=[list(change) for change in NEW_CLA2_DAC],
        new_from_reference_px_tilted_and_held=from_reference_px,
        frame_cla1_cla2_pla=values,
    )
    (OUTPUT / "cla2_to_cla1.json").write_text(json.dumps(result, indent=1))
    print(f"saved cla2_to_cla1.json and {len(frames)} frames to {OUTPUT}")

finally:
    print("CLA1, CLA2 and PLA -> their values at the start")
    reset_to_start(monitor, values_at_start)
