"""Tilt the beam around a circle with CLA2, and see whether both calibrations hold the beam still.

CLA2 (BEAM TILT) tilts the beam to AZIMUTHS directions around a circle, one after the other, as a
slow precession. At every direction CLA1 and PLA change by their matrices too, so the image and
the pattern should stay still:

- CLA1 = CLA1 at the start + the matrix of calibrate_cla2_to_cla1.py @ (CLA2 change),
- PLA = PLA at the start + the matrix of calibrate_cla2_to_pla.py @ (CLA2 change).

With ADF1 in, each direction gives an ADF1 frame and a SightX frame. Then ADF1 is retracted, as
for a 4D-STEM run, and the circle is repeated with SightX frames only. A cross-correlation
with the first ADF1 frame gives the STEM image's shift. A SightX frame gives the pattern's place.

Before the script, run both calibrations at this camera length, focus and TiltBal. Put the cross
grating in, go to STEM mode, assign ADF1 to a channel, and centre the pattern with PLA. The script
changes CLA1, CLA2 and PLA, and retracts and inserts ADF1. At the end it sets CLA1, CLA2 and PLA
back and inserts ADF1 again, also after an error or Ctrl-C.

Rehearsal on the simulated NEOARM, in this folder: JAX_PLATFORMS=cpu python tilt_in_a_circle.py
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
    insert_adf1,
    read_value,
    read_values,
    reset_to_start,
    retract_adf1,
    set_value,
    take_adf1_frame,
    take_frame,
)
from microscope_functions import (  # noqa: E402
    centre_beam,
    check_binning,
    find_beam,
    image_shift,
    set_lens_from_below,
)

adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The simulated NEOARM needs no
# wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)


# CLA2 goes this many DAC units from its start value, in each direction. It is the size of the CLA2
# changes of calibrate_cla2_to_cla1.py, so that the matrices hold at this tilt. A choice.
TILT_RADIUS_DAC = 256
# The number of directions around the circle. 12 directions are 30 degrees apart. A choice.
AZIMUTHS = 12
# With CLA1 and PLA from the matrices, the STEM image must stay within GOOD_ENOUGH_ADF1_PX of
# its start place on ADF1. The pattern must stay within GOOD_ENOUGH_SIGHTX_PX on the SightX.
# Choices.
GOOD_ENOUGH_ADF1_PX = 1.0
GOOD_ENOUGH_SIGHTX_PX = 1.0

# The script waits this long after each change of the deflectors, so that they settle. The
# simulated NEOARM needs no wait.
SETTLE_DEFLECTOR_S = 0.0 if SIMULATED else 1.0
# The script waits this long after ADF1 is retracted or inserted, so that the detector has moved.
# 5 s is the principal's value for the NEOARM. The simulated detector moves at once.
MOVE_ADF1_S = 0.0 if SIMULATED else 5.0

# The script changes these values. reset_to_start sets them back at the end.
VALUES_TO_RESET = ("deflectors.CLA1", "deflectors.CLA2", "deflectors.PLA")
RESULTS = Path(__file__).resolve().parents[1] / "output"
OUTPUT = RESULTS / "tilt_in_a_circle" / datetime.now().strftime("%Y-%m-%d_%H%M%S")


def newest(name):
    """Return the newest result ``name`` (such as "calibrate_cla2_to_pla") and its folder's name."""
    found = sorted((RESULTS / name).glob(f"*/{name.removeprefix('calibrate_')}.json"))
    if not found:
        raise RuntimeError(f"no result in {RESULTS / name}. Run {name}.py first.")
    return json.loads(found[-1].read_text()), found[-1].parent.name


def set_deflectors(cla1, cla2, pla):
    """Set CLA1, CLA2 and PLA to the values (x, y) given, in DAC units."""
    for name, value in (("CLA1", cla1), ("CLA2", cla2), ("PLA", pla)):
        value = tuple(int(round(v)) for v in value)
        print(f"{name} -> {value}")
        set_value(monitor, f"deflectors.{name}", value)
    time.sleep(SETTLE_DEFLECTOR_S)


def go_around_the_circle(sightx_frames, adf1_frames=None):
    """Tilt CLA2 to each direction in turn, with CLA1 and PLA from the matrices.

    Each frame of the SightX, and of ADF1 if ``adf1_frames`` is given, goes into its list.
    """
    for angle in ANGLES:
        change = TILT_RADIUS_DAC * np.array([np.cos(angle), np.sin(angle)])
        set_deflectors(cla1_at_start + cla1_per_cla2 @ change, cla2_at_start + change,
                       pla_at_start + pla_per_cla2 @ change)
        if adf1_frames is not None:
            adf1_frames.append(take_adf1_frame(monitor).astype(float))
        sightx_frames.append(take_frame(monitor).astype(float))
    set_deflectors(cla1_at_start, cla2_at_start, pla_at_start)


def pattern_shifts(sightx_frames, at_start):
    """Return the pattern's shift (x, y) from ``at_start`` in each SightX frame, in px."""
    return [(np.array(find_beam(frame)[:2]) - at_start).tolist() for frame in sightx_frames]


def print_per_direction(what, shifts):
    """Print how far ``what`` is from its start place at each direction."""
    for angle, shift in zip(ANGLES, shifts):
        print(f"CLA2 at {np.degrees(angle):3.0f} degrees: {what} is {np.hypot(*shift):.2f} px "
              "from its start place")


pla_calibration, pla_folder = newest("calibrate_cla2_to_pla")
cla1_calibration, cla1_folder = newest("calibrate_cla2_to_cla1")
pla_per_cla2 = np.array(pla_calibration["pla_per_cla2"])
cla1_per_cla2 = np.array(cla1_calibration["cla1_per_cla2"])
print(f"PLA units per CLA2 unit, measured {pla_folder}:\n{np.round(pla_per_cla2, 4)}")
print(f"CLA1 units per CLA2 unit, measured {cla1_folder}:\n{np.round(cla1_per_cla2, 4)}")

if SIMULATED:
    # At the NEOARM the operator sets spot size 5 and focuses the probe. The operator also sets
    # the camera length and diffraction focus of the PLA matrix, and goes to STEM mode. On the
    # simulated NEOARM the script does it, from TEM mode, where jemwrap changes the function mode.
    scope.tem_stem = 0
    # jemwrap counts spot sizes from 0, so 4 is spot size 5. CL3 at 900 units below the table
    # focuses the probe on the grating, found by ray tracing.
    set_value(monitor, "eos.spot_size", 4)
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") - 900, 0.0)
    set_value(monitor, "eos.function_mode", 4)
    set_value(monitor, "eos.current_mag_selector_id", pla_calibration["selector"])
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)
    scope.tem_stem = 1
    # The operator centres the diffraction pattern on the SightX with PLA. A trial change of 1000
    # units of PLA shifts the pattern about 15 px, as in calibrate_cla2_to_pla.py.
    centre_beam(monitor, "PLA", 1000, 0.0)

check_binning(monitor)
tiltbal = [int(v) for v in read_value(monitor, "deflectors.TiltBal")]
for name, calibration in (("PLA", pla_calibration), ("CLA1", cla1_calibration)):
    if tiltbal != calibration["tiltbal"]:
        print(f"TiltBal is {tiltbal}, but the {name} matrix was measured at "
              f"{calibration['tiltbal']}")

values_at_start = read_values(monitor, VALUES_TO_RESET)
cla1_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.CLA1")])
cla2_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])
pla_at_start = np.array([int(v) for v in read_value(monitor, "deflectors.PLA")])

ANGLES = 2 * np.pi * np.arange(AZIMUTHS) / AZIMUTHS
retracted = False
# The first frame of each list is the frame at the start of its circle.
frames = {"adf1": [], "sightx_adf1_in": [], "sightx_adf1_out": []}
try:
    # The first circle, with ADF1 in.
    frames["adf1"].append(take_adf1_frame(monitor).astype(float))
    frames["sightx_adf1_in"].append(take_frame(monitor).astype(float))
    go_around_the_circle(frames["sightx_adf1_in"], frames["adf1"])
    image_px = [image_shift(frames["adf1"][0], frame).tolist() for frame in frames["adf1"][1:]]
    pattern_at_start = np.array(find_beam(frames["sightx_adf1_in"][0])[:2])
    pattern_px = pattern_shifts(frames["sightx_adf1_in"][1:], pattern_at_start)
    print_per_direction("the image", image_px)
    print_per_direction("the pattern", pattern_px)

    # The second circle, with ADF1 retracted. The pattern's start place is measured again.
    print("ADF1 -> retracted")
    # Set first: the detector may have moved even if the call fails. A second insert does no harm.
    retracted = True
    retract_adf1(monitor)
    time.sleep(MOVE_ADF1_S)
    frames["sightx_adf1_out"].append(take_frame(monitor).astype(float))
    go_around_the_circle(frames["sightx_adf1_out"])
    retracted_at_start = np.array(find_beam(frames["sightx_adf1_out"][0])[:2])
    retracted_px = pattern_shifts(frames["sightx_adf1_out"][1:], retracted_at_start)
    print("With ADF1 retracted:")
    print_per_direction("the pattern", retracted_px)

    shifts = {"image": image_px, "pattern": pattern_px, "pattern with ADF1 retracted": retracted_px}
    limits = {"image": GOOD_ENOUGH_ADF1_PX, "pattern": GOOD_ENOUGH_SIGHTX_PX,
              "pattern with ADF1 retracted": GOOD_ENOUGH_SIGHTX_PX}
    # np.max gives NaN when find_beam lost the pattern in any frame, so a lost pattern fails.
    worst = {what: np.max(np.hypot(*np.array(each).T)) for what, each in shifts.items()}
    for what in shifts:
        print(f"With the matrices the {what} stays within {worst[what]:.2f} px, "
              f"limit {limits[what]} px.")
    holds = all(np.isfinite(worst[what]) and worst[what] <= limits[what] for what in worst)
    print("Both calibrations hold the beam." if holds else "The calibrations do not hold the beam.")

    result = dict(
        units="For each direction in angles_deg, with CLA1 and PLA from the matrices, the shift "
        "(x, y) from the start place, in px. image_px is on ADF1. pattern_px and "
        "pattern_px_adf1_retracted are on the SightX.",
        angles_deg=np.degrees(ANGLES).tolist(),
        tilt_radius_dac=TILT_RADIUS_DAC,
        image_px=image_px,
        pattern_px=pattern_px,
        pattern_px_adf1_retracted=retracted_px,
        cla1_per_cla2=cla1_per_cla2.tolist(),
        pla_per_cla2=pla_per_cla2.tolist(),
        cla1_calibration=cla1_folder,
        pla_calibration=pla_folder,
        cla1=cla1_at_start.tolist(),
        cla2=cla2_at_start.tolist(),
        pla=pla_at_start.tolist(),
        tiltbal=tiltbal,
    )
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "tilt_in_a_circle.json").write_text(json.dumps(result, indent=1))
    print(f"saved tilt_in_a_circle.json to {OUTPUT}")

finally:
    # ADF1 goes in first, so that it goes in even if a value fails to go back.
    if retracted:
        print("ADF1 -> inserted")
        insert_adf1(monitor)
        time.sleep(MOVE_ADF1_S)
    # The frames, also after an error.
    for name, kept in frames.items():
        if kept:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            np.save(OUTPUT / f"{name}_frames.npy", np.array(kept))
    print("CLA1, CLA2 and PLA -> their values at the start")
    reset_to_start(monitor, values_at_start)
