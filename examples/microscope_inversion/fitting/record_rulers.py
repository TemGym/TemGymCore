"""Record the predictor's two rulers, a cross grating in MAG and gold rings in DIFF.

The fitted model predicts what the SightX shows, in pixels. A ruler turns pixels into lengths and
angles at the specimen. In MAG, the ruler is a cross grating of 2160 lines/mm. Its period is
463 nm. The period in px at one magnification gives nm per px there. In DIFF, the ruler is a gold
film. Its 111 ring lies at the angle wavelength / d(111), which is 10.65 mrad at 200 kV. The ring's
radius in px at one camera length gives mrad per px there. The fitted model's ratios carry each
ruler to every other magnification or camera length. `neoarm_fit.ipynb` reads the two frames.

One run records one ruler. Set RULER, put that specimen in, focus it, and start the script:

- "grating": the script works at MAG X40k and spreads the beam with CL3 over many periods.
- "gold": the script works at the camera length 80 cm. The rings separate only with a nearly
  parallel beam. The guide says "minimise the diffraction spot with CL3". The script finds that
  CL3 by where the rings match best, and measures them there. CM is not touched.

The script changes the function mode, the selector, the projector lenses and CL3. Each projector
lens comes to the console's value from below, because the model assumes that each lens has this
history. Every value goes back to its value at the start, CL3 from below. It saves the frame, with
the selector and the measured period or ring radius, to a new folder in `output/record_rulers/`, in
the folder output/.

A rehearsal on the simulated NEOARM runs on the CPU. Run it from the folder fitting/:
JAX_PLATFORMS=cpu python record_rulers.py

The simulated NEOARM starts with its gun drifted from the alignment. Alone on it, the gold ruler
finds no beam, and the grating reads a period about 7 % short. Rehearse the rulers after
gun_alignment.py on the same simulated NEOARM.
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

SIMULATED = True  # False at the microscope
RULER = "grating"  # or "gold"

if SIMULATED:
    from simulated_neoarm import CROSS_GRATING, GOLD_FILM, install_simulated_neoarm

    # The operator's specimen, in focus. The gold's rings need more rays for a smooth profile.
    if RULER == "grating":
        install_simulated_neoarm(specimen=CROSS_GRATING)
    else:
        install_simulated_neoarm(specimen=GOLD_FILM, ray_sample_power=20)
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
    APPROACH_DAC,
    GOLD_RATIOS,
    GOLD_WEIGHTS,
    ILLUMINATION_BLUR_PX,
    check_binning,
    enter_mode,
    leave_mode,
    ring_radius,
    set_lens_from_below,
    smallest_spot,
)

# grating_period pads the frame to this many pixels before its Fourier transform. The peak of a
# period of 50 px falls on a grid of about 0.1 % of its frequency. The value is a choice.
PADDED_PX = 4096

MAG, DIFF = 0, 4
# The console's selector settings of the rulers, magnification selector 13 (X40k) and camera length
# selector 10 (80 cm). At X40k, the grating's period is 73 px on the simulated SightX. At 80 cm, the
# gold's 111 ring has a radius of about 25 px, and its 220 ring stays on the SightX. Both are
# choices.
MAG_SELECTOR = 13
DIFF_SELECTOR = 10
# CL3 spreads the beam over the grating this far above its value, approached from below, as in
# ht_centre.py. The value is a choice.
CL3_SPREAD_DAC = 3000
# For the gold, the script looks for the smallest spot at CL3 values about its value. It looks
# coarsely, then finely about the best coarse value. On the simulated NEOARM the spot is smallest
# about 400 units below the console's CL3, and the 111 ring measures about 25 px there. The real
# NEOARM's best value is not known. Both sets are choices.
COARSE_RING_OFFSETS_DAC = tuple(range(-6000, 3001, 1000))
FINE_RING_OFFSETS_DAC = tuple(range(-1000, 1001, 200))
# The projector lenses. Each lens comes to the console's value from below, as in the recording that
# the model fits. On the simulated NEOARM, a lens's lag moves the magnification by a few percent.
PROJECTOR_LENSES = ("IL1", "IL2", "IL3", "PL1")
# The script waits for the column to settle. It waits 2 s after a change between MAG and DIFF,
# because then every lens changes. The waits are choices.
SETTLE_LENS_S = 0.5
SETTLE_MODE_S = 2.0
SETTLE_SELECTOR_S = 1.0
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_LENS_S = SETTLE_MODE_S = SETTLE_SELECTOR_S = 0.0


def grating_period(frame):
    """Return the period of a cross grating in a frame, in px.

    The grating's two lines give the two strongest peaks of the frame's Fourier transform, at right
    angles. The function first removes the light's slow variation and tapers the frame at its edges,
    as in feature_shift. The period is the mean of the two peaks' periods, each placed between grid
    points by a parabola.
    """
    rows, columns = frame.shape
    ky = np.fft.fftfreq(rows)[:, None]
    kx = np.fft.rfftfreq(columns)[None, :]
    blur = np.exp(-2 * (np.pi * ILLUMINATION_BLUR_PX) ** 2 * (kx**2 + ky**2))
    edges = frame.astype(float) - np.fft.irfft2(np.fft.rfft2(frame) * blur, frame.shape)
    edges *= np.outer(np.hanning(rows), np.hanning(columns))
    power = np.abs(np.fft.fftshift(np.fft.fft2(edges, (PADDED_PX, PADDED_PX)))) ** 2
    middle = PADDED_PX // 2
    fy, fx = np.indices(power.shape) - middle
    # Frequencies below one period across the blur come from the light. They do not come from the
    # grating.
    power[np.hypot(fx, fy) < PADDED_PX / (2 * np.pi * ILLUMINATION_BLUR_PX)] = 0
    periods = []
    for _ in range(2):
        row, column = np.unravel_index(np.argmax(power), power.shape)
        offsets = []
        for before, peak, after in (
            power[row - 1 : row + 2, column],
            power[row, column - 1 : column + 2],
        ):
            offsets.append(0.5 * (before - after) / (before - 2 * peak + after))
        frequency = np.hypot(row + offsets[0] - middle, column + offsets[1] - middle) / PADDED_PX
        periods.append(1 / frequency)
        # The function removes the peak, its mirror image and their surroundings before the next
        # search.
        for r, c in ((row, column), (2 * middle - row, 2 * middle - column)):
            power[np.hypot(fy + middle - r, fx + middle - c) < 0.2 * frequency * PADDED_PX] = 0
    return float(np.mean(periods))


adapter = PyJEMAdapter(
    connect=not SIMULATED, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
)
# jemwrap waits at least 0.1 s between two calls to the real NEOARM. The value is a choice. The
# simulated NEOARM needs no wait, so a rehearsal waits 1 ms.
monitor = MicroscopeMonitor(adapter=adapter, rate_hz=1000.0 if SIMULATED else 10.0)

OUTPUT = (
    Path(__file__).resolve().parent
    / "output/record_rulers"
    / datetime.now().strftime("%Y-%m-%d_%H%M%S")
)
mode, selector = (MAG, MAG_SELECTOR) if RULER == "grating" else (DIFF, DIFF_SELECTOR)

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "lens.CL3",
    *(f"lens.{name}" for name in PROJECTOR_LENSES),
)
check_binning(monitor)
values_at_start = read_values(monitor, VALUES_TO_RESET)
# The lens value of CL3 at the start. values_at_start holds the free lens control value of CL3.
# That value is not the lens value while free lens control is off.
cl3_at_start = int(read_value(monitor, "lens.CL3"))
mode_values = None
try:
    print(f"function mode -> {'MAG' if mode == MAG else 'DIFF'}")
    mode_values = enter_mode(monitor, mode, SETTLE_MODE_S)
    print(f"selector -> {selector}")
    set_value(monitor, "eos.current_mag_selector_id", selector)
    time.sleep(SETTLE_SELECTOR_S)
    for name in PROJECTOR_LENSES:
        set_lens_from_below(monitor, name, int(read_value(monitor, f"lens.{name}")), SETTLE_LENS_S)
    cl3 = int(read_value(monitor, "lens.CL3"))
    if RULER == "grating":
        set_lens_from_below(monitor, "CL3", cl3 + CL3_SPREAD_DAC, SETTLE_LENS_S)
    else:
        # The guide says "minimise the diffraction spot with CL3". The beam at the specimen is then
        # most nearly parallel, and the rings are sharp.
        coarse = smallest_spot(monitor, "CL3", COARSE_RING_OFFSETS_DAC, SETTLE_LENS_S)
        set_lens_from_below(monitor, "CL3", coarse, SETTLE_LENS_S)
        smallest_spot_cl3 = smallest_spot(monitor, "CL3", FINE_RING_OFFSETS_DAC, SETTLE_LENS_S)
        print(f"the smallest spot: CL3 {smallest_spot_cl3}")
        set_lens_from_below(monitor, "CL3", smallest_spot_cl3, SETTLE_LENS_S)
    frame = take_frame(monitor)
    if RULER == "grating":
        measured = grating_period(frame)
        print(f"the grating's period at magnification selector {selector}: {measured:.2f} px")
    else:
        measured, match = ring_radius(frame, GOLD_RATIOS, GOLD_WEIGHTS)
        print(
            f"the gold 111 ring's radius at camera length selector {selector}: {measured:.2f} px "
            f"(match {match:.3f})"
        )
    OUTPUT.mkdir(parents=True)
    # The key "row" holds the selector setting, as in the ruler files recorded before.
    np.savez(
        OUTPUT / f"ruler_{RULER}.npz", frame=frame, mode=mode, row=selector, measured_px=measured
    )
    print(f"saved the frame to {OUTPUT}")
finally:
    print("every value that the script changed -> its value at the start")
    try:
        # CL3 goes below its value at the start, so that reset_to_start brings it back from below.
        print(f"CL3 -> {cl3_at_start - APPROACH_DAC}")
        set_value(monitor, "lens.CL3", cl3_at_start - APPROACH_DAC)
        leave_mode(monitor, mode, mode_values)
    finally:
        reset_to_start(monitor, values_at_start)
