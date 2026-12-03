"""Record how the projector lenses, the objective focus and the deflectors move the beam.

The script needs no specimen. It goes through every magnification from X8000 to X500k and every
camera length from 8 cm to 2 m. At each of them it does these steps:

1. It brings IL1, IL2, IL3 and PL1 to the console's values from below.
2. It centres the beam with CLA1 (MAG) or the projector deflector PLA (DIFF). It keeps that value
   for the next magnification or camera length.
3. In MAG, it sets CL3 so that the beam has an rms radius of 20 to 60 px.
4. It kicks the beam with CLA1 (MAG) or CLA2 (DIFF) along +x, -x, +y and -y. Before each set of
   kicks, it centres the beam again.

At some magnifications and camera lengths, the script repeats the kicks in other settings:

- with one projector lens moved up or down, and with several projector lenses moved at once.
- with the objective's fine focus OLf moved up or down, and farther at three camera lengths.
- at MAG X40k, at each spot size, with kicks of SpotA where SpotA moves the beam.
- with each of CL1, CL3, IL1, IL2, IL3 and PL1 brought to the console's value from above, one
  at a time. The jump between the two approaches shows the lag of each lens.

The beam can be off the SightX after a change of the selector or before a centring. Then the script
searches for the beam, as an operator would. It walks the centring deflector out on a spiral. When a
trial kick loses the beam, the script kicks the other way. For a y trial, it then also uses a
smaller kick. If none of this finds the beam, the script stops and sets the microscope back. The
table keeps a kicked or sizing frame that loses the beam, with no centre.

The script changes the function mode (MAG and DIFF only), the selector and the spot size. It also
changes CL1, CL3, OLf, IL1, IL2, IL3, PL1, CLA1, CLA2, PLA and SpotA. It saves each frame to its own
.npy file when it takes the frame. It also writes one line for each frame in table.csv. Both go to
output/record_lens_changes/<time>/, in the folder output/. A line holds what the script did
and every lens and deflector value that the microscope had. For a kicked frame, the columns of the
kicked deflector hold its value before the kick, and kick_x and kick_y hold the kick. At the end,
also after an error or Ctrl-C, it sets every value in VALUES_TO_RESET back to its value at the
start.

Each function mode recalls its own last selector setting. values_at_start holds the selector of
the start mode only. So the script records the other mode first, reads that mode's selector when it
switches to it, and sets that selector again before it leaves. After an interrupt in the other
mode, that mode keeps the selector of the interrupt.

The SightX must be at binning 4 before the start, as in the recordings on the real NEOARM. The sizes
in pixels below are for binning 4, and jemwrap cannot change the binning. The script stops before
its first change if the frames have another size.

All calls to the microscope go through jemwrap, which spaces them by at least 0.1 s and refuses
values that a script must not change.

A rehearsal on the simulated NEOARM runs on the CPU, because the GPU is slower for these small
frames. Run it from the folder fitting/:
JAX_PLATFORMS=cpu python record_lens_changes.py

The simulated NEOARM starts with its gun drifted from the alignment. Alone on it, this script
loses the beam in DIFF. Rehearse it after the alignment scripts on the same simulated NEOARM, in
one Python session. The fitted recording was made that way.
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
    APPROACH_DAC,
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
# The largest DAC value of a lens or a deflector.
DAC_MAX = 65535
MODE_NAMES = {MAG: "MAG", DIFF: "DIFF"}
# The console's selector settings that the script records, in each mode, one step at a time. In MAG,
# selector 6 to 24 is X8000 to X500k. In DIFF, selector 0 to 14 is 8 cm to 2 m. The console tables
# in recordings/ give these values. The model must predict the beam over this range.
RECORDED_SELECTORS = {MAG: range(6, 25), DIFF: range(0, 15)}
# The selector settings where each projector lens moves. In MAG they are X8000, X15k, X40k, X100k,
# X200k and X500k. In DIFF they are 8 cm, 20 cm, 40 cm, 1 m and 1.5 m. They include both ends of
# each range. DIFF 2 m is not one of them, because IL2 is at 65520 there and cannot go 1000 units
# up.
LENS_CHANGE_SELECTORS = {MAG: (6, 9, 13, 17, 20, 24), DIFF: (0, 4, 7, 11, 13)}
PROJECTOR_LENSES = ("IL1", "IL2", "IL3", "PL1")
PROJECTOR_KEYS = tuple(f"lens.{name}" for name in PROJECTOR_LENSES)
# Each projector lens moves by these DAC values. 1000 units changed the magnification at MAG 40k
# by 2 to 20 % (measured on the real NEOARM).
LENS_STEPS_DAC = (-1000, 1000)
# Settings with several lenses moved at once, at X40k (selector 13) and at 40 cm (selector 7). They
# check the model where more than one lens changes.
COMBINED_SELECTORS = {MAG: 13, DIFF: 7}
COMBINED_CHANGES_DAC = ({"IL1": 1000, "IL3": -1000}, {"IL2": -1000, "IL3": 1000, "PL1": -1000})
# The focus series is at X15k, X40k and X100k and at 20 cm, 40 cm and 1 m. FOCUS_STEPS_DAC
# gives the steps of the objective's fine focus OLf. At about 1.7 nm per unit, 3000 units are about
# 5 um of focus. The values are choices. On the simulated NEOARM, 3000 units moved the beam 135 px
# at X200k.
FOCUS_SELECTORS = {MAG: (9, 13, 17), DIFF: (4, 7, 11)}
FOCUS_STEPS_DAC = (-3000, -1000, 1000, 3000)
# The wide focus series makes the predictions depend on the objective's focal length. Within 3000
# units, a focal length 20 % off moves no prediction by more than 1 px. At 9000 units it moves one
# by 28 px. The wide steps go only to the camera lengths, where the beam stays on the SightX. In MAG
# the beam left the SightX or grew too large to centre, at X15k from 6000 units. The values are
# choices, tried on the simulated NEOARM. The fit of the first version leaves out the focus series.
# The recording keeps these frames for the later work on the objective lens.
WIDE_FOCUS_SELECTORS = {MAG: (), DIFF: (4, 7, 11)}
WIDE_FOCUS_STEPS_DAC = (-9000, -6000, 6000, 9000)
# The spot sizes recorded at X40k (selector 13), as PyJEM's indices (spot sizes 1 to 5).
SPOT_SELECTOR = 13
SPOTS = (0, 1, 2, 3, 4)

# The selector settings where each lens also comes to its value from above: X8000, X40k and X500k,
# and 8 cm, 40 cm and 1.5 m. The jump between the two approaches is twice the lens's lag
# (design/lens_hysteresis.md). A lens near DAC_MAX comes from DAC_MAX.
FROM_ABOVE_SELECTORS = {MAG: (6, 13, 24), DIFF: (0, 7, 13)}
ABOVE_LENSES = ("CL1", "CL3", *PROJECTOR_LENSES)
# A kick moves the beam about this far. 60 px keeps all four kicked beams on the SightX.
KICK_PX = 60
# The trial kicks, smallest first. At X500k a kick of 1 DAC unit moves the beam about 2.5 px on the
# real NEOARM (measured). The larger trials are for SpotA near the condenser focus
# and for CLA2 at DIFF 8 cm. On the simulated NEOARM, 500 units of SpotA moved the beam less than
# 5 px. There 5000 units of CLA2 moved the spot about 2 px. The script uses the first trial that
# moves the beam at least SMALLEST_TRIAL_PX. A kick is never smaller than the first trial.
TRIAL_KICKS_DAC = (5, 50, 500, 5000, 20000)
SMALLEST_TRIAL_PX = 5
LARGEST_KICK_DAC = 12000
# The script looks for a beam off the SightX as an operator would. The centring deflector walks out
# from its value on a square spiral of SEARCH_RINGS rings, with a frame at each point. It stops when
# a frame shows the whole beam. Each step moves the beam about SEARCH_STEP_PX. The script calculates
# the step from the deflector's strength at the selector setting before. It scales this strength by
# the change of the magnification or camera length. With steps of a third of the frame, a beam of
# rms radius 60 px is wholly in the frame at one of the points. Six rings reach about 1000 px, two
# frames, in at most 168 frames. The step and the rings are choices.
SEARCH_STEP_PX = 160
SEARCH_RINGS = 6
# The script centres the beam with CLA1 (MAG) or PLA (DIFF) where it is farther from the middle
# than this. The beam then stays on the SightX when the next magnification enlarges its offset. The
# value of the deflector carries over to the next magnification, as on the real NEOARM.
CENTRED_PX = 20
# In MAG, CL3 brings the beam's rms radius into this range. The range is a choice. A beam much
# smaller saturates the camera. A beam much larger touches the edge. The real NEOARM needed CL3
# up to 8600 units above the console's value at X8000 (measured). Doubling steps
# from 500 reach that in five steps. The sizing stops after SIZING_STEPS steps, a choice.
BEAM_RMS_PX = (20, 60)
FIRST_CL3_STEP_DAC = 500
SIZING_STEPS = 10
# At a new spot size, CL3 climbs toward the focus by at most this many steps of FIRST_CL3_STEP_DAC,
# about 9000 units. The real NEOARM needed up to 8600 units above the console's CL3 (above).
MAX_CLIMB_STEPS = 18
# The script waits for the column to settle. It waits longest after a change between MAG and
# DIFF, because then every lens changes. The waits are choices.
SETTLE_MODE_S = 2.0
SETTLE_SELECTOR_S = 1.0
SETTLE_LENS_S = 0.5
SETTLE_DEFLECTOR_S = 0.2
# The simulated NEOARM has no time to settle, so a rehearsal does not wait.
if SIMULATED:
    SETTLE_MODE_S = SETTLE_SELECTOR_S = SETTLE_LENS_S = SETTLE_DEFLECTOR_S = 0.0

# The values read for each frame. The script cannot change CM or the objective, but the fit needs
# them. For each lens, the table has the lens value and the free lens control value. What
# the lens value reports under free lens control on the real NEOARM is not known.
EOS_KEYS = ("function_mode", "current_mag_selector_id", "mag", "spot_size", "alpha_selector")
LENSES_READ = ("CL1", "CL3", "CM", "OLc", "OLf", "IL1", "IL2", "IL3", "PL1")
FREE_LENSES = ("CL1", "CL3", "OLf", "IL1", "IL2", "IL3", "PL1")
DEFLECTORS_READ = ("SpotA", "CLA1", "CLA2", "ShiftBal", "TiltBal", "PLA")
FRAME_FIELDS = ["frame", "setting", "role", "deflector", "kick_x", "kick_y", "from_above"]
BEAM_FIELDS = ["beam_x_px", "beam_y_px", "beam_rms_px"]

OUTPUT = (
    Path(__file__).resolve().parent
    / "output/record_lens_changes"
    / datetime.now().strftime("%Y-%m-%d_%H%M%S")
)


# The functions below write to the table and the output folder that the steps open. go_to_selector
# uses values_at_start.


def read_state(monitor):
    """Read every value of the table now, and return them as plain integers by column name."""
    state = {key: int(read_value(monitor, f"eos.{key}")) for key in EOS_KEYS}
    for name in LENSES_READ:
        state[name] = int(read_value(monitor, f"lens.{name}"))
    for name in FREE_LENSES:
        on, dac = read_value(monitor, f"lens.free_lens_control.{name}")
        state[f"{name}_flc_on"], state[f"{name}_flc_dac"] = int(on), int(dac)
    for name in DEFLECTORS_READ:
        x, y = read_value(monitor, f"deflectors.{name}")
        state[f"{name}_x"], state[f"{name}_y"] = int(x), int(y)
    return state


def record_frame(monitor, state, setting, role, deflector="", kick=(0, 0)):
    """Take one frame, save it with one line of the table, and return the beam as find_beam does.

    ``kick`` is the DAC change of ``deflector`` from its value in ``state``.
    """
    frame = take_frame(monitor)
    name = f"{len(saved_frames):04d}.npy"
    np.save(OUTPUT / name, frame)
    saved_frames.append(name)
    beam = find_beam(frame)
    line = dict(
        frame=name, setting=setting, role=role, deflector=deflector, kick_x=kick[0], kick_y=kick[1]
    )
    # The lenses that came to their values from above, as "CL3" or "", for the fit's lag.
    line["from_above"] = " ".join(sorted(lenses_from_above))
    # The table holds NaN for a beam that is too large to measure, as for no beam.
    line.update(zip(BEAM_FIELDS, np.round(np.where(np.isinf(beam), np.nan, beam), 2)))
    table.writerow(line | state)
    table_file.flush()
    return beam


def lit_pixels(frame):
    """Return the number of pixels of a frame at half its brightest pixel or more."""
    return np.count_nonzero(frame >= 0.5 * frame.max())


def set_lens_from_below(monitor, name, dac):
    """Set one lens under free lens control to ``dac``, from APPROACH_DAC units below."""
    print(f"{name} -> {dac - APPROACH_DAC} -> {dac}")
    set_value(monitor, f"lens.{name}", dac - APPROACH_DAC)
    set_value(monitor, f"lens.{name}", dac)
    lenses_from_above.discard(name)
    time.sleep(SETTLE_LENS_S)


def set_lens_from_above(monitor, name, dac):
    """Set one lens under free lens control to ``dac``, from APPROACH_DAC units above or DAC_MAX."""
    above = min(dac + APPROACH_DAC, DAC_MAX)
    print(f"{name} -> {above} -> {dac}")
    set_value(monitor, f"lens.{name}", above)
    set_value(monitor, f"lens.{name}", dac)
    lenses_from_above.add(name)
    time.sleep(SETTLE_LENS_S)


def go_to_selector(monitor, mode, selector, spot):
    """Bring the microscope to one selector setting and spot size, with every free lens from below.

    Before the change, CL1, CL3, OLf and the projector lenses leave free lens control. They then
    take the console's values for the new selector setting.
    """
    print("CL1, CL3, OLf, IL1, IL2, IL3, PL1 -> the console's values")
    # The value (False, dac) makes reset_to_start switch off free lens control for that lens.
    released = ("lens.CL1", "lens.CL3", "lens.OLf") + PROJECTOR_KEYS
    reset_to_start(monitor, {key: (False, values_at_start[key][1]) for key in released})
    if read_value(monitor, "eos.function_mode") != mode:
        print(f"function mode -> {MODE_NAMES[mode]}")
        set_value(monitor, "eos.function_mode", mode)
        time.sleep(SETTLE_MODE_S)
    print(f"spot size -> {spot}, selector -> {selector}")
    set_value(monitor, "eos.spot_size", spot)
    set_value(monitor, "eos.current_mag_selector_id", selector)
    time.sleep(SETTLE_SELECTOR_S)
    # Each lens that the selector or the spot size changes comes to its value from below. Its iron
    # then has the same history each time, and so the same lag.
    for name in ("CL1", "CL3", "OLf", *PROJECTOR_LENSES):
        set_lens_from_below(monitor, name, int(read_value(monitor, f"lens.{name}")))


def size_beam(monitor, setting, deflector, px_per_dac):
    """Raise CL3 from the console's value until the beam's rms radius is in BEAM_RMS_PX.

    The console's CL3 is near the condenser focus. Above the focus the beam grows with CL3, so the
    script stays above it, as the recording on the real NEOARM did. A beam too large to measure
    counts as too large. Where a change of CL3 moves the beam off the SightX, ``deflector`` looks
    for it, with ``px_per_dac`` as in search_for_beam. The steps double, up from a beam that is too
    small and down from a beam that is too large. When the script has one value of each, each step
    goes halfway between the last two. CL3 first comes to the console's value from below, as every
    change of CL3 does, and it never goes below that value. A beam too large there stays as it is.
    """
    cl3 = lowest_cl3 = int(read_value(monitor, "lens.CL3"))
    set_lens_from_below(monitor, "CL3", cl3)
    *_, rms = search_for_beam(monitor, setting, "sizing", deflector, px_per_dac)
    too_small_cl3 = too_large_cl3 = None
    step = FIRST_CL3_STEP_DAC
    for _ in range(SIZING_STEPS):
        if BEAM_RMS_PX[0] <= rms <= BEAM_RMS_PX[1]:
            return
        if rms < BEAM_RMS_PX[0]:
            too_small_cl3 = cl3
        elif cl3 == lowest_cl3:
            print(f"{setting}: the beam is too large at the console's CL3, {cl3}")
            return
        else:
            too_large_cl3 = cl3
        if too_small_cl3 is not None and too_large_cl3 is not None:
            cl3 = (too_small_cl3 + too_large_cl3) // 2
        else:
            cl3 = cl3 + step if too_large_cl3 is None else cl3 - step
            step *= 2
        cl3 = int(np.clip(cl3, lowest_cl3, DAC_MAX))
        set_lens_from_below(monitor, "CL3", cl3)
        *_, rms = search_for_beam(monitor, setting, "sizing", deflector, px_per_dac)
    print(f"the beam's rms radius is {rms:.0f} px after {SIZING_STEPS} steps of CL3")


def search_for_beam(monitor, setting, role, deflector, px_per_dac):
    """Take a frame and, if it has no whole beam, walk ``deflector`` on a spiral until one has.

    ``px_per_dac`` is an estimate of how far one DAC unit of ``deflector`` moves the beam. The first
    frame has ``role``, and the frames of the spiral have the role "search". The deflector stays
    where the function found the beam. The function returns the beam as find_beam does. The beam
    is whole, or too large to measure, and no further search would help. If no frame has a
    beam, it sets the deflector back and stops the script.
    """
    state = read_state(monitor)
    x0, y0 = state[f"{deflector}_x"], state[f"{deflector}_y"]
    beam = record_frame(monitor, state, setting, role)
    if not np.isnan(beam[2]):
        return beam
    step_dac = SEARCH_STEP_PX / px_per_dac
    print(f"{setting}: the beam is off the SightX, {deflector} looks for it")
    for ring in range(1, SEARCH_RINGS + 1):
        for i in range(-ring, ring + 1):
            for j in range(-ring, ring + 1):
                if max(abs(i), abs(j)) != ring:
                    continue
                # The search moves the deflector by no more than a centring does.
                dx, dy = np.clip(
                    np.round([i * step_dac, j * step_dac]), -LARGEST_KICK_DAC, LARGEST_KICK_DAC
                )
                x = int(np.clip(x0 + dx, 0, DAC_MAX))
                y = int(np.clip(y0 + dy, 0, DAC_MAX))
                print(f"{deflector} -> {(x, y)}")
                set_value(monitor, f"deflectors.{deflector}", (x, y))
                time.sleep(SETTLE_DEFLECTOR_S)
                beam = record_frame(monitor, read_state(monitor), setting, "search")
                if not np.isnan(beam[2]):
                    return beam
    print(f"{deflector} -> {(x0, y0)}")
    set_value(monitor, f"deflectors.{deflector}", (x0, y0))
    raise RuntimeError(f"{setting}: the search did not find the beam")


def trial_kick(monitor, state, setting, deflector, kick):
    """Kick ``deflector`` by ``kick`` DAC units, and by the opposite kick if the beam leaves.

    The kick is from the value in ``state``, and the deflector goes back to that value after each
    frame. The function returns the kick that kept the whole beam on the SightX and the beam's
    centre. If both kicks lost the beam, it returns the last kick and NaN.
    """
    x0, y0 = state[f"{deflector}_x"], state[f"{deflector}_y"]
    for sign in (1, -1):
        signed = (sign * kick[0], sign * kick[1])
        print(f"{deflector} -> {(x0 + signed[0], y0 + signed[1])}")
        set_value(monitor, f"deflectors.{deflector}", (x0 + signed[0], y0 + signed[1]))
        time.sleep(SETTLE_DEFLECTOR_S)
        moved = np.array(record_frame(monitor, state, setting, "trial", deflector, signed)[:2])
        set_value(monitor, f"deflectors.{deflector}", (x0, y0))
        time.sleep(SETTLE_DEFLECTOR_S)
        if np.all(np.isfinite(moved)):
            break
    return signed, moved


def measure_response(monitor, state, setting, deflector):
    """Return how far the beam moves, in px per DAC unit, for a change of ``deflector``.

    The return value is a 2 x 2 matrix. Its first column is how far the beam moves on the SightX
    (x, y) for a change along x. Its second column is the same for a change along y. Trial kicks
    give it. The x trial is the first that moves the beam SMALLEST_TRIAL_PX. The y trial starts at
    the same size. Where it loses the beam both ways, y is the stronger direction, and the next
    smaller trial follows.
    """
    start_px = np.array(record_frame(monitor, state, setting, "trial", deflector)[:2])
    if not np.all(np.isfinite(start_px)):
        raise RuntimeError(f"{setting}: the beam is not wholly on the SightX")
    # Only the trials that keep the deflector inside its DAC range.
    x0, y0 = state[f"{deflector}_x"], state[f"{deflector}_y"]
    room = min(x0, y0, DAC_MAX - x0, DAC_MAX - y0)
    trials = [t for t in TRIAL_KICKS_DAC if t <= room] or [TRIAL_KICKS_DAC[0]]
    for trial in trials:
        kick_x, moved_x = trial_kick(monitor, state, setting, deflector, (trial, 0))
        if not np.all(np.isfinite(moved_x)):
            raise RuntimeError(f"{setting}: {trial} DAC units of {deflector} lose the beam")
        if np.hypot(*(moved_x - start_px)) >= SMALLEST_TRIAL_PX:
            break
    for trial_y in [t for t in trials if t <= trial][::-1]:
        kick_y, moved_y = trial_kick(monitor, state, setting, deflector, (0, trial_y))
        if np.all(np.isfinite(moved_y)):
            break
    else:
        raise RuntimeError(f"{setting}: every y trial of {deflector} loses the beam")
    response = np.column_stack([(moved_x - start_px) / kick_x[0], (moved_y - start_px) / kick_y[1]])
    # The largest trial did not move the beam SMALLEST_TRIAL_PX. The response is mostly noise.
    if np.hypot(*response[:, 0]) * trial < SMALLEST_TRIAL_PX:
        raise RuntimeError(f"{setting}: {trial} DAC units of {deflector} hardly move the beam")
    return response


def centre_beam(monitor, setting, deflector, response):
    """Move ``deflector`` in one step, from ``response``, so that the beam goes to the middle.

    If the beam is off the SightX, search_for_beam finds it first. The function leaves a beam that
    is too large to measure where it is.
    """
    px_per_dac = np.mean(np.hypot(*response))
    centre_px = np.array(search_for_beam(monitor, setting, "centring", deflector, px_per_dac)[:2])
    if not np.all(np.isfinite(centre_px)):
        print(f"{setting}: the beam is too large to centre")
        return
    if np.hypot(*centre_px) <= CENTRED_PX:
        return
    x0, y0 = (int(v) for v in read_value(monitor, f"deflectors.{deflector}"))
    change = np.clip(np.linalg.solve(response, -centre_px), -LARGEST_KICK_DAC, LARGEST_KICK_DAC)
    change_x, change_y = np.rint(change).astype(int)
    centred = (int(np.clip(x0 + change_x, 0, DAC_MAX)), int(np.clip(y0 + change_y, 0, DAC_MAX)))
    print(f"{deflector} -> {centred}")
    set_value(monitor, f"deflectors.{deflector}", centred)
    time.sleep(SETTLE_DEFLECTOR_S)


def kick_for(state, deflector, response):
    """Return the kick in DAC units that moves the beam about KICK_PX, from ``response``."""
    x0, y0 = state[f"{deflector}_x"], state[f"{deflector}_y"]
    px_per_dac = np.mean(np.hypot(*response))
    # The four kicked values must stay inside the DAC range.
    room = min(x0, y0, DAC_MAX - x0, DAC_MAX - y0, LARGEST_KICK_DAC)
    return int(np.clip(KICK_PX / px_per_dac, TRIAL_KICKS_DAC[0], room))


def record_block(monitor, state, setting, deflector, kick):
    """Take five frames, one with no kick and four with ``kick`` DAC units along +x, -x, +y, -y."""
    x0, y0 = state[f"{deflector}_x"], state[f"{deflector}_y"]
    for role, change in (
        ("not deflected", (0, 0)),
        ("deflected +x", (kick, 0)),
        ("deflected -x", (-kick, 0)),
        ("deflected +y", (0, kick)),
        ("deflected -y", (0, -kick)),
    ):
        print(f"{deflector} -> {(x0 + change[0], y0 + change[1])}")
        set_value(monitor, f"deflectors.{deflector}", (x0 + change[0], y0 + change[1]))
        time.sleep(SETTLE_DEFLECTOR_S)
        record_frame(monitor, state, setting, role, deflector, change)
    set_value(monitor, f"deflectors.{deflector}", (x0, y0))
    time.sleep(SETTLE_DEFLECTOR_S)


check_binning(monitor)

# VALUES_TO_RESET holds every value that this script changes. reset_to_start sets them back at the
# end. The script does not read or set back any other value.
VALUES_TO_RESET = (
    "eos.function_mode",
    "eos.current_mag_selector_id",
    "eos.spot_size",
    "lens.CL1",
    "lens.CL3",
    "lens.OLf",
    "lens.IL1",
    "lens.IL2",
    "lens.IL3",
    "lens.PL1",
    "deflectors.SpotA",
    "deflectors.CLA1",
    "deflectors.CLA2",
    "deflectors.PLA",
)
values_at_start = read_values(monitor, VALUES_TO_RESET)
spot_at_start = int(values_at_start["eos.spot_size"])
mode_at_start = int(values_at_start["eos.function_mode"])
other_mode = DIFF if mode_at_start == MAG else MAG
OUTPUT.mkdir(parents=True)
saved_frames = []
lenses_from_above = set()
table_file = open(OUTPUT / "table.csv", "w", newline="")
table = csv.DictWriter(table_file, FRAME_FIELDS + BEAM_FIELDS + list(read_state(monitor)))
table.writeheader()
other_mode_values = None
try:
    for mode in (other_mode, mode_at_start):
        # The script kicks the beam shift CLA1 in MAG and the beam tilt CLA2 in DIFF. It centres
        # with CLA1 in MAG and with the projector deflector PLA in DIFF. PLA moves a diffraction
        # pattern without a change of the illumination.
        deflector = "CLA1" if mode == MAG else "CLA2"
        centring = "CLA1" if mode == MAG else "PLA"
        if mode == other_mode:
            print(f"function mode -> {MODE_NAMES[mode]}")
            other_mode_values = enter_mode(monitor, mode, SETTLE_MODE_S)
        # The strength of the deflector at the selector setting before, in px per DAC unit, and its
        # magnification or camera length. The first setting of each mode has none.
        selector_before = None
        for selector in RECORDED_SELECTORS[mode]:
            go_to_selector(monitor, mode, selector, spot_at_start)
            # The label of the selector setting in table.csv, such as "MAG row 13".
            label = f"{MODE_NAMES[mode]} row {selector}"
            print(f"{label}: {read_value(monitor, 'eos.mag')}")
            if selector_before is not None:
                px_per_dac, mag_before = selector_before
                px_per_dac *= int(read_value(monitor, "eos.mag")) / mag_before
                *_, rms = search_for_beam(monitor, label, "check", centring, px_per_dac)
                # The script sizes a beam that is too large to measure before the trial kicks.
                if mode == MAG and np.isinf(rms):
                    size_beam(monitor, label, deflector, px_per_dac)
            state = read_state(monitor)
            response = measure_response(monitor, state, label, deflector)
            if mode == MAG:
                centring_response = response
            else:
                centring_response = measure_response(monitor, state, label, centring)
            selector_before = (np.mean(np.hypot(*centring_response)), state["mag"])
            centre_beam(monitor, label, centring, centring_response)
            # CL3 is off the axis, so a change of CL3 moves the beam. The script centres it again.
            if mode == MAG:
                size_beam(monitor, label, deflector, selector_before[0])
                centre_beam(monitor, label, centring, centring_response)
            state = read_state(monitor)
            kick = kick_for(state, deflector, response)
            record_block(monitor, state, label, deflector, kick)
            projector_dac = {name: state[f"{name}_flc_dac"] for name in PROJECTOR_LENSES}

            if selector in LENS_CHANGE_SELECTORS[mode]:
                for name in PROJECTOR_LENSES:
                    for step in LENS_STEPS_DAC:
                        set_lens_from_below(monitor, name, projector_dac[name] + step)
                        setting = f"{label}, {name} {step:+d}"
                        centre_beam(monitor, setting, centring, centring_response)
                        record_block(monitor, read_state(monitor), setting, deflector, kick)
                    set_lens_from_below(monitor, name, projector_dac[name])

            if selector in FROM_ABOVE_SELECTORS[mode]:
                # The beam stays where it is, so that the not-deflected frame shows the jump.
                for name in ABOVE_LENSES:
                    set_lens_from_above(monitor, name, int(state[f"{name}_flc_dac"]))
                    setting = f"{label}, {name} from above"
                    record_block(monitor, read_state(monitor), setting, deflector, kick)
                    set_lens_from_below(monitor, name, int(state[f"{name}_flc_dac"]))

            if selector in FOCUS_SELECTORS[mode]:
                # Free lens control may be off, and then the lens reading holds the console's value.
                olf_dac = state["OLf_flc_dac"] if state["OLf_flc_on"] else state["OLf"]
                deflector_dac = (state[f"{deflector}_x"], state[f"{deflector}_y"])
                wide = WIDE_FOCUS_STEPS_DAC if selector in WIDE_FOCUS_SELECTORS[mode] else ()
                for step in FOCUS_STEPS_DAC + wide:
                    # Each step starts from the deflector value of this setting. It does not start
                    # from the centring of the step before.
                    set_value(monitor, f"deflectors.{deflector}", deflector_dac)
                    set_lens_from_below(monitor, "OLf", olf_dac + step)
                    setting = f"{label}, OLf {step:+d}"
                    centre_beam(monitor, setting, centring, centring_response)
                    record_block(monitor, read_state(monitor), setting, deflector, kick)
                print("OLf -> the console's value")
                reset_to_start(monitor, {"lens.OLf": (False, values_at_start["lens.OLf"][1])})
                set_value(monitor, f"deflectors.{deflector}", deflector_dac)

            if selector == COMBINED_SELECTORS[mode]:
                for changes in COMBINED_CHANGES_DAC:
                    for name, step in changes.items():
                        set_lens_from_below(monitor, name, projector_dac[name] + step)
                    setting = f"{label}, " + ", ".join(f"{n} {s:+d}" for n, s in changes.items())
                    centre_beam(monitor, setting, centring, centring_response)
                    record_block(monitor, read_state(monitor), setting, deflector, kick)
                    for name in changes:
                        set_lens_from_below(monitor, name, projector_dac[name])

            if mode == MAG and selector == SPOT_SELECTOR:
                for spot in SPOTS:
                    go_to_selector(monitor, MAG, SPOT_SELECTOR, spot)
                    setting = f"{label}, spot {spot}"
                    # At some spot sizes the console's CL3 lies below the condenser focus, and the
                    # beam may overfill the SightX. There the beam shrinks as CL3 rises. CL3 rises
                    # by steps of FIRST_CL3_STEP_DAC while the lit pixels fall or fill the frame,
                    # at most MAX_CLIMB_STEPS. A step that does neither is undone.
                    cl3 = int(read_value(monitor, "lens.CL3"))
                    lit_px = lit_pixels(take_frame(monitor))
                    for _ in range(MAX_CLIMB_STEPS):
                        higher_cl3 = min(cl3 + FIRST_CL3_STEP_DAC, DAC_MAX)
                        set_lens_from_below(monitor, "CL3", higher_cl3)
                        frame = take_frame(monitor)
                        higher_lit_px = lit_pixels(frame)
                        if not (higher_lit_px < lit_px or higher_lit_px == frame.size):
                            set_lens_from_below(monitor, "CL3", cl3)
                            break
                        cl3, lit_px = higher_cl3, higher_lit_px
                    # A new spot size moves the beam and changes its size, as a new selector
                    # setting does. The script finds and sizes it the same way.
                    *_, rms = search_for_beam(monitor, setting, "check", "CLA1", selector_before[0])
                    if np.isinf(rms):
                        size_beam(monitor, setting, "CLA1", selector_before[0])
                    state = read_state(monitor)
                    response = measure_response(monitor, state, setting, "CLA1")
                    centre_beam(monitor, setting, "CLA1", response)
                    size_beam(monitor, setting, "CLA1", np.mean(np.hypot(*response)))
                    centre_beam(monitor, setting, "CLA1", response)
                    state = read_state(monitor)
                    record_block(monitor, state, setting, "CLA1", kick_for(state, "CLA1", response))
                    # At some spots, SpotA tilts the beam about a point near the specimen. Then it
                    # hardly moves the beam on the SightX. Where SpotA hardly moves the beam, or its
                    # trials lose it, the script leaves out its block at that spot. measure_response
                    # sets SpotA back first.
                    try:
                        response = measure_response(monitor, state, setting, "SpotA")
                    except RuntimeError as problem:
                        print(f"{problem}: no SpotA block at this spot")
                        continue
                    record_block(
                        monitor, state, setting, "SpotA", kick_for(state, "SpotA", response)
                    )
        if mode == other_mode:
            leave_mode(monitor, other_mode, other_mode_values)
finally:
    # After an error in the other mode, its selector and PLA go back too. reset_to_start runs even
    # if that fails.
    try:
        leave_mode(monitor, other_mode, other_mode_values)
    finally:
        print("every value that the script changed -> its value at the start")
        reset_to_start(monitor, values_at_start)
        table_file.close()

print(f"saved {len(saved_frames)} frames and table.csv to {OUTPUT}")
