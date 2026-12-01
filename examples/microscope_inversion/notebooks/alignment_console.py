"""A console for practising an alignment by hand on the simulated NEOARM, with keys and buttons.

Each alignment notebook opens it with one of the alignments at the bottom of this file. After each
change the console runs the alignment's test once: a wobble, the anode wobbler, a change of spot
size, or CL3 through its crossover. It sends the frames as a looping picture, which the notebook
plays by itself, with a faint trail as on a phosphor screen. Under the controls TemGym draws the
test's two sides through the column (ray_views.py). "Misalign" puts the settings off by amounts
you cannot see, and "Automate" runs the alignment's script from where you are.
"""

import base64
import contextlib
import dataclasses
import io
import time
from pathlib import Path
from typing import Callable

import ipywidgets
import jax.numpy as jnp
import numpy as np
from ipyevents import Event
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

import jemwrap.control
import microscope_functions
import ray_views
from jemwrap import MicroscopeMonitor, PyJEMAdapter
from jemwrap.control import read_value, set_value
from microscope_functions import APERTURE_CL3_STEP_DAC, X, Y, set_lens_from_below
from simulated_neoarm import (
    ALIGNED,
    DRAWING,
    GOLD_FILM,
    GUN_RIGHT,
    HIDDEN,
    DIFF_FOCUS_IL1_DAC,
    PARALLEL_CL3_DAC,
    SPECIMEN_Z,
    TRUTH,
    install_simulated_neoarm,
    whole_column,
)
from temgym_core.components import Plane
from temgym_core.ray import Ray
from temgym_core.plotting import legacy_beam_plot_params, plot_model, trace_ray_paths
from temgym_core.run import run_to_end

# A wobbler steps through one cycle in this many frames, at even steps of a sine wave. A test of
# two settings shows each for half of them. Each simulated frame takes about 20 ms. The picture
# shows each frame for FRAME_MS, so one cycle lasts about 0.8 s. The values are choices.
CYCLE_FRAMES = 12
FRAME_MS = 70
# Each new frame keeps this fraction of the last picture, so the beam leaves a fading trail. At
# 0.6 the trail of one wobble fades to a tenth within about five frames. The value is a choice.
TRAIL = 0.6
# While Automate runs, the screen shows each frame that the script takes and waits this long, so
# that the eye can follow the steps. The value is a choice.
AUTOMATE_PAUSE_S = 0.15
# The script's last printed lines that the screen shows beside each frame.
AUTOMATE_LINES = 14
# The selectors that + and - can reach: in MAG (0) X8000 to X500k, in DIFF (4) 8 cm to 2 m.
SELECTOR_RANGE = {0: (6, 24), 4: (0, 14)}
# PyJEM counts the spot sizes from 0. The guide's spot size 1 is 0, and its spot size 5 is 4.
SPOT_1, SPOT_5 = 0, 4
# The condenser stigmator's test takes CL3 this far below and above its value, as the script does.
STIGMATOR_CL3_DAC = (500, 300)
# The gun tilt's test sets CL3 this far below the value where the spot-1 beam is smallest, as
# gun_alignment.py does.
TILT_CL3_BELOW_POINT_DAC = 600


@dataclasses.dataclass
class Test:
    """One test that the console repeats after each change, such as the Tilt X wobbler.

    ``frames()`` gives the SightX frames of one cycle, ``picture(show_answer, scales)`` the ray
    view. The arrow keys change ``setting``. ``centre_at`` holds values set while centring.
    """

    name: str
    setting: str
    frames: Callable
    picture: Callable
    centre_at: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Alignment:
    """What the console needs of an alignment: its settings, tests and right values.

    ``settings`` maps the console's names to jemwrap's, ``right`` jemwrap's names to right values.
    ``mode`` is 0 for MAG and 4 for DIFF. ``step_dac`` holds a small and a large change.
    ``notes()`` and ``answer()`` give extra lines beside the SightX, the second for the answer.
    With ``centres_beam`` False the console never centres the beam, and ``centring`` only moves it.
    With ``log_screen`` True the screen shows the logarithm of the counts, so faint rings show.
    With ``rays_beside`` True the ray view sits to the right of the values, beside the controls.
    """

    mode: int
    selector: int
    settings: dict
    right: dict
    misalign_dac: int
    step_dac: tuple
    centring: str
    centring_dac: int
    tests: list
    notes: Callable = None
    answer: Callable = None
    centres_beam: bool = True
    log_screen: bool = False
    rays_beside: bool = False


def wobble_frames(monitor, wobbler, kick):
    """Move ``wobbler`` (such as CLA2) through one sine cycle of amplitude ``kick`` and back.

    Return the SightX frame at each step.
    """
    rest = np.array(read_value(monitor, f"deflectors.{wobbler}"), dtype=int)
    frames = []
    for step in range(CYCLE_FRAMES):
        moved = rest + np.round(kick * np.sin(2 * np.pi * step / CYCLE_FRAMES)).astype(int)
        set_value(monitor, f"deflectors.{wobbler}", tuple(int(v) for v in moved))
        frames.append(jemwrap.control.take_frame(monitor))
    set_value(monitor, f"deflectors.{wobbler}", tuple(int(v) for v in rest))
    return frames


def two_settings_frames(monitor, set_first, set_second, set_back):
    """Take a frame after ``set_first()`` and one after ``set_second()``, then ``set_back()``.

    Return them as one cycle: each frame for half of it.
    """
    set_first()
    first = jemwrap.control.take_frame(monitor)
    set_second()
    second = jemwrap.control.take_frame(monitor)
    set_back()
    return [first] * (CYCLE_FRAMES // 2) + [second] * (CYCLE_FRAMES // 2)


def anode_frames(monitor):
    """Return one cycle of the anode wobbler: the simulated wobbler changes side at each frame."""
    set_value(monitor, "gun.a2_wobbler", True)
    sides = [jemwrap.control.take_frame(monitor), jemwrap.control.take_frame(monitor)]
    set_value(monitor, "gun.a2_wobbler", False)
    return [sides[0]] * (CYCLE_FRAMES // 2) + [sides[1]] * (CYCLE_FRAMES // 2)


def cl3_frames(monitor, below_dac, above_dac):
    """Return one cycle of CL3 ``below_dac`` under and ``above_dac`` over its value, from below."""
    cl3 = int(read_value(monitor, "lens.CL3"))
    return two_settings_frames(
        monitor,
        lambda: set_lens_from_below(monitor, "CL3", cl3 - below_dac, 0.0),
        lambda: set_lens_from_below(monitor, "CL3", cl3 + above_dac, 0.0),
        lambda: set_lens_from_below(monitor, "CL3", cl3, 0.0),
    )


def balance(scope, monitor, state, name, wobbler, centring, mode, selector, centring_dac):
    """Return the alignment of TiltBal or ShiftBal (``name``), wobbled by ``wobbler``."""
    console_name = ray_views.CONSOLE_NAME[name]
    right = np.array(ALIGNED[console_name]) + np.array(HIDDEN["pivot_error_dac"][console_name])
    setting = {"TiltBal": "TILT BALANCE", "ShiftBal": "SHIFT BALANCE"}[name]
    state["wobbler"] = wobbler
    tests = []
    for axis, direction in (("x", X), ("y", Y)):
        tests.append(Test(
            name=f"{wobbler} wobbling along {axis}",
            setting=setting,
            frames=lambda direction=direction: wobble_frames(
                monitor, wobbler, state["amplitude"] * direction),
            picture=lambda show, scales, direction=direction, axis=axis: (ray_views.pivot_picture(
                scope, name, wobbler, state["amplitude"] * direction, f"{axis}_rot",
                tuple(float(v) for v in right), show), None),
        ))
    return Alignment(
        mode=mode, selector=selector, settings={setting: f"deflectors.{name}"},
        right={f"deflectors.{name}": tuple(int(v) for v in right)}, misalign_dac=1000,
        step_dac=(10, 100), centring=centring, centring_dac=centring_dac, tests=tests,
    )


def tilt_balance(scope, monitor, state):
    """Return the tilt balance: CLA2 wobbles at X200k in MAG, and CLA1 centres the beam."""
    state["amplitude"] = 2000
    return balance(scope, monitor, state, "TiltBal", "CLA2", "CLA1", 0, 20, 20)


def shift_balance(scope, monitor, state):
    """Return the shift balance: CLA1 wobbles at 30 cm in DIFF, and PLA centres the spot."""
    state["amplitude"] = 70
    return balance(scope, monitor, state, "ShiftBal", "CLA1", "PLA", 4, 6, 1000)


def gun(scope, monitor, state):
    """Return the gun: GUN TILT against the anode wobbler, GUN SHIFT against the spot sizes."""
    right = {f"deflectors.{name}": tuple(int(v) for v in value)
             for name, value in GUN_RIGHT.items()}
    right_console = {name: tuple(value) for name, value in GUN_RIGHT.items()}

    # As gun_alignment.py does, CL3 converges each spot size at X25k. The spot table's CL3 must be
    # read first, because free lens control then holds CL3.
    set_value(monitor, "eos.current_mag_selector_id", 11)
    table_cl3_dac, point_cl3_dac = {}, {}
    for size in (SPOT_5, SPOT_1):
        set_value(monitor, "eos.spot_size", size)
        table_cl3_dac[size] = int(read_value(monitor, "lens.CL3"))
    with contextlib.redirect_stdout(io.StringIO()):
        for size in (SPOT_5, SPOT_1):
            set_value(monitor, "eos.spot_size", size)
            point_cl3_dac[size] = microscope_functions.converge_beam(
                monitor, table_cl3_dac[size], 0.0)
    tilt_cl3_dac = point_cl3_dac[SPOT_1] - TILT_CL3_BELOW_POINT_DAC

    def spot(size, cl3_dac):
        """Return a function that sets the spot size, then CL3 from below."""
        def set_spot():
            set_value(monitor, "eos.spot_size", size)
            set_lens_from_below(monitor, "CL3", cl3_dac, 0.0)
        return set_spot

    def anode_test_frames():
        """Return the anode wobbler's frames at spot size 1, with the beam spread a little."""
        spot(SPOT_1, tilt_cl3_dac)()
        return anode_frames(monitor)

    tests = [
        Test(name="the anode wobbler at spot size 1", setting="GUN TILT (GunA2)",
             frames=anode_test_frames,
             picture=lambda show, scales: ray_views.gun_picture(
                 scope, "anode wobbler", right_console, show, scales),
             centre_at={"eos.spot_size": SPOT_1, "lens.CL3": tilt_cl3_dac}),
        Test(name="spot size 5 (centred) and spot size 1", setting="GUN SHIFT (GunA1)",
             frames=lambda: two_settings_frames(
                 monitor, spot(SPOT_5, point_cl3_dac[SPOT_5]),
                 spot(SPOT_1, point_cl3_dac[SPOT_1]), spot(SPOT_1, point_cl3_dac[SPOT_1])),
             picture=lambda show, scales: ray_views.gun_picture(
                 scope, "spot sizes", right_console, show, scales, point_cl3_dac),
             centre_at={"eos.spot_size": SPOT_5, "lens.CL3": point_cl3_dac[SPOT_5]}),
    ]
    spot(SPOT_1, tilt_cl3_dac)()
    return Alignment(
        mode=0, selector=14,
        settings={"GUN TILT (GunA2)": "deflectors.GunA2", "GUN SHIFT (GunA1)": "deflectors.GunA1"},
        right=right, misalign_dac=500, step_dac=(20, 200), centring="CLA1", centring_dac=40,
        tests=tests,
    )


def condenser_aperture(scope, monitor, state):
    """Return the aperture centring: CL3 through its crossover at X50k, with the 10 um hole."""
    # The operator has aligned the gun. Its beam then passes the 10 um hole.
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    # The aperture's centre is on the axis here (simulated_neoarm.condenser_aperture).
    right = tuple(
        int(round(2048 - offset / HIDDEN["condenser_aperture_m_per_dac"]))
        for offset in HIDDEN["condenser_aperture_offset_m"]
    )
    tests = [Test(
        name=f"CL3 {APERTURE_CL3_STEP_DAC} below and above its value",
        setting="CONDENSER APERTURE",
        frames=lambda: cl3_frames(monitor, APERTURE_CL3_STEP_DAC, APERTURE_CL3_STEP_DAC),
        picture=lambda show, scales: ray_views.aperture_picture(
            scope, APERTURE_CL3_STEP_DAC, right, show, scales),
    )]
    return Alignment(
        mode=0, selector=14, settings={"CONDENSER APERTURE": "apertures.position"},
        right={"apertures.position": right}, misalign_dac=30, step_dac=(2, 20), centring="CLA1",
        centring_dac=20, tests=tests,
        notes=lambda: ["The right aperture is on the column's axis. The",
                       "test ends about 30 units away, on CL3's axis."],
    )


def condenser_stigmator(scope, monitor, state):
    """Return the condenser stigmator: the spot below and above its crossover, at X100k."""
    # The objective stigmator is right, as after an earlier alignment (condenser_stigmator.py).
    scope.deflectors["OLs"] = list(
        np.array(ALIGNED["OLs"]) + np.array(HIDDEN["stigmator_error_dac"]["OLs"])
    )
    right = tuple(
        int(v) for v in np.array(ALIGNED["CLs"]) + np.array(HIDDEN["stigmator_error_dac"]["CLs"])
    )
    below_dac, above_dac = STIGMATOR_CL3_DAC
    tests = [Test(
        name=f"CL3 {below_dac} below and {above_dac} above its value",
        setting="COND STIG (CLs)",
        frames=lambda: cl3_frames(monitor, below_dac, above_dac),
        picture=lambda show, scales: ray_views.stigmator_picture(
            scope, below_dac, right, show, scales),
    )]
    return Alignment(
        mode=0, selector=17, settings={"COND STIG (CLs)": "deflectors.CLs"},
        right={"deflectors.CLs": right}, misalign_dac=1500, step_dac=(50, 500), centring="CLA1",
        centring_dac=20, tests=tests,
    )


# The close view of the CLA2 calibration spans this far each side of the specimen (L). The value is
# a choice: 0.003 L is about 2 mm.
CLOSE_VIEW_L = 0.003
# The SightX's pixel at binning 4 (m): 12 cm over 1916 pixels, four to a pixel.
SIGHTX_PIXEL_M = 0.12 / 1916 * 4


def tilt_at_specimen(scope):
    """Return the tilt (x, y) of the simulated beam's central ray at the specimen, in rad.

    A slope here is in metres per L, so the angle is the slope over L (m).
    """
    column, source_z, source_mean, _ = whole_column(
        dict(scope.physical_setting().console), scope.beam_voltage_v())
    above = [part for part in column if float(part.z) < SPECIMEN_Z] + [Plane(z=SPECIMEN_Z)]
    x, y, dx, dy = source_mean
    out = run_to_end(Ray(x=x, y=y, dx=dx, dy=dy, z=source_z, pathlength=0.0,
                         voltage=scope.beam_voltage_v()), above)
    return np.array([float(out.dx), float(out.dy)]) / DRAWING["Screen"]


# cla2_tilt_per_dac sets CLA2 this far each way. The tilt is in proportion to CLA2, so any step
# well above rounding gives the same answer. whole_column builds the column from the console's
# values in NumPy, which JAX cannot follow. So this answer key takes the difference of two rays.
TRUTH_STEP_DAC = 1000


def cla2_tilt_per_dac(scope):
    """Return the simulated column's tilt (x, y) at the specimen, in rad per unit of CLA2 (x, y)."""
    rest = np.array(scope.deflectors["CLA2"])
    columns = []
    try:
        for direction in (X, Y):
            scope.deflectors["CLA2"] = list(rest + TRUTH_STEP_DAC * direction)
            plus = tilt_at_specimen(scope)
            scope.deflectors["CLA2"] = list(rest - TRUTH_STEP_DAC * direction)
            minus = tilt_at_specimen(scope)
            columns.append((plus - minus) / (2 * TRUTH_STEP_DAC))
    finally:
        scope.deflectors["CLA2"] = list(rest)
    return np.array(columns).T


# The beam drawn in the CLA2 calibration's view: this many rays across the hole along x.
FAN_RAYS = 9


def beam_fan(scope, cla2):
    """Return the simulated column at CLA2 ``cla2``, a fan of the rays the aperture passes, and
    the beam's middle ray. The fan runs across the hole along x.
    """
    rest = list(scope.deflectors["CLA2"])
    scope.deflectors["CLA2"] = list(cla2)
    column, source_z, source_mean, covariance = whole_column(
        dict(scope.physical_setting().console), scope.beam_voltage_v())
    scope.deflectors["CLA2"] = rest
    x, y, dx, dy = source_mean
    voltage = scope.beam_voltage_v()
    # whole_column draws a cone of rms width 2 hole radii at the aperture, so the hole's edge lies
    # at half that cone's rms slope.
    edge = np.sqrt(covariance[2, 2]) / 2
    fan = Ray(x=jnp.full(FAN_RAYS, x), y=jnp.full(FAN_RAYS, y),
              dx=jnp.asarray(dx + np.linspace(-edge, edge, FAN_RAYS)), dy=jnp.full(FAN_RAYS, dy),
              z=jnp.full(FAN_RAYS, source_z), pathlength=jnp.zeros(FAN_RAYS),
              voltage=jnp.full(FAN_RAYS, voltage))
    middle = Ray(x=jnp.array([x]), y=jnp.array([y]), dx=jnp.array([dx]), dy=jnp.array([dy]),
                 z=jnp.full(1, source_z), pathlength=jnp.zeros(1), voltage=jnp.full(1, voltage))
    return column, fan, middle


def cla2_tilt_picture(start, now):
    """Return a PNG of the beam at CLA2's start value (grey) and now (green and black).

    ``start`` and ``now`` come from beam_fan. Left: the middle ray at the specimen, with the tilt
    between the two. Right: the fan from the specimen through the projector lenses to the SightX.
    """
    # Lengths along the axis are in L. The drawing's L is about 0.72 m.
    mm_per_l = DRAWING["Screen"] * 1e3
    at_specimen, on_sightx = [], []
    for column, _, middle in (start, now):
        above = [part for part in column if float(part.z) < SPECIMEN_Z] + [Plane(z=SPECIMEN_Z)]
        ray = run_to_end(middle, above)
        at_specimen.append(np.array([float(ray.dx[0]), float(ray.dy[0])]))
        ray = run_to_end(middle, column)
        on_sightx.append(np.array([float(ray.x[0]), float(ray.y[0])]))
    # A slope is in m per L, so per mm_per_l it is in rad.
    tilt_mrad = np.hypot(*(at_specimen[1] - at_specimen[0])) / mm_per_l * 1e6
    on_sightx_px = np.hypot(*(on_sightx[1] - on_sightx[0])) / SIGHTX_PIXEL_M
    figure = Figure(figsize=(7, 5), dpi=80)
    FigureCanvasAgg(figure)
    close, below = figure.subplots(1, 2)
    # The close view stretches angles about 2000 times, so it shows the middle ray alone. The right
    # panel shows the whole fan through the projector.
    for (column, fan, middle), colour in ((start, "0.6"), (now, "black")):
        solid = legacy_beam_plot_params(ray_color=colour, ray_alpha=1.0, ray_lw=2.0,
                                        label_fontsize=9)
        plot_model(column, rays=middle, ax=close, ray_coordinate="x_rot",
                   component_labels=[""] * len(column), plot_params=solid)
        fill = "0.6" if colour == "0.6" else "#43C78E"
        plot_model(column, rays=fan, ax=below, ray_coordinate="x_rot",
                   component_labels=[""] * len(column),
                   plot_params=legacy_beam_plot_params(fill_color=fill, label_fontsize=9))
    middle_paths = [trace_ray_paths(column, middle, ray_coordinate="x_rot")
                    for column, _, middle in (start, now)]
    edges = [SPECIMEN_Z - CLOSE_VIEW_L, SPECIMEN_Z + CLOSE_VIEW_L]
    half_width = 1.5 * max(np.abs(np.interp(edges, np.ravel(z), np.ravel(x))).max()
                           for z, x in middle_paths)
    close.set_xlim(-half_width, half_width)
    close.set_ylim(SPECIMEN_Z + CLOSE_VIEW_L, SPECIMEN_Z - CLOSE_VIEW_L)
    close.set_yticks([SPECIMEN_Z], ["specimen"])
    close.xaxis.set_major_formatter(lambda x, _: f"{x * 1e6:g}")
    close.set_xlabel("across the axis (um)")
    close.set_title(
        f"{2 * CLOSE_VIEW_L * mm_per_l:.0f} mm about the specimen\ntilt {tilt_mrad:.2f} mrad",
        fontsize=10,
    )
    lenses = {"objective": TRUTH["objective"]["z"],
              **{name: TRUTH["projector"][name]["z"] for name in ("IL1", "IL2", "IL3", "PL1")},
              "SightX": 1.0}
    below.set_ylim(1.02, SPECIMEN_Z - CLOSE_VIEW_L)
    below.set_yticks(list(lenses.values()), list(lenses))
    below.xaxis.set_major_formatter(lambda x, _: f"{x * 1e3:g}")
    below.set_xlabel("across the axis (mm)")
    below.set_title(f"to the SightX\nthe spot moves {on_sightx_px:.1f} px", fontsize=10)
    figure.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.12, wspace=0.5)
    png = io.BytesIO()
    figure.savefig(png, format="png")
    return png.getvalue()


def cla2_calibration(scope, monitor, state):
    """Return the CLA2 calibration: a still view of a gold film's rings at 80 cm in DIFF."""
    # The operator has aligned the gun, done the condenser stigmator and the tilt balance, and put a
    # gold film in. The rings need more rays for a smooth profile, as in record_rulers.py. find_beam
    # takes the rings for beam, so the console does not centre the pattern.
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    scope.deflectors["CLs"] = list(
        np.array(ALIGNED["CLs"]) + np.array(HIDDEN["stigmator_error_dac"]["CLs"]))
    right_tiltbal = np.array(ALIGNED["TiltBal"]) + np.array(HIDDEN["pivot_error_dac"]["TiltBal"])
    scope.deflectors["TiltBal"] = list(right_tiltbal)
    scope.specimen = GOLD_FILM
    scope.ray_sample_power = 20
    set_value(monitor, "eos.function_mode", 4)
    set_value(monitor, "eos.current_mag_selector_id", 10)
    # The operator's parallel beam, and the diffraction focus that makes the rings sharp.
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") + PARALLEL_CL3_DAC, 0.0)
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)
    # The true tilt per unit does not depend on CLA2's value, so the console computes it once.
    sizes = np.hypot(*cla2_tilt_per_dac(scope))
    start = beam_fan(scope, scope.deflectors["CLA2"])
    tests = [Test(
        name="the SightX", setting="BEAM TILT (CLA2)",
        frames=lambda: [jemwrap.control.take_frame(monitor)],
        picture=lambda show, scales: (
            cla2_tilt_picture(start, beam_fan(scope, scope.deflectors["CLA2"])), None),
    )]

    def notes():
        return [f"the 111 ring lies {microscope_functions.GOLD_111_MRAD:.2f} mrad out"]

    def answer():
        return [f"1 unit of CLA2 x: {sizes[0] * 1e6:.3f} urad",
                f"1 unit of CLA2 y: {sizes[1] * 1e6:.3f} urad"]

    return Alignment(
        mode=4, selector=10, settings={"BEAM TILT (CLA2)": "deflectors.CLA2"}, right={},
        misalign_dac=0, step_dac=(100, 1000), centring="PLA", centring_dac=1000, tests=tests,
        notes=notes, answer=answer, centres_beam=False, log_screen=True, rays_beside=True,
    )


ALIGNMENTS = {
    "tilt balance": tilt_balance,
    "shift balance": shift_balance,
    "gun": gun,
    "condenser aperture": condenser_aperture,
    "condenser stigmator": condenser_stigmator,
    "cla2 calibration": cla2_calibration,
}


def looping_picture(frames):
    """Return a GIF that loops through ``frames``, each over the fading trail before it."""
    frames = [np.asarray(frame, float) for frame in frames]
    # The trail runs round the cycle twice, so that the first frame has the trail of the last.
    picture, shown = frames[-1], []
    for frame in frames + frames:
        picture = np.maximum(frame, TRAIL * picture)
        shown.append(picture)
    shown = shown[len(frames):]
    brightest = max(frame.max() for frame in shown)
    darkest = min(frame.min() for frame in shown)
    pictures = [
        Image.fromarray(np.uint8(255 * (frame - darkest) / max(brightest - darkest, 1.0)))
        for frame in shown
    ]
    gif = io.BytesIO()
    pictures[0].save(gif, format="GIF", save_all=True, append_images=pictures[1:],
                     duration=FRAME_MS, loop=0)
    return gif.getvalue()


def open_console(script, name, condenser_hole=1):
    """Open the console for the alignment ``name`` (a key of ALIGNMENTS) and return its widget.

    ``script`` runs on Automate. ``condenser_hole`` is the condenser aperture hole (1 to 4).
    """
    scope = install_simulated_neoarm(condenser_hole=condenser_hole)
    from PyJEM import TEM3, detector, sightx

    monitor = MicroscopeMonitor(
        adapter=PyJEMAdapter(
            connect=False, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
        ),
        rate_hz=1000.0,
    )
    state = dict(test=0, show_answer=False, scales={})
    alignment = ALIGNMENTS[name](scope, monitor, state)
    rng = np.random.default_rng()
    printed = ipywidgets.Output()

    def test():
        return alignment.tests[state["test"]]

    def read(setting):
        """Return a setting's values (x, y) as plain integers."""
        return np.array([int(v) for v in read_value(monitor, setting)])

    def centre_beam_again():
        """Bring the beam to the middle of the SightX with CLA1 or PLA, and find it when lost."""
        if not alignment.centres_beam:
            return
        before = {key: read_value(monitor, key) for key in test().centre_at}

        def set_each(values):
            """Set each value, a lens from below, as the scripts do."""
            for key, value in values.items():
                if key.startswith("lens."):
                    set_lens_from_below(monitor, key.removeprefix("lens."), value, 0.0)
                else:
                    set_value(monitor, key, value)

        with contextlib.redirect_stdout(io.StringIO()):
            set_each(test().centre_at)
            frame = jemwrap.control.take_frame(monitor)
            if np.isnan(microscope_functions.find_beam(frame)[0]):
                microscope_functions.find_lost_beam(
                    monitor, alignment.centring, 10 * alignment.centring_dac, 6, 0.0)
            microscope_functions.centre_beam(
                monitor, alignment.centring, alignment.centring_dac, 0.0)
            set_each(before)

    def values_lines():
        """Return the lines of values beside the SightX."""
        shown = int(read_value(monitor, "eos.mag"))
        setting = f"X{shown // 1000}k" if alignment.mode == 0 else f"{shown} cm"
        lines = [f"SightX at {setting}", f"test: {test().name}", ""]
        for label, setting in alignment.settings.items():
            lines.append(f"{label:20s} {tuple(int(v) for v in read(setting))}")
        centring = f"deflectors.{alignment.centring}"
        lines += [
            f"{alignment.centring:20s} {tuple(int(v) for v in read(centring))}",
            f"{'selector':20s} {int(read_value(monitor, 'eos.current_mag_selector_id'))}",
            f"{'spot size':20s} {int(read_value(monitor, 'eos.spot_size')) + 1}",
            f"{'CL3':20s} {int(read_value(monitor, 'lens.CL3'))}",
        ]
        if "amplitude" in state:
            lines.append(f"{'wobble':20s} +-{state['amplitude']}")
        if alignment.notes:
            lines += ["", *alignment.notes()]
        if state["show_answer"] and alignment.answer:
            lines += ["", *alignment.answer()]
        elif state["show_answer"]:
            lines.append("")
            for label, setting in alignment.settings.items():
                right = np.array(alignment.right[setting])
                lines += [f"right {label}: {tuple(int(v) for v in right)}",
                          f"  off by {tuple(int(v) for v in read(setting) - right)}"]
        return "\n".join(lines)

    # The operator's preparation: the guide's magnification or camera length, beam centred.
    set_value(monitor, "eos.function_mode", alignment.mode)
    set_value(monitor, "eos.current_mag_selector_id", alignment.selector)
    centre_beam_again()
    # Plain HTML pictures, which every browser animates. An ipywidgets.Image may show only the
    # GIF's first frame.
    screen = ipywidgets.HTML()
    values = ipywidgets.HTML()
    rays = ipywidgets.HTML()

    def show_rays():
        """Draw the test's two sides through the simulated column. Its scales stay fixed."""
        key = (state["test"], state.get("amplitude"))
        png, scales = test().picture(state["show_answer"], state["scales"].get(key))
        state["scales"][key] = scales
        encoded = base64.b64encode(png).decode()
        width = 560 if alignment.rays_beside else 800
        rays.value = f'<img src="data:image/png;base64,{encoded}" width="{width}">'

    def show():
        """Run the test once and send its frames to the screen as a looping picture."""
        with contextlib.redirect_stdout(io.StringIO()):
            frames = test().frames()
        if alignment.log_screen:
            frames = [np.log1p(np.asarray(frame, float)) for frame in frames]
        encoded = base64.b64encode(looping_picture(frames)).decode()
        screen.value = f'<img src="data:image/gif;base64,{encoded}" width="479">'
        values.value = f"<pre>{values_lines()}</pre>"
        show_rays()

    def change_setting(setting, direction, units):
        """Change ``setting`` (a jemwrap name) by ``units`` along ``direction`` (X or Y)."""
        set_value(monitor, setting, tuple(int(v) for v in read(setting) + units * direction))

    def change_selector(step):
        """Go one magnification or camera length up (+1) or down (-1)."""
        now = int(read_value(monitor, "eos.current_mag_selector_id"))
        set_value(monitor, "eos.current_mag_selector_id",
                  int(np.clip(now + step, *SELECTOR_RANGE[alignment.mode])))

    def choose_test(index):
        state["test"] = index % len(alignment.tests)

    def misalign():
        """Put each setting off by an amount you cannot see, then centre the beam again."""
        for setting, right in alignment.right.items():
            off = rng.integers(-alignment.misalign_dac, alignment.misalign_dac + 1, size=2)
            set_value(monitor, setting, tuple(int(v) for v in np.array(right) + off))
        centre_beam_again()

    def show_still(frame, lines):
        """Show one SightX frame on the screen, with the script's last ``lines`` beside it."""
        if alignment.log_screen:
            frame = np.log1p(frame)
        scaled = np.uint8(255 * (frame - frame.min()) / max(float(frame.max() - frame.min()), 1.0))
        png = io.BytesIO()
        Image.fromarray(scaled).save(png, format="PNG")
        encoded = base64.b64encode(png.getvalue()).decode()
        screen.value = f'<img src="data:image/png;base64,{encoded}" width="479">'
        values.value = "<pre>" + "\n".join(line[:70] for line in lines[-AUTOMATE_LINES:]) + "</pre>"

    def automate():
        """Run the alignment script from here and show each frame it takes, with its last lines."""
        take_frame = jemwrap.control.take_frame
        lines = io.StringIO()

        def take_frame_and_show(script_monitor):
            frame = take_frame(script_monitor)
            show_still(frame.astype(float), lines.getvalue().splitlines())
            show_rays()
            time.sleep(AUTOMATE_PAUSE_S)
            return frame

        # The script's own import of take_frame, and that of microscope_functions, find this one
        # while the script runs. It adds no call to the microscope.
        jemwrap.control.take_frame = microscope_functions.take_frame = take_frame_and_show
        # At the microscope a script starts with CL3 under the console's control. The tests hold
        # CL3 under free lens control, so the console lets go of it first. The spot table then
        # sets CL3 again, and the gun script can read the table's values.
        scope.flc_switch["CL3"] = 0
        try:
            namespace = {"__file__": str(script), "__name__": "__main__"}
            with contextlib.redirect_stdout(lines):
                exec(compile(Path(script).read_text(), str(script), "exec"), namespace)
        finally:
            jemwrap.control.take_frame = microscope_functions.take_frame = take_frame
            with printed:
                printed.clear_output()
                for line in lines.getvalue().splitlines():
                    if " now " in line or " under " in line or "still" in line or " tilts " in line:
                        print(line)

    def scale_wobble(factor):
        """Make the wobble ``factor`` times larger, within the DAC range 0 to 65535."""
        rest = read(f"deflectors.{state['wobbler']}")
        largest = int(min(rest.min(), 65535 - rest.max()))
        state["amplitude"] = int(np.clip(state["amplitude"] * factor, 1, largest))

    def toggle_answer():
        state["show_answer"] = not state["show_answer"]

    def button(label, action):
        """Return a button that does ``action`` and then runs the test again."""
        widget = ipywidgets.Button(description=label, layout=ipywidgets.Layout(width="auto"))

        def press(_):
            action()
            show()

        widget.on_click(press)
        return widget

    def steps(setting, axis, direction):
        """Return four buttons that change ``setting`` along one axis, by small and large steps."""
        small, large = alignment.step_dac
        return [button(f"{axis} {units:+d}",
                       lambda units=units: change_setting(setting, direction, units))
                for units in (-large, -small, small, large)]

    # The arrow keys, while the mouse is over the picture: the test's setting, or with Shift the
    # centring deflector. T changes the test, + and - the magnification or camera length.
    arrows = {"ArrowLeft": (X, -1), "ArrowRight": (X, 1), "ArrowDown": (Y, -1),
              "ArrowUp": (Y, 1)}

    def on_key(event):
        """Act on one key press over the picture, then run the test again."""
        key = event.get("key", "")
        size = alignment.step_dac[1] if event.get("ctrlKey") else alignment.step_dac[0]
        if key in arrows:
            direction, sign = arrows[key]
            setting = (f"deflectors.{alignment.centring}" if event.get("shiftKey")
                    else alignment.settings[test().setting])
            change_setting(setting, direction, sign * size)
        elif key.lower() == "t":
            choose_test(state["test"] + 1)
        elif key in ("+", "="):
            change_selector(1)
        elif key == "-":
            change_selector(-1)
        else:
            return
        show()

    keys = Event(source=screen, watched_events=["keydown"], prevent_default_action=True)
    keys.on_dom_event(on_key)

    centring_name = {"CLA1": "BEAM SHIFT (CLA1)", "PLA": "DIFFRACTION SHIFT (PLA)"}
    rows = []
    for label, setting in list(alignment.settings.items()) + [
        (centring_name[alignment.centring], f"deflectors.{alignment.centring}")
    ]:
        rows += [(f"{label} x", steps(setting, "x", X)), (f"{label} y", steps(setting, "y", Y))]
    if alignment.centres_beam:
        rows.append(("", [button("centre the beam", centre_beam_again)]))
    rows.append(("test", [button(each.name, lambda index=index: choose_test(index))
                          for index, each in enumerate(alignment.tests)]))
    if "amplitude" in state:
        rows.append(("wobble", [button("wobble smaller", lambda: scale_wobble(0.5)),
                                button("wobble larger", lambda: scale_wobble(2.0))]))
    setting_word = "magnification" if alignment.mode == 0 else "camera length"
    rows.append((setting_word, [button(f"{setting_word} -", lambda: change_selector(-1)),
                                button(f"{setting_word} +", lambda: change_selector(1))]))
    misalign_buttons = [button("Misalign", misalign)] if alignment.right else []
    rows.append(("", [*misalign_buttons, button("Automate", automate),
                      button("show the answer", toggle_answer)]))
    label_width = ipywidgets.Layout(width="220px")
    controls = ipywidgets.VBox(
        [ipywidgets.HBox([ipywidgets.Label(label, layout=label_width), *row])
         for label, row in rows]
        + [printed]
    )
    show()
    if alignment.rays_beside:
        box = ipywidgets.VBox([ipywidgets.HBox([screen, values, rays]), controls])
    else:
        box = ipywidgets.VBox([ipywidgets.HBox([screen, values]), controls, rays])
    # The box keeps the key handler, so that Python does not delete it.
    box.key_events = keys
    return box
