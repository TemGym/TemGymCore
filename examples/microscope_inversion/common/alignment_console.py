"""A console for practising an alignment by hand on the simulated NEOARM, with keys and buttons.

Each alignment notebook opens it with one of the alignments at the bottom of this file. After each
change the console runs the alignment's test once: a wobble, the anode wobbler, a change of spot
size, or CL3 through its crossover. It sends the frames as a looping picture, which the notebook
plays by itself, with a faint trail as on a phosphor screen. Under the controls TemGym draws the
test's two sides through the column (ray_views.py). "Misalign" puts the settings off by amounts
you cannot see. "Run the script" runs the alignment's script from where you are. "Check" says
whether the alignment holds.
"""

import asyncio
import base64
import contextlib
import dataclasses
import io
import json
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
from microscope_functions import X, Y, set_lens_from_below
from simulated_neoarm import (
    ALIGNED,
    CROSS_GRATING,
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
from temgym_core.components import Plane, Rotator, Scanner
from temgym_core.plotting import legacy_beam_plot_params, plot_model, trace_ray_paths
from temgym_core.pyjem_simulator.microscope import DIFF_FOCUS_DAC_PER_STEP
from temgym_core.ray import Ray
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
# After a key press the console draws the rays and the values at once. It runs the test for the
# SightX frames when no key has come for this long. The value is a choice.
FRAMES_AFTER_S = 0.25
# The script's last printed lines that the screen shows beside each frame.
AUTOMATE_LINES = 14
# The selectors that + and - can reach: in MAG (0) X8000 to X500k, in DIFF (4) 8 cm to 2 m.
SELECTOR_RANGE = {0: (6, 24), 4: (0, 14)}
# PyJEM counts the spot sizes from 0. The guide's spot size 1 is 0, and its spot size 5 is 4.
SPOT_1, SPOT_5 = 0, 4
# CLA1 looks for a beam that leaves the SightX while CL3 converges it. These are its step (DAC)
# and its number of rings at X25k and X50k, as in gun_alignment.py and tilt_balance.py.
LOST_BEAM_AT_X25K = (400, 6)
LOST_BEAM_AT_X50K = (50, 6)
# One notch of the mouse wheel changes CL3 by the first value, and by the second with Ctrl. The
# scripts converge CL3 in steps of 250, so the small step is a choice well below that.
CL3_WHEEL_DAC = (10, 100)
# A browser reports one notch of a mouse wheel as about 100 px (Chrome, Firefox in pixel mode) or
# 3 lines.
WHEEL_NOTCH_PX = 100
# The condenser stigmator's test takes CL3 this far below and above its value, as the script does.
STIGMATOR_CL3_DAC = (500, 300)
# The gun tilt's test sets CL3 this far below the value where the spot-1 beam is smallest, as
# gun_alignment.py does.
TILT_CL3_BELOW_POINT_DAC = 600


@dataclasses.dataclass
class Test:
    """One test that the console repeats after each change, such as the Tilt X wobbler.

    ``frames()`` gives the SightX frames of one cycle. ``picture(show_answer, kept)`` gives the ray
    view and what to keep for its next call: its scales, or its drawing that stays. The arrow keys
    change ``setting``. ``centre_at`` holds values set while centring.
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
    ``buttons()`` gives the alignment's own buttons, each a label and an action. With ``stem`` True
    the microscope is in STEM mode, so the console sets no function mode and no selector.
    ``screen_mark()`` gives a place (row, column) of the frame that the screen marks with a cross.
    ``after_automate()`` runs after the script that Automate starts. ``scripts`` maps a button's
    label to a further script, which the button runs as Automate runs its own.
    ``cl3_wheel_dac`` holds a small and a large change of CL3. The mouse wheel over the picture
    changes CL3 by the small change per notch, and by the large change with Ctrl.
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
    buttons: Callable = None
    stem: bool = False
    screen_mark: Callable = None
    after_automate: Callable = None
    cl3_wheel_dac: tuple = None
    scripts: dict = dataclasses.field(default_factory=dict)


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


# The aperture console expands the beam this far each side of the crossover. With the 100 um hole
# at X50k the expanded beam then fits the SightX on the simulated NEOARM. The value is a choice.
CROSSOVER_SPREAD_DAC = 1000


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
            picture=lambda show, background, direction=direction, axis=axis: (
                ray_views.pivot_picture(
                    scope, name, wobbler, state["amplitude"] * direction, f"{axis}_rot",
                    tuple(float(v) for v in right), show, background)),
        ))
    return Alignment(
        mode=mode, selector=selector, settings={setting: f"deflectors.{name}"},
        right={f"deflectors.{name}": tuple(int(v) for v in right)}, misalign_dac=1000,
        step_dac=(10, 100), centring=centring, centring_dac=centring_dac, tests=tests,
        rays_beside=True,
    )


def tilt_balance(scope, monitor, state):
    """Return the tilt balance: CLA2 wobbles at X200k in MAG, and CLA1 centres the beam.

    As in alignment.ipynb before this step, the gun, the aperture and both stigmators are right.
    As in tilt_balance.py, CL3 converges the beam at X50k and the magnification goes up to X200k.
    """
    state["amplitude"] = 2000
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    set_value(monitor, "apertures.position", right_aperture_position())
    for name in ("CLs", "OLs"):
        right = np.array(ALIGNED[name]) + np.array(HIDDEN["stigmator_error_dac"][name])
        set_value(monitor, f"deflectors.{name}", tuple(int(v) for v in right))
    set_value(monitor, "eos.function_mode", 0)
    set_value(monitor, "eos.current_mag_selector_id", 14)
    table_cl3_dac = int(read_value(monitor, "lens.CL3"))

    def centre_with_cla1():
        if np.isnan(microscope_functions.find_beam(jemwrap.control.take_frame(monitor))[0]):
            microscope_functions.find_lost_beam(
                monitor, "CLA1", 50, 6, 0.0, microscope_functions.CENTRING_TRIAL_DAC)
        microscope_functions.centre_beam(
            monitor, "CLA1", microscope_functions.CENTRING_TRIAL_DAC, 0.0)

    with contextlib.redirect_stdout(io.StringIO()):
        microscope_functions.converge_beam(monitor, table_cl3_dac, 0.0, *LOST_BEAM_AT_X50K)
        centre_with_cla1()
        for selector in range(15, 21):
            set_value(monitor, "eos.current_mag_selector_id", selector)
            centre_with_cla1()
    alignment = balance(scope, monitor, state, "TiltBal", "CLA2", "CLA1", 0, 20, 20)

    return dataclasses.replace(alignment, cl3_wheel_dac=CL3_WHEEL_DAC)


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
                monitor, table_cl3_dac[size], 0.0, *LOST_BEAM_AT_X25K)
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
             picture=lambda show, kept: ray_views.gun_picture(
                 scope, "anode wobbler", right_console, show, kept),
             centre_at={"eos.spot_size": SPOT_1, "lens.CL3": tilt_cl3_dac}),
        Test(name="spot size 5 (centred) and spot size 1", setting="GUN SHIFT (GunA1)",
             frames=lambda: two_settings_frames(
                 monitor, spot(SPOT_5, point_cl3_dac[SPOT_5]),
                 spot(SPOT_1, point_cl3_dac[SPOT_1]), spot(SPOT_1, point_cl3_dac[SPOT_1])),
             picture=lambda show, kept: ray_views.gun_picture(
                 scope, "spot sizes", right_console, show, kept, point_cl3_dac),
             centre_at={"eos.spot_size": SPOT_5, "lens.CL3": point_cl3_dac[SPOT_5]}),
    ]
    spot(SPOT_1, tilt_cl3_dac)()
    return Alignment(
        mode=0, selector=14,
        settings={"GUN TILT (GunA2)": "deflectors.GunA2", "GUN SHIFT (GunA1)": "deflectors.GunA1"},
        right=right, misalign_dac=500, step_dac=(20, 200), centring="CLA1", centring_dac=40,
        tests=tests,
    )


def right_aperture_position():
    """Return the Apt3 position (x, y) that puts the aperture's centre on the column's axis."""
    # The aperture's centre is on the axis here (simulated_neoarm.condenser_aperture).
    return tuple(
        int(round(2048 - offset / HIDDEN["condenser_aperture_m_per_dac"]))
        for offset in HIDDEN["condenser_aperture_offset_m"]
    )


def condenser_aperture(scope, monitor, state):
    """Return the aperture centring: CL3 through its crossover at X50k, with the 100 um hole."""
    # The operator has aligned the gun, as before the aperture in alignment.ipynb.
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    right = right_aperture_position()
    tests = [Test(
        name=f"CL3 {CROSSOVER_SPREAD_DAC} below and above its value",
        setting="CONDENSER APERTURE",
        frames=lambda: cl3_frames(monitor, CROSSOVER_SPREAD_DAC, CROSSOVER_SPREAD_DAC),
        picture=lambda show, kept: ray_views.aperture_picture(
            scope, CROSSOVER_SPREAD_DAC, right, show, kept),
    )]
    return Alignment(
        mode=0, selector=14, settings={"CONDENSER APERTURE": "apertures.position"},
        right={"apertures.position": right}, misalign_dac=150, step_dac=(10, 50),
        centring="CLA1", centring_dac=20, tests=tests, cl3_wheel_dac=CL3_WHEEL_DAC,
        notes=lambda: ["The right aperture is on the column's axis. The",
                       "script ends about 40 units away, on CL3's axis."],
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
        picture=lambda show, kept: ray_views.stigmator_picture(
            scope, below_dac, right, show, kept),
    )]
    return Alignment(
        mode=0, selector=17, settings={"COND STIG (CLs)": "deflectors.CLs"},
        right={"deflectors.CLs": right}, misalign_dac=1500, step_dac=(50, 500), centring="CLA1",
        centring_dac=20, tests=tests, cl3_wheel_dac=CL3_WHEEL_DAC,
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
    ray = central_ray_at(scope, SPECIMEN_Z)
    return np.array([float(ray.dx[0]), float(ray.dy[0])]) / DRAWING["Screen"]


# cla2_tilt_per_dac sets CLA2 this far each way. The tilt is in proportion to CLA2, so any step
# well above rounding gives the same answer. whole_column builds the column from the console's
# values in NumPy, which JAX cannot follow. So this answer key takes the difference of two rays.
TRUTH_STEP_DAC = 1000


def change_per_dac(scope, deflector, measure):
    """Return how much ``measure(scope)`` (x, y) changes per unit of ``deflector`` (x, y).

    For example, ``change_per_dac(scope, "CLA2", tilt_at_specimen)`` is the tilt in rad per unit.
    """
    rest = np.array(scope.deflectors[deflector])
    columns = []
    try:
        for direction in (X, Y):
            scope.deflectors[deflector] = list(rest + TRUTH_STEP_DAC * direction)
            plus = measure(scope)
            scope.deflectors[deflector] = list(rest - TRUTH_STEP_DAC * direction)
            minus = measure(scope)
            columns.append((plus - minus) / (2 * TRUTH_STEP_DAC))
    finally:
        scope.deflectors[deflector] = list(rest)
    return np.array(columns).T


def cla2_tilt_per_dac(scope):
    """Return the simulated column's tilt (x, y) at the specimen, in rad per unit of CLA2 (x, y)."""
    return change_per_dac(scope, "CLA2", tilt_at_specimen)


def beam_on_sightx(scope):
    """Return the place (x, y) of the simulated beam's central ray on the SightX, in m."""
    ray = central_ray_at(scope)
    return np.array([float(ray.x[0]), float(ray.y[0])])


def pla_per_cla2(scope):
    """Return the simulated column's PLA units (x, y) that hold the beam still per CLA2 unit."""
    pla = change_per_dac(scope, "PLA", beam_on_sightx)
    cla2 = change_per_dac(scope, "CLA2", beam_on_sightx)
    return -np.linalg.inv(pla) @ cla2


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


def column_and_middle_ray(scope, deflectors):
    """Return the simulated column with ``deflectors`` ({"CLA2": (x, y)}, say) and its middle ray.

    The simulated NEOARM keeps its own deflector values.
    """
    rest = {name: list(scope.deflectors[name]) for name in deflectors}
    scope.deflectors.update({name: list(value) for name, value in deflectors.items()})
    try:
        column, source_z, source_mean, _ = whole_column(
            dict(scope.physical_setting(stem=True).console), scope.beam_voltage_v())
    finally:
        scope.deflectors.update(rest)
    x, y, dx, dy = source_mean
    middle = Ray(x=jnp.array([x]), y=jnp.array([y]), dx=jnp.array([dx]), dy=jnp.array([dy]),
                 z=jnp.full(1, source_z), pathlength=jnp.zeros(1),
                 voltage=jnp.full(1, scope.beam_voltage_v()))
    return column, middle


# The CLA2 to PLA picture spans this far each side of the axis below the specimen (m), at every
# press. It is 24 SightX pixels of 0.25 mm. The middle of the simulated SightX lies 1.8 mm off the
# axis, so a tilt of about 15 px stays in view. The value is a choice.
PLA_VIEW_HALF_WIDTH_M = 6e-3
# The same about the specimen (m). A tilt of 10 mrad over CLOSE_VIEW_L (2 mm) is 20 um. The value
# is a choice.
SPECIMEN_VIEW_HALF_WIDTH_M = 25e-6


def central_ray_at(scope, plane_z=None):
    """Return the simulated beam's central ray at the plane ``plane_z`` (L), or at the column's end.

    The deflectors and lenses are as they are now.
    """
    column, middle = column_and_middle_ray(scope, {})
    if plane_z is not None:
        column = [part for part in column if float(part.z) < plane_z] + [Plane(z=plane_z)]
    return run_to_end(middle, column)


def pla_centring_picture(scope):
    """Return a PNG of the beam's central ray now, about the specimen and down to the SightX.

    A cross marks the middle of the SightX. A centred beam ends on it.
    """
    column, middle = column_and_middle_ray(scope, {})
    # The last parts of the column take the ray into the SightX's own frame. The drawing leaves
    # them out, so that the ray ends at its place on the screen, and the cross marks the middle.
    drawn = [part for part in column if not isinstance(part, (Scanner, Rotator))]
    on_sightx = run_to_end(middle, column)
    from_middle_px = np.hypot(float(on_sightx.x[0]), float(on_sightx.y[0])) / SIGHTX_PIXEL_M
    above = [part for part in column if float(part.z) < SPECIMEN_Z] + [Plane(z=SPECIMEN_Z)]
    at_specimen = run_to_end(middle, above)
    # A slope is in m per L, so the slope over L (m) is the angle in rad.
    tilt_rad = np.hypot(float(at_specimen.dx[0]), float(at_specimen.dy[0])) / DRAWING["Screen"]
    tilt_mrad = tilt_rad * 1e3
    figure = Figure(figsize=(7, 7), dpi=80)
    FigureCanvasAgg(figure)
    above_panels, below_panels = figure.subfigures(2, 1, height_ratios=(1, 2))
    panels = [above_panels.subplots(1, 2), below_panels.subplots(1, 2)]
    above_panels.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.2, wspace=0.12)
    below_panels.subplots_adjust(left=0.2, right=0.97, top=0.92, bottom=0.1, wspace=0.12)
    # IL3, PLA and PL1 lie too close for three labels. PLA lies midway between IL3 and PL1.
    pla_z = 0.5 * (TRUTH["projector"]["IL3"]["z"] + TRUTH["projector"]["PL1"]["z"])
    places = {"specimen": SPECIMEN_Z,
              **{name: TRUTH["projector"][name]["z"] for name in ("IL1", "IL2")},
              "IL3, PLA, PL1": pla_z, "SightX": 1.0}
    # About the specimen the lens outlines would cross the ray. There they are drawn ten times
    # wider than the view, so that they fall outside it.
    rows = (
        (panels[0], SPECIMEN_VIEW_HALF_WIDTH_M, 10.0, 1e6, "um",
         (SPECIMEN_Z + CLOSE_VIEW_L, SPECIMEN_Z - CLOSE_VIEW_L), {"specimen": SPECIMEN_Z}),
        (panels[1], PLA_VIEW_HALF_WIDTH_M, 1 / 1.3, 1e3, "mm", (1.02, SPECIMEN_Z - 0.02), places),
    )
    for row, half_width, lens_width, scale, unit, z_limits, ticks in rows:
        for panel, coordinate in zip(row, ("x", "y")):
            plot_model(drawn, rays=middle, ax=panel, ray_coordinate=coordinate,
                       component_labels=[""] * len(drawn),
                       plot_params=legacy_beam_plot_params(
                           ray_color="black", ray_alpha=1.0, ray_lw=2.0, label_fontsize=9,
                           fixed_xmax=lens_width * half_width))
            panel.set_xlim(-half_width, half_width)
            panel.set_ylim(*z_limits)
            panel.set_yticks(list(ticks.values()), list(ticks) if coordinate == "x" else [])
            panel.xaxis.set_major_formatter(lambda x, _, scale=scale: f"{x * scale:g}")
            panel.set_xlabel(f"across the axis, {coordinate} ({unit})", fontsize=9)
    # The SightX's middle (m, from the column's axis) is where the simulated NEOARM puts it.
    for panel, centre_m in zip(panels[1], HIDDEN["sightx_centre_m"]):
        panel.plot(centre_m, 1.0, "+", color="tab:orange", markersize=16, mew=3, zorder=1000,
                   clip_on=False)
    above_panels.suptitle(f"{2 * CLOSE_VIEW_L * DRAWING['Screen'] * 1e3:.0f} mm about the "
                          f"specimen: the beam's tilt is {tilt_mrad:.2f} mrad", x=0.585, fontsize=9)
    below_panels.suptitle(f"to the SightX: the beam lands {from_middle_px:.1f} px from the middle "
                          "(+)", x=0.585, fontsize=9)
    png = io.BytesIO()
    figure.savefig(png, format="png")
    return png.getvalue()


# The CLA2 to PLA console centres the beam with PLA trial kicks of this size, as the script does.
PLA_TRIAL_DAC = 1000
# calibrate_cla2_to_pla.py saves each calibration in a folder of its own here.
PRECESSION_FOLDER = Path(__file__).resolve().parents[1] / "precession_alignment"
CLA2_TO_PLA_RESULTS = PRECESSION_FOLDER / "output/calibrate_cla2_to_pla"


def cla2_to_pla(scope, monitor, state):
    """Return the CLA2 to PLA calibration: the direct beam in vacuum at 80 cm, centred with PLA.

    Its button sets PLA from the newest calibration that Automate saved, for CLA2 as it is now.
    """
    # The operator has aligned the gun, done the condenser stigmator, and taken the specimen out of
    # the beam. TiltBal keeps the console's value, as in the CLA2 to CLA1 console, because the
    # matrix holds for one TiltBal only.
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    scope.deflectors["CLs"] = list(
        np.array(ALIGNED["CLs"]) + np.array(HIDDEN["stigmator_error_dac"]["CLs"]))
    scope.deflectors["TiltBal"] = list(ALIGNED["TiltBal"])
    scope.specimen = None
    set_value(monitor, "eos.function_mode", 4)
    set_value(monitor, "eos.current_mag_selector_id", 10)
    # The operator's parallel beam, and the diffraction focus that makes the direct beam a spot.
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") + PARALLEL_CL3_DAC, 0.0)
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        microscope_functions.centre_beam(monitor, "PLA", PLA_TRIAL_DAC, 0.0)
    # The true matrix does not depend on CLA2's or PLA's value, so the console computes it once.
    truth = pla_per_cla2(scope)
    state["calibration"] = "no calibration used yet"

    def centre_with_calibration():
        """Set PLA from the newest calibration: centred PLA + matrix @ (CLA2 change)."""
        found = sorted(CLA2_TO_PLA_RESULTS.glob("*/cla2_to_pla.json"))
        if not found:
            state["calibration"] = "no calibration yet: press Automate"
            return
        result = json.loads(found[-1].read_text())
        cla2 = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])
        pla = np.array(result["centred_pla"]) + np.array(result["pla_per_cla2"]) @ (
            cla2 - np.array(result["cla2"]))
        set_value(monitor, "deflectors.PLA", tuple(int(round(v)) for v in pla))
        state["calibration"] = f"PLA from the calibration of {found[-1].parent.name}"

    def frames():
        state["frame"] = jemwrap.control.take_frame(monitor)
        return [state["frame"]]

    def picture(show, scales):
        return pla_centring_picture(scope), None

    tests = [Test(name="the SightX", setting="BEAM TILT (CLA2)", frames=frames, picture=picture)]

    def notes():
        x, y, _ = microscope_functions.find_beam(state["frame"].astype(float))
        return [f"the beam is {np.hypot(x, y):.1f} px from the middle", state["calibration"]]

    def answer():
        return ["PLA units per CLA2 unit", *(f"  {row[0]:+.4f} {row[1]:+.4f}" for row in truth)]

    return Alignment(
        mode=4, selector=10, settings={"BEAM TILT (CLA2)": "deflectors.CLA2"}, right={},
        misalign_dac=0, step_dac=(100, 1000), centring="PLA", centring_dac=1000, tests=tests,
        notes=notes, answer=answer, centres_beam=False, rays_beside=True,
        buttons=lambda: [("centre the beam with the calibration", centre_with_calibration)],
    )


def place_at_specimen(scope):
    """Return the place (x, y) of the simulated beam's central ray at the specimen, in m."""
    ray = central_ray_at(scope, SPECIMEN_Z)
    return np.array([float(ray.x[0]), float(ray.y[0])])


def cla1_per_cla2(scope):
    """Return the simulated column's CLA1 units (x, y) that hold the probe still per CLA2 unit."""
    cla1 = change_per_dac(scope, "CLA1", place_at_specimen)
    cla2 = change_per_dac(scope, "CLA2", place_at_specimen)
    return -np.linalg.inv(cla1) @ cla2


# The top view of the probe spans this far each way on the specimen (m): 150 nm, about 38 ADF1
# pixels. A CLA2 change of 3000 units shifts the simulated probe about 100 nm. A choice.
PROBE_VIEW_HALF_WIDTH_M = 150e-9
# ADF1's pixel on the specimen (m): its 2 um field over 512 pixels.
ADF1_PIXEL_M = 2e-6 / 512
# The view of the SightX spans this many pixels each way from its middle. The probe's pattern is a
# spot of a few pixels, which a view of the whole SightX hides. A choice.
PATTERN_VIEW_HALF_WIDTH_PX = 40


def probe_picture(scope, start, pattern):
    """Return a PNG of the probe's place on the specimen, from above, and of the SightX frame.

    ``start`` holds the deflectors at the start. ``pattern`` is the SightX frame of the probe's
    diffraction pattern. A circle marks the middle of the SightX.
    """
    now_m = place_at_specimen(scope)
    rest = {name: list(scope.deflectors[name]) for name in start}
    scope.deflectors.update({name: list(value) for name, value in start.items()})
    try:
        start_m = place_at_specimen(scope)
    finally:
        scope.deflectors.update(rest)
    off_nm = (now_m - start_m) * 1e9
    figure = Figure(figsize=(9, 4.5), dpi=80)
    FigureCanvasAgg(figure)
    ax, on_sightx = figure.subplots(1, 2)
    ax.plot(0, 0, "+", color="tab:orange", markersize=22, mew=3, label="at the start")
    ax.plot(*off_nm, "o", color="black", markersize=9, label="now")
    half_nm = PROBE_VIEW_HALF_WIDTH_M * 1e9
    ax.set(xlim=(-half_nm, half_nm), ylim=(half_nm, -half_nm), aspect="equal",
           xlabel="x on the specimen (nm)", ylabel="y on the specimen (nm)")
    ax.grid(alpha=0.3)
    # Below the plot, so that the probe's dot never lies under the legend.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, fontsize=8)
    distance_nm = np.hypot(*off_nm)
    ax.set_title(f"the probe is {distance_nm:.1f} nm ({distance_nm * 1e-9 / ADF1_PIXEL_M:.1f} px) "
                 "from its start", fontsize=9)
    half = PATTERN_VIEW_HALF_WIDTH_PX
    row, column = pattern.shape[0] // 2, pattern.shape[1] // 2
    near_middle = pattern[row - half:row + half, column - half:column + half]
    on_sightx.imshow(near_middle, cmap="gray", extent=(-half, half, half, -half))
    on_sightx.plot(0, 0, "o", color="tab:orange", markersize=20, mfc="none", mew=2)
    on_sightx.set(xlabel="x from the middle (SightX px)", ylabel="y from the middle (SightX px)")
    on_sightx.set_title("the diffraction pattern near the middle of the SightX", fontsize=9)
    figure.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.24, wspace=0.3)
    png = io.BytesIO()
    figure.savefig(png, format="png")
    return png.getvalue()


# The blur (rms, px) that finds a hole's middle in the reference image. A hole is about 70 px wide
# on the simulated ADF1 frame, so 15 px smooths out the noise and keeps the hole. A choice.
HOLE_BLUR_PX = 15

# calibrate_cla2_to_cla1.py saves each calibration in a folder of its own here.
CLA2_TO_CLA1_RESULTS = (
    PRECESSION_FOLDER / "output/calibrate_cla2_to_cla1")
# Perturb puts TiltBal up to this far each way from its right value (DAC units). The console's
# TiltBal is (600, -400) away. A choice, checked against the script's MAX_SHIFT_PX.
PERTURB_TILTBAL_DAC = 800


def cla2_to_cla1(scope, monitor, state):
    """Return the CLA2 to CLA1 calibration: ADF1 images of the cross grating in STEM mode.

    The buttons hold the image with the newest matrix, or re-centre it with CLA1 from its shift.
    Perturb changes TiltBal, and so the matrix that Automate must find.
    """
    # The operator has aligned the gun and the condenser stigmator, put the cross grating in and
    # chosen the 10 um aperture (hole 4). TiltBal keeps the console's value. Spot size 5 and CL3
    # focus the probe on the specimen, as in calibrate_cla2_to_cla1.py. Then STEM mode.
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    scope.deflectors["CLs"] = list(
        np.array(ALIGNED["CLs"]) + np.array(HIDDEN["stigmator_error_dac"]["CLs"]))
    scope.deflectors["TiltBal"] = list(ALIGNED["TiltBal"])
    scope.specimen = CROSS_GRATING
    scope.apertures[1]["size"] = 4
    scope.tem_stem = 0
    set_value(monitor, "eos.spot_size", 4)
    set_lens_from_below(monitor, "CL3", scope.table_dac("CL3") - 900, 0.0)
    # DIFF at 80 cm and the diffraction focus, as in the CLA2 to PLA console. In STEM mode the
    # SightX then shows the probe's diffraction pattern.
    set_value(monitor, "eos.function_mode", 4)
    set_value(monitor, "eos.current_mag_selector_id", 10)
    set_lens_from_below(monitor, "IL1", scope.table_dac("IL1") + DIFF_FOCUS_IL1_DAC, 0.0)
    scope.tem_stem = 1
    # The operator centres the diffraction pattern on the SightX with PLA.
    microscope_functions.centre_beam(monitor, "PLA", PLA_TRIAL_DAC, 0.0)
    # The true matrix does not depend on CLA1's or CLA2's value, so the console computes it once
    # for each TiltBal.
    state["truth"] = cla1_per_cla2(scope)

    def take_reference():
        """Take the reference frame, and keep CLA1 and CLA2 now and the place of the screen's mark.

        The mark is the middle of a hole: the darkest point near the frame's middle, once the
        frame is blurred over HOLE_BLUR_PX. A held image keeps that hole under the cross.
        """
        state["start"] = {name: list(scope.deflectors[name]) for name in ("CLA1", "CLA2", "PLA")}
        state["reference"] = state["frame"] = jemwrap.control.take_adf1_frame(monitor)
        reference = state["reference"].astype(float)
        rows, columns = reference.shape
        ky, kx = np.fft.fftfreq(rows)[:, None], np.fft.fftfreq(columns)[None, :]
        blur = np.exp(-2 * (np.pi * HOLE_BLUR_PX) ** 2 * (kx**2 + ky**2))
        smooth = np.real(np.fft.ifft2(np.fft.fft2(reference) * blur))
        near_middle = smooth[rows // 4:3 * rows // 4, columns // 4:3 * columns // 4]
        hole = np.unravel_index(np.argmin(near_middle), near_middle.shape)
        state["mark"] = (hole[0] + rows // 4, hole[1] + columns // 4)

    take_reference()
    state["calibration"] = "no calibration used yet"

    def frames():
        state["frame"] = jemwrap.control.take_adf1_frame(monitor)
        state["pattern"] = jemwrap.control.take_frame(monitor)
        return [state["frame"]]

    def newest_calibration():
        """Return the newest saved calibration, with its folder's name, or None."""
        found = sorted(CLA2_TO_CLA1_RESULTS.glob("*/cla2_to_cla1.json"))
        if not found:
            return None
        return json.loads(found[-1].read_text()) | {"folder": found[-1].parent.name}

    def shift_from_reference(result):
        """Return the image's shift from the reference (x, y), in px.

        The calibration ``result``, if given, predicts the shift from CLA1's and CLA2's changes.
        The cross-correlation measures the rest, which stays under half the grating's period.
        """
        predicted = np.zeros(2)
        if result is not None:
            for name in ("CLA1", "CLA2"):
                change = np.array(scope.deflectors[name]) - np.array(state["start"][name])
                predicted += np.array(result[f"{name.lower()}_px_per_dac"]) @ change
        reference = microscope_functions.shifted(state["reference"].astype(float), predicted)
        return predicted + microscope_functions.image_shift(reference, state["frame"].astype(float))

    def hold_with_the_matrix():
        """Set CLA1 = CLA1 of the calibration + matrix @ (CLA2 now - CLA2 of the calibration)."""
        result = newest_calibration()
        if result is None:
            state["calibration"] = "no calibration yet: press Automate"
            return
        cla2 = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])
        cla1 = np.array(result["cla1"]) + np.array(result["cla1_per_cla2"]) @ (
            cla2 - np.array(result["cla2"]))
        set_value(monitor, "deflectors.CLA1", tuple(int(round(v)) for v in cla1))
        set_pla_from_the_matrix(result)
        state["calibration"] = f"CLA1 and PLA from the matrices of {result['folder']}"

    def set_pla_from_the_matrix(result):
        """Set PLA = PLA of the calibration + PLA matrix @ (CLA2 now - CLA2 of the calibration)."""
        cla2 = np.array([int(v) for v in read_value(monitor, "deflectors.CLA2")])
        pla = np.array(result["pla"]) + np.array(result["pla_per_cla2"]) @ (
            cla2 - np.array(result["cla2"]))
        set_value(monitor, "deflectors.PLA", tuple(int(round(v)) for v in pla))

    def recentre_with_cla1():
        """Measure the image's shift from the reference and remove it with CLA1, in one step."""
        result = newest_calibration()
        if result is None:
            state["calibration"] = "no calibration yet: press Automate"
            return
        change = -np.linalg.solve(np.array(result["cla1_px_per_dac"]), shift_from_reference(result))
        cla1 = np.array([int(v) for v in read_value(monitor, "deflectors.CLA1")]) + change
        set_value(monitor, "deflectors.CLA1", tuple(int(round(v)) for v in cla1))
        set_pla_from_the_matrix(result)
        state["calibration"] = f"CLA1 from the shift, PLA from the matrix of {result['folder']}"

    def perturb():
        """Put TiltBal off its right value by an amount you cannot see, and take a new reference.

        The pivot point of the tilt changes, so the true matrix changes. The saved matrix then
        fails to hold the image, until Automate measures again.
        """
        right = np.array(ALIGNED["TiltBal"]) + np.array(HIDDEN["pivot_error_dac"]["TiltBal"])
        off = np.random.default_rng().integers(-PERTURB_TILTBAL_DAC, PERTURB_TILTBAL_DAC + 1, 2)
        set_value(monitor, "deflectors.TiltBal", tuple(int(v) for v in right + off))
        state["truth"] = cla1_per_cla2(scope)
        take_reference()
        state["calibration"] = "TiltBal perturbed: the saved matrix is old, press Automate"

    tests = [Test(name="ADF1", setting="BEAM TILT (CLA2)", frames=frames,
                  picture=lambda show, scales: (
                      probe_picture(scope, state["start"], state["pattern"]), None))]

    def notes():
        shift = shift_from_reference(newest_calibration())
        x, y, _ = microscope_functions.find_beam(state["pattern"].astype(float))
        return [f"the image is {np.hypot(*shift):.1f} px from the reference",
                f"the pattern is {np.hypot(x, y):.1f} px from the middle of the SightX",
                state["calibration"]]

    def answer():
        return ["CLA1 units per CLA2 unit",
                *(f"  {row[0]:+.4f} {row[1]:+.4f}" for row in state["truth"])]

    return Alignment(
        mode=0, selector=0, settings={"BEAM TILT (CLA2)": "deflectors.CLA2"}, right={},
        # centring_dac is not used: this console does not centre the beam.
        misalign_dac=0, step_dac=(100, 1000), centring="CLA1", centring_dac=0, tests=tests,
        notes=notes, answer=answer, centres_beam=False, rays_beside=True, stem=True,
        screen_mark=lambda: state["mark"],
        # The script's reference is the state at its start, so the console takes a new one after it.
        after_automate=take_reference,
        buttons=lambda: [("hold with the matrix", hold_with_the_matrix),
                         ("re-centre with CLA1", recentre_with_cla1), ("Perturb", perturb)],
        # Both calibrations hold the beam while CLA2 tilts it around a circle.
        scripts={"tilt in a circle": PRECESSION_FOLDER / "scripts/tilt_in_a_circle.py"},
    )


# The right DIFF FOCUS knob setting: the steps that bring IL1 to the diffraction focus that the
# simulated NEOARM hides.
RIGHT_KNOB_STEPS = DIFF_FOCUS_IL1_DAC // DIFF_FOCUS_DAC_PER_STEP
# The CLA1 wobble of the DIFF FOCUS console, in each axis. The value is a choice: about the size
# that diff_focus.py finds. It swings the spot a few px at the right knob setting.
DIFF_FOCUS_WOBBLE_DAC = 2500
# The guide's spot sizes 1, 2, 4 and 5 are set against spot size 3 (PyJEM's index 2).
REFERENCE_SPOT = 2
SPOTS_TO_ALIGN = (0, 1, 3, 4)


def swing_history_picture(history, right_steps, show_answer):
    """Return a PNG of how far the spot swings (px) at each knob setting that you have tried."""
    figure = Figure(figsize=(8, 3.2), dpi=80)
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    if history:
        steps, swings_px = zip(*sorted(history.items()))
        axes.plot(steps, swings_px, "o-", color="tab:red")
        axes.plot(steps[-1:], swings_px[-1:], "o", color="black", markersize=10)
    if show_answer:
        axes.axvline(right_steps, color="0.6", linewidth=2)
    axes.set_xlabel("DIFF FOCUS knob (steps)")
    axes.set_ylabel("spot swing under the wobble (px)")
    axes.set_title("the settings you have tried (black: now)", fontsize=10)
    figure.subplots_adjust(left=0.1, right=0.97, top=0.88, bottom=0.2)
    png = io.BytesIO()
    figure.savefig(png, format="png")
    return png.getvalue()


def diff_focus(scope, monitor, state):
    """Return the DIFF FOCUS: the CLA1 wobble in DIFF at 80 cm, with the spot held still."""
    # The guide sets the shift balance first, so the console starts with ShiftBal right.
    scope.deflectors["ShifBal"] = list(
        np.array(ALIGNED["ShifBal"]) + np.array(HIDDEN["pivot_error_dac"]["ShifBal"]))
    set_value(monitor, "eos.function_mode", 4)
    set_value(monitor, "eos.current_mag_selector_id", 10)
    state["amplitude"], state["wobbler"] = DIFF_FOCUS_WOBBLE_DAC, "CLA1"
    history = {}

    def frames():
        """Return the frames of CLA1 wobbling x and y together, and keep how far the spot swings.

        The plot keeps the swings of one wobble size. A new wobble size starts a new plot.
        """
        if state.get("plotted_amplitude") != state["amplitude"]:
            history.clear()
            state["plotted_amplitude"] = state["amplitude"]
        wobble = wobble_frames(monitor, "CLA1", state["amplitude"] * (X + Y))
        centres = np.array([microscope_functions.find_beam(frame)[:2] for frame in wobble])
        state["swing_px"] = float(np.hypot(*np.ptp(centres, axis=0)))
        if np.isfinite(state["swing_px"]):
            history[int(read_value(monitor, "eos.diff_focus_steps"))] = state["swing_px"]
        return wobble

    def count_the_knobs_steps():
        """Take the simulated knob's place as this monitor's count of turned steps.

        jemwrap counts the steps that one monitor turned. A script or an earlier console turned
        the knob through another monitor.
        """
        turned = jemwrap.control._set_by_script(monitor)["knob_steps"]
        turned["eos.diff_focus_steps"] = int(scope.diff_focus_steps)

    count_the_knobs_steps()

    tests = [Test(
        name="CLA1 wobbling x and y together", setting="DIFF FOCUS (knob steps)", frames=frames,
        picture=lambda show, scales: (swing_history_picture(history, RIGHT_KNOB_STEPS, show), None),
    )]
    return Alignment(
        mode=4, selector=10, settings={"DIFF FOCUS (knob steps)": "eos.diff_focus_steps"},
        right={"eos.diff_focus_steps": RIGHT_KNOB_STEPS}, misalign_dac=100, step_dac=(5, 50),
        centring="PLA", centring_dac=1000, tests=tests, after_automate=count_the_knobs_steps,
        notes=lambda: [f"the spot swings {state['swing_px']:.1f} px",
                       "Turn DIFF FOCUS until the spot holds still."],
    )


def spot_alignment(scope, monitor, state):
    """Return the spot alignment: spot size 1, 2, 4 or 5 against spot size 3, at X25k."""
    scope.deflectors.update({name: list(value) for name, value in GUN_RIGHT.items()})
    set_value(monitor, "eos.function_mode", 0)
    set_value(monitor, "eos.current_mag_selector_id", 11)
    # As spot_alignment.py does, CL3 converges the beam at each spot size. The spot table's CL3
    # must be read first, because free lens control then holds CL3.
    table_cl3_dac, point_cl3_dac = {}, {}
    for spot in range(5):
        set_value(monitor, "eos.spot_size", spot)
        table_cl3_dac[spot] = int(read_value(monitor, "lens.CL3"))
    with contextlib.redirect_stdout(io.StringIO()):
        for spot in range(5):
            set_value(monitor, "eos.spot_size", spot)
            point_cl3_dac[spot] = microscope_functions.converge_beam(
                monitor, table_cl3_dac[spot], 0.0, *LOST_BEAM_AT_X25K)

    def go_to(spot):
        """Return a function that sets the spot size, then CL3 from below to its point."""
        def set_spot():
            set_value(monitor, "eos.spot_size", spot)
            set_lens_from_below(monitor, "CL3", point_cl3_dac[spot], 0.0)
        return set_spot

    def frames_against_reference(spot):
        """Return the frames of spot size 3 and of ``spot``, and keep how far apart they lie."""
        frames = two_settings_frames(monitor, go_to(REFERENCE_SPOT), go_to(spot), go_to(spot))
        centres = np.array([microscope_functions.find_beam(frame)[:2]
                            for frame in (frames[0], frames[-1])])
        state["gap_px"] = float(np.hypot(*(centres[1] - centres[0])))
        state["spot"] = spot
        return frames

    tests = [
        Test(name=f"spot size {spot + 1} against 3", setting="SPOT ALIGN (SpotA)",
             frames=lambda spot=spot: frames_against_reference(spot),
             picture=lambda show, kept, spot=spot: ray_views.gun_picture(
                 scope, "spot sizes", {}, False, kept, point_cl3_dac, (REFERENCE_SPOT, spot)),
             centre_at={"eos.spot_size": REFERENCE_SPOT, "lens.CL3": point_cl3_dac[REFERENCE_SPOT]})
        for spot in SPOTS_TO_ALIGN
    ]
    go_to(SPOTS_TO_ALIGN[0])()
    state["gap_px"], state["spot"] = float("nan"), SPOTS_TO_ALIGN[0]
    return Alignment(
        mode=0, selector=11, settings={"SPOT ALIGN (SpotA)": "deflectors.SpotA"}, right={},
        misalign_dac=0, step_dac=(5, 50), centring="CLA1", centring_dac=40, tests=tests,
        notes=lambda: [f"spot size {state['spot'] + 1}: the beam lies {state['gap_px']:.1f} px",
                       "from where spot size 3 puts it."],
        answer=lambda: ["Right: the beam of every spot size", "lies where spot size 3 puts it."],
    )


ALIGNMENTS = {
    "tilt balance": tilt_balance,
    "shift balance": shift_balance,
    "diff focus": diff_focus,
    "spot alignment": spot_alignment,
    "gun": gun,
    "condenser aperture": condenser_aperture,
    "condenser stigmator": condenser_stigmator,
    "cla2 calibration": cla2_calibration,
    "cla2 to pla": cla2_to_pla,
    "cla2 to cla1": cla2_to_cla1,
}


# The cross on the screen: its half length and its width in frame pixels, in orange. Choices.
MARK_HALF_PX = 10
MARK_WIDTH_PX = 2
MARK_COLOUR = (255, 140, 0)


def marked(grey, mark):
    """Return the 8-bit frame ``grey`` as a colour image, with a cross at ``mark`` (row, column)."""
    if mark is None:
        # A grey image is saved to a GIF with a grey palette, which is faster than colours.
        return Image.fromarray(grey)
    picture = np.repeat(grey[..., None], 3, axis=-1)
    if mark is not None:
        row, column = (int(round(v)) for v in mark)
        half, width = MARK_HALF_PX, MARK_WIDTH_PX // 2
        top, left = max(row - half, 0), max(column - half, 0)
        picture[max(row - width, 0):row + width + 1, left:column + half + 1] = MARK_COLOUR
        picture[top:row + half + 1, max(column - width, 0):column + width + 1] = MARK_COLOUR
    return Image.fromarray(picture)


def looping_picture(frames, mark=None):
    """Return a GIF that loops through ``frames``, each over the fading trail before it.

    ``mark`` (row, column), if given, is a place of the frame that each picture marks with a cross.
    """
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
        marked(np.uint8(255 * (frame - darkest) / max(brightest - darkest, 1.0)), mark)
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
    state = dict(test=0, show_answer=False, ray_views_kept={})
    # Every console starts in TEM mode, as after the STEM console in the same kernel. jemwrap cannot
    # switch between TEM and STEM, so the console sets the simulated NEOARM itself, as the operator.
    scope.tem_stem = 0
    alignment = ALIGNMENTS[name](scope, monitor, state)
    rng = np.random.default_rng()
    printed = ipywidgets.Output()

    def test():
        return alignment.tests[state["test"]]

    def read(setting):
        """Return a setting's values (x, y, or the one number) as plain integers."""
        return np.atleast_1d(np.array(read_value(monitor, setting))).astype(int)

    def put(setting, values):
        """Set a setting to ``values``, a tuple (x, y) or the one number."""
        values = [int(v) for v in values]
        set_value(monitor, setting, values[0] if len(values) == 1 else tuple(values))

    def as_text(values):
        """Return ``values`` as text, a tuple (x, y) or the one number."""
        return str(int(values[0])) if len(values) == 1 else str(tuple(int(v) for v in values))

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
        if alignment.stem:
            lines = ["ADF1 in STEM mode", f"test: {test().name}", ""]
        else:
            shown = int(read_value(monitor, "eos.mag"))
            setting = f"X{shown // 1000}k" if alignment.mode == 0 else f"{shown} cm"
            lines = [f"SightX at {setting}", f"test: {test().name}", ""]
        for label, setting in alignment.settings.items():
            lines.append(f"{label:20s} {as_text(read(setting))}")
        centring = f"deflectors.{alignment.centring}"
        lines += [
            f"{alignment.centring:20s} {as_text(read(centring))}",
            *([] if alignment.stem else
              [f"{'selector':20s} {int(read_value(monitor, 'eos.current_mag_selector_id'))}"]),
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
                right = np.atleast_1d(np.array(alignment.right[setting]))
                lines += [f"right {label}: {as_text(right)}",
                          f"  off by {as_text(read(setting) - right)}"]
        return "\n".join(lines)

    # The operator's preparation: the guide's magnification or camera length, beam centred.
    if not alignment.stem:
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
        png, kept = test().picture(state["show_answer"], state["ray_views_kept"].get(key))
        state["ray_views_kept"][key] = kept
        encoded = base64.b64encode(png).decode()
        width = 560 if alignment.rays_beside else 800
        rays.value = f'<img src="data:image/png;base64,{encoded}" width="{width}">'

    def show_frames():
        """Run the test once and send its frames to the screen as a looping picture."""
        with contextlib.redirect_stdout(io.StringIO()):
            frames = test().frames()
        if alignment.log_screen:
            frames = [np.log1p(np.asarray(frame, float)) for frame in frames]
        mark = alignment.screen_mark() if alignment.screen_mark else None
        encoded = base64.b64encode(looping_picture(frames, mark)).decode()
        screen.value = f'<img src="data:image/gif;base64,{encoded}" width="479">'
        values.value = f"<pre>{values_lines()}</pre>"

    def show():
        """Show the frames, the values and the rays."""
        show_frames()
        show_rays()

    waiting = {"rays": None, "frames": None}

    def show_rays_now():
        """Draw the rays and the values. An error shows under the controls."""
        waiting["rays"] = None
        with printed:
            values.value = f"<pre>{values_lines()}\n\nthe SightX follows when you pause</pre>"
            show_rays()
        # A ray view can take longer to draw than FRAMES_AFTER_S. The pause counts from its end,
        # so that the SightX does not follow every key of a held arrow.
        if waiting["frames"] is not None:
            waiting["frames"].cancel()
            waiting["frames"] = asyncio.get_running_loop().call_later(
                FRAMES_AFTER_S, show_frames_now)

    def show_frames_now():
        """Show the frames. An error shows under the controls."""
        waiting["frames"] = None
        with printed:
            show_frames()

    def show_soon():
        """Draw the rays and the values after the key presses that have come in, and the frames
        when no key has come for FRAMES_AFTER_S. Key presses that come in while a picture is
        drawn change the settings only, so the next picture shows the latest settings.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            show()
            return
        if waiting["rays"] is None:
            waiting["rays"] = loop.call_soon(show_rays_now)
        if waiting["frames"] is not None:
            waiting["frames"].cancel()
        waiting["frames"] = loop.call_later(FRAMES_AFTER_S, show_frames_now)

    def change_setting(setting, direction, units):
        """Change ``setting`` (a jemwrap name) by ``units`` along ``direction`` (X or Y)."""
        now = read(setting)
        along = direction if now.size == 2 else np.ones(1, dtype=int)
        put(setting, now + units * along)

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
            right = np.atleast_1d(np.array(right))
            off = rng.integers(-alignment.misalign_dac, alignment.misalign_dac + 1, size=right.size)
            put(setting, right + off)
        centre_beam_again()
        state["swing_after_misalign_px"] = beam_swing_px()

    def beam_swing_px():
        """Run the test once. Return how far apart its frames put the beam on the SightX (px)."""
        with contextlib.redirect_stdout(io.StringIO()):
            frames = test().frames()
        centres_px = np.array([microscope_functions.find_beam(frame)[:2] for frame in frames])
        between_px = np.linalg.norm(centres_px[:, None] - centres_px[None], axis=-1)
        return float(np.nanmax(between_px)) if np.isfinite(between_px).any() else np.nan

    def swing_with_right_values_px():
        """Return the test's swing with each setting at its right value, then put all back."""
        centring = f"deflectors.{alignment.centring}"
        now = {key: read_value(monitor, key) for key in [*alignment.right, centring]}
        for setting, right in alignment.right.items():
            put(setting, np.atleast_1d(np.array(right)))
        centre_beam_again()
        swing_px = beam_swing_px()
        for setting, value in now.items():
            set_value(monitor, setting, value)
        return swing_px

    def check(append=False):
        """Say whether the alignment holds for every test. Compare each test's swing with its
        swing at the right values. The swing after Misalign is that of the chosen test.
        """
        limit_px = microscope_functions.GOOD_ENOUGH_PX
        chosen = state["test"]
        lines, all_aligned = [], True
        for index, each in enumerate(alignment.tests):
            state["test"] = index
            # The script sets the centring deflector back to its start. The beam is centred again.
            centre_beam_again()
            swing_px = beam_swing_px()
            line = f"{each.name}: the beam moves {swing_px:.1f} px on the SightX"
            if not np.isfinite(swing_px):
                line = f"{each.name}: the beam is off the SightX"
            if index == chosen and np.isfinite(state.get("swing_after_misalign_px", np.nan)):
                line += f" (after Misalign {state['swing_after_misalign_px']:.1f} px)"
            if alignment.right:
                at_right_px = swing_with_right_values_px()
                aligned = np.isfinite(swing_px) and swing_px - at_right_px < limit_px
                all_aligned &= aligned
                line += (f"; with the right values {at_right_px:.1f} px. "
                         + ("aligned" if aligned else "NOT aligned"))
            lines.append(line)
        state["test"] = chosen
        if alignment.right:
            lines.append(("ALIGNED" if all_aligned else "NOT ALIGNED")
                         + f": every test moves the beam less than {limit_px} px more than it does "
                         "with the right values.")
        for label, setting in alignment.settings.items():
            right = np.atleast_1d(np.array(alignment.right.get(setting, read(setting))))
            lines.append(f"{label} is off by {as_text(read(setting) - right)} units")
        with printed:
            if not append:
                printed.clear_output()
            print("\n".join(lines))

    def run_script():
        """Run the script, then check the alignment."""
        automate()
        check(append=True)

    def show_still(frame, lines, with_mark=True):
        """Show one frame on the screen, with the script's last ``lines`` beside it.

        ``with_mark`` False leaves out the alignment's mark, which belongs to its own frames.
        """
        if alignment.log_screen:
            frame = np.log1p(frame)
        scaled = np.uint8(255 * (frame - frame.min()) / max(float(frame.max() - frame.min()), 1.0))
        png = io.BytesIO()
        mark = alignment.screen_mark() if alignment.screen_mark and with_mark else None
        marked(scaled, mark).save(png, format="PNG")
        encoded = base64.b64encode(png.getvalue()).decode()
        screen.value = f'<img src="data:image/png;base64,{encoded}" width="479">'
        values.value = "<pre>" + "\n".join(line[:70] for line in lines[-AUTOMATE_LINES:]) + "</pre>"

    def automate(script_to_run=script):
        """Run ``script_to_run``, the alignment script at first, and show its frames and lines."""
        take_frame = jemwrap.control.take_frame
        take_adf1_frame = jemwrap.control.take_adf1_frame
        lines = io.StringIO()
        # In STEM mode the screen shows ADF1, so the alignment's mark is left off SightX frames.
        sightx_has_mark = not alignment.stem

        def showing(take, with_mark=True):
            """Return ``take``, which also shows each frame it takes, with the script's lines."""

            def take_and_show(script_monitor):
                frame = take(script_monitor)
                show_still(frame.astype(float), lines.getvalue().splitlines(), with_mark)
                show_rays()
                time.sleep(AUTOMATE_PAUSE_S)
                return frame

            return take_and_show

        # The script's own imports of take_frame and take_adf1_frame, and that of
        # microscope_functions, find these while the script runs. They add no microscope call.
        jemwrap.control.take_frame = microscope_functions.take_frame = showing(
            take_frame, sightx_has_mark)
        jemwrap.control.take_adf1_frame = showing(take_adf1_frame)
        # At the microscope a script starts with CL3 under the console's control. The tests hold
        # CL3 under free lens control, so the console lets go of it first. The spot table then
        # sets CL3 again, and the gun script can read the table's values.
        if alignment.cl3_wheel_dac:
            cl3_before_script_dac = int(read_value(monitor, "lens.CL3"))
        scope.flc_switch["CL3"] = 0
        try:
            namespace = {"__file__": str(script_to_run), "__name__": "__main__"}
            with contextlib.redirect_stdout(lines):
                exec(compile(Path(script_to_run).read_text(), str(script_to_run), "exec"),
                     namespace)
        finally:
            jemwrap.control.take_frame = microscope_functions.take_frame = take_frame
            jemwrap.control.take_adf1_frame = take_adf1_frame
            if alignment.cl3_wheel_dac:
                with contextlib.redirect_stdout(io.StringIO()):
                    set_lens_from_below(monitor, "CL3", cl3_before_script_dac, 0.0)
            if alignment.after_automate:
                alignment.after_automate()
            with printed:
                printed.clear_output()
                for line in lines.getvalue().splitlines():
                    words = (" now ", " under ", "still", " tilts ", "the matrix", "stays within",
                             "hold the beam")
                    if any(word in line for word in words):
                        print(line)

    def scale_wobble(factor):
        """Make the wobble ``factor`` times larger, within the DAC range 0 to 65535."""
        rest = read(f"deflectors.{state['wobbler']}")
        largest = int(min(rest.min(), 65535 - rest.max()))
        state["amplitude"] = int(np.clip(state["amplitude"] * factor, 1, largest))

    def change_cl3(change_dac):
        """Change CL3 by ``change_dac``, so that CL3 always comes to its value from below."""
        cl3_dac = int(read_value(monitor, "lens.CL3")) + change_dac
        if change_dac < 0:
            with contextlib.redirect_stdout(io.StringIO()):
                set_lens_from_below(monitor, "CL3", cl3_dac, 0.0)
        else:
            set_value(monitor, "lens.CL3", cl3_dac)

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

    # The arrow keys, while the mouse is over the picture: the test's setting, or with Shift the
    # centring deflector. T changes the test, + and - the magnification or camera length, [ and ]
    # the wobble. Ctrl makes the step large.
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
        elif key == "[" and "amplitude" in state:
            scale_wobble(0.5)
        elif key == "]" and "amplitude" in state:
            scale_wobble(2.0)
        elif key.lower() == "t":
            choose_test(state["test"] + 1)
        elif key in ("+", "=") and not alignment.stem:
            change_selector(1)
        elif key == "-" and not alignment.stem:
            change_selector(-1)
        else:
            return
        show_soon()

    wheel = {"turned_px": 0.0}

    def on_wheel(event):
        """Change CL3 by one step per wheel notch, up when the wheel turns away from the user.

        A trackpad sends many small turns, so the turns add up to whole notches.
        """
        px_per_line = 100 / 3 if event.get("deltaMode") == 1 else 1.0
        wheel["turned_px"] -= event.get("deltaY", 0) * px_per_line
        notches = int(wheel["turned_px"] / WHEEL_NOTCH_PX)
        if notches == 0:
            return
        wheel["turned_px"] -= notches * WHEEL_NOTCH_PX
        small, large = alignment.cl3_wheel_dac
        change_cl3(notches * (large if event.get("ctrlKey") else small))
        show_soon()

    def on_event(event):
        if event.get("type") == "wheel":
            on_wheel(event)
        else:
            on_key(event)

    watched = ["keydown", "wheel"] if alignment.cl3_wheel_dac else ["keydown"]
    keys = Event(source=screen, watched_events=watched, prevent_default_action=True)
    keys.on_dom_event(on_event)

    rows = []
    misalign_buttons = [button("Misalign", misalign)] if alignment.right else []
    practise = [*misalign_buttons, button("show the answer", toggle_answer)]
    if alignment.buttons:
        practise += [button(label, action) for label, action in alignment.buttons()]
    rows.append(("Practise", practise))
    if len(alignment.tests) > 1:
        rows.append(("test", [button(each.name, lambda index=index: choose_test(index))
                              for index, each in enumerate(alignment.tests)]))
    rows.append(("Automate", [
        button("Run the script", run_script),
        *[button(label, lambda path=path: automate(path))
          for label, path in alignment.scripts.items()],
    ]))
    rows.append(("Check", [button("Check", check)]))
    keys_text = ("Keys over the picture: arrows change the setting, Shift the beam shift, Ctrl a "
                 "large step, T the test, + and - the magnification, [ and ] the wobble.")
    if alignment.cl3_wheel_dac:
        keys_text += " The mouse wheel changes CL3, with Ctrl in large steps."
    rows.append(("", [ipywidgets.Label(keys_text)]))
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
    # The box holds the key handler, so that Python keeps it.
    box.key_events = keys
    return box
