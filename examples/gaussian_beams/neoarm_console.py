"""A console for a thin-lens model of the JEOL NEOARM, with one coherent beam of Gaussian beamlets.

`Console().panel` shows the beam at any height from the gun to the SightX, with the microscope's
settings as sliders. `show_hologram()` takes a hologram of the specimen on a camera of 1024 by 1024
pixels and reads it with LiberTEM-holo. The file `neoarm_thin_lenses.json` holds
the column's numbers. The notebook `neoarm_column_slider.ipynb` compares this model with first-order
optics and times it.

Lengths are in metres, and z is the height below the specimen.
"""
import io
import json
from functools import partial
from pathlib import Path

import ipywidgets as widgets
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from libertem_holo.base.convenience import reconstruct_hologram
from libertem_holo.base.utils import HoloParams
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw
from ray_views import draw_parts, draw_side, rays_from, trace
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.optimize import brentq

from temgym_core.aberrations import KrivanekCoeffs
from temgym_core.components import (
    Deflector,
    Detector,
    InterpolatedSample2D,
    KrivanekLens,
    Lens,
    PhaseBiprism,
    Plane,
    RotatingLens,
    Rotator,
    SigmoidAperture,
)
from temgym_core.constants import energy2wavelength
from temgym_core.evaluate import evaluate_gaussians
from temgym_core.render import RenderConfig
from temgym_core.run import column_matrix, run_to_end
from temgym_core.source import point_source_wave

jax.config.update("jax_enable_x64", True)

model = json.loads((Path(__file__).parent / "neoarm_thin_lenses.json").read_text())
voltage = model["voltage_v"]
wavelength = float(energy2wavelength(voltage))
source_z, camera_z = model["source_z_m"], model["camera"]["z_m"]
at_40k = {lens["name"]: lens for lens in model["lenses"]}
rows = {row["name"]: row for row in model["magnification_rows"]}
PROJECTOR = ("IL1", "IL2", "IL3", "PL1")
lower_objective_z = at_40k["objective post"]["z_m"]


@jax.jit
def first_order_below_specimen(projector_focal_lengths, lower_objective_f):
    """Return the first-order matrix from the specimen to the SightX for these focal lengths (m)."""
    projector = [Lens(z=at_40k[name]["z_m"], focal_length=focal_length)
                 for name, focal_length in zip(PROJECTOR, projector_focal_lengths)]
    below = (Lens(z=lower_objective_z, focal_length=lower_objective_f), *projector, Plane(z=camera_z))
    return column_matrix(below, source_z=0.0, voltage=voltage)


def specimen_to_camera(row, lower_objective_f):
    """Return the first-order matrix from the specimen to the SightX for a row of the file."""
    focal_lengths = jnp.array([row["lenses"][name]["focal_length_m"] for name in PROJECTOR])
    return np.asarray(first_order_below_specimen(focal_lengths, lower_objective_f))


def focal_length_in_focus(row):
    """Return the focal length (m) of the lower objective lens, nearest the file's, that focuses the SightX."""
    start = row["objective_post_focal_length_m"]
    tried = np.linspace(0.97 * start, 1.03 * start, 61)
    blur = np.array([specimen_to_camera(row, f)[0, 2] for f in tried])
    crossings = np.flatnonzero(np.sign(blur[1:]) != np.sign(blur[:-1]))
    roots = [brentq(lambda f: specimen_to_camera(row, f)[0, 2], tried[i], tried[i + 1]) for i in crossings]
    return min(roots, key=lambda f: abs(f - start))


in_focus = {name: focal_length_in_focus(row) for name, row in rows.items()}
magnification_of = {name: abs(specimen_to_camera(row, in_focus[name])[0, 0]) for name, row in rows.items()}

# The particles lie on the +x side of the axis, and the other side is empty. Every particle shifts
# the phase by 0.05 rad for each nanometre of thickness. The dense balls also absorb strongly.
PHASE_PER_M = 0.05e9
# The drop of the log amplitude for each metre of thickness, for the light and for the dense particles.
LIGHT_ABSORPTION_PER_M, DENSE_ABSORPTION_PER_M = 0.002e9, 0.012e9
# A beamlet is about 7 nm wide at the specimen, so finer edges would not show.
PARTICLE_EDGE = 6e-9
SAMPLE_PIXEL = 1e-9
sample_axis = np.arange(-400, 401) * SAMPLE_PIXEL
across, along = np.meshgrid(sample_axis, sample_axis)


def ball(x, y, radius):
    """Return the thickness (m) of a ball at each point of the specimen."""
    return 2 * np.sqrt(np.clip(radius**2 - (across - x) ** 2 - (along - y) ** 2, 0, None))


# Each ball: x, y and radius (m). Each hollow ball: x, y, outer radius and inner radius (m).
LIGHT_BALLS = ((58e-9, -30e-9, 14e-9), (98e-9, 30e-9, 8e-9), (70e-9, 150e-9, 24e-9),
               (150e-9, 205e-9, 14e-9), (120e-9, 95e-9, 10e-9), (180e-9, -150e-9, 25e-9),
               (255e-9, -110e-9, 11e-9))
DENSE_BALLS = ((105e-9, -12e-9, 13e-9), (215e-9, 130e-9, 20e-9), (260e-9, 40e-9, 16e-9),
               (95e-9, -215e-9, 15e-9))
HOLLOW_BALLS = ((62e-9, 22e-9, 24e-9, 17e-9), (160e-9, 20e-9, 34e-9, 26e-9))
dense = sum(ball(*one) for one in DENSE_BALLS)
thickness = sum(ball(*one) for one in LIGHT_BALLS)
thickness += sum(ball(x, y, outer) - ball(x, y, inner) for x, y, outer, inner in HOLLOW_BALLS)
# A rod of 8 nm radius and 150 nm length, turned by 35 degrees.
turn = np.radians(35)
along_rod = (across - 90e-9) * np.cos(turn) + (along + 120e-9) * np.sin(turn)
from_rod = -(across - 90e-9) * np.sin(turn) + (along + 120e-9) * np.cos(turn)
rod = 2 * np.sqrt(np.clip((8e-9) ** 2 - from_rod**2, 0, None))
thickness += np.where(np.abs(along_rod) < 75e-9, rod, 0.0)
# A flat hexagon, 15 nm thick and 30 nm from its centre to an edge.
angles = np.radians(np.arange(0, 180, 60))
inside = np.all([np.abs((across - 250e-9) * np.cos(a) + (along - 215e-9) * np.sin(a)) < 30e-9
                 for a in angles], axis=0)
thickness += 15e-9 * inside
edge_pixels = PARTICLE_EDGE / SAMPLE_PIXEL
sample_phase = gaussian_filter(PHASE_PER_M * (thickness + dense), edge_pixels)
sample_log_amplitude = -gaussian_filter(
    LIGHT_ABSORPTION_PER_M * thickness + DENSE_ABSORPTION_PER_M * dense, edge_pixels)
specimen = InterpolatedSample2D.from_action_maps(
    pathlength_yx_m=sample_phase * wavelength / (2 * np.pi), log_amplitude_yx=sample_log_amplitude,
    x_coords_m=sample_axis, y_coords_m=sample_axis, z=0.0)
no_specimen = InterpolatedSample2D.from_action_maps(
    pathlength_yx_m=0 * sample_phase, log_amplitude_yx=0 * sample_phase,
    x_coords_m=sample_axis, y_coords_m=sample_axis, z=0.0)

EDGE_PER_RADIUS = 0.01
HOLES_UM = tuple(round(d * 1e6) for d in model["condenser_aperture"]["hole_diameters_m"])
# The model has no biprism. Its height and its wire are choices. A positive kick is towards the wire.
# At this height the default kick lays the two sides over each other on nearly the whole hologram
# camera, with fringes of about 3 pixels.
BIPRISM_Z = 0.03
# The objective turns the image by an angle that follows OLf. The wire is taken as turned with the
# image, as an operator turns a biprism to the specimen. So the turn acts just below the wire.
OBJECTIVE_TURN_Z = BIPRISM_Z + 1e-3
WIRE_WIDTH, WIRE_EDGE = 1.0e-6, 0.2e-6
DEFAULTS = dict(magnification="X40k", hole_um=100, kick=35e-6, c10=0.0, c12=0.0, phi12=0.0, c30=0.0,
                tilt_x=0.0, tilt_y=0.0, shift_x=0.0, shift_y=0.0)
COIL_Z = {coil["name"]: coil["z_m"] for coil in model["deflectors"]}
UPPER_COILS, LOWER_COILS = "CLA1, CLA2 upper coils", "CLA1, CLA2 lower coils"


def turning_lens(name, focal_length, angle):
    """Return a lens of the file as a thin lens that turns the image by ``angle`` (degrees)."""
    return RotatingLens(z=at_40k[name]["z_m"], focal_length=focal_length, rotation=angle)


def specimen_per_kick(coil_z):
    """Return the beam's position (m) and slope at the specimen, four rows, for a kick of 1 rad."""
    below = (turning_lens("CM", at_40k["CM"]["focal_length_m"], at_40k["CM"]["image_rotation_deg"]),
             Lens(z=at_40k["objective pre"]["z_m"], focal_length=at_40k["objective pre"]["focal_length_m"]),
             Plane(z=0.0))
    return np.asarray(column_matrix(below, source_z=coil_z, voltage=voltage))[:4, 2:4]


# The rows are the kicks of the upper coils along x and y, then of the lower coils along x and y.
# The columns are a shift (m) of the beam at the specimen along x and y, then a tilt (rad).
COIL_KICKS = np.linalg.inv(np.hstack([specimen_per_kick(COIL_Z[UPPER_COILS]),
                                      specimen_per_kick(COIL_Z[LOWER_COILS])]))


def column_for(magnification, hole_um, kick, c10, c12, phi12, c30, tilt_x, tilt_y, shift_x, shift_y):
    """Return the named parts of the column, from the gun down, for these values of the controls."""
    row, objective_f = rows[magnification], in_focus[magnification]
    upper_x, upper_y, lower_x, lower_y = COIL_KICKS @ np.array([shift_x, shift_y, tilt_x, tilt_y])
    hole_radius = 0.5e-6 * hole_um
    parts = [
        ("SpotA", Deflector(z=COIL_Z["SpotA"], def_x=0.0, def_y=0.0)),
        (UPPER_COILS, Deflector(z=COIL_Z[UPPER_COILS], def_x=upper_x, def_y=upper_y)),
        (LOWER_COILS, Deflector(z=COIL_Z[LOWER_COILS], def_x=lower_x, def_y=lower_y)),
        ("PLA", Deflector(z=COIL_Z["PLA"], def_x=0.0, def_y=0.0)),
        ("aperture", SigmoidAperture(z=model["condenser_aperture"]["z_m"], radius=hole_radius,
                                     edge_width=EDGE_PER_RADIUS * hole_radius, sharpness=1.0)),
        ("objective", Lens(z=at_40k["objective pre"]["z_m"],
                           focal_length=at_40k["objective pre"]["focal_length_m"])),
        ("specimen", specimen),
        ("objective", KrivanekLens(z=lower_objective_z, focal_length=objective_f,
                                   coeffs=KrivanekCoeffs(C10=c10, C12=c12, phi12=phi12, C30=c30))),
        ("biprism", PhaseBiprism(z=BIPRISM_Z, strength=kick, width=WIRE_WIDTH,
                                 sharpness=4 / WIRE_EDGE, eps=0.02)),
        ("objective turn", Rotator(z=OBJECTIVE_TURN_Z, angle=row["objective_post_image_rotation_deg"])),
    ]
    for name in ("CL1", "CL3", "CM"):
        lens = at_40k[name]
        parts.append((name, turning_lens(name, lens["focal_length_m"], lens["image_rotation_deg"])))
    for name in PROJECTOR:
        lens = row["lenses"][name]
        parts.append((name, turning_lens(name, lens["focal_length_m"], lens["image_rotation_deg"])))
    return sorted(parts, key=lambda named_part: float(named_part[1].z))


named = column_for(**DEFAULTS)
names = [name for name, _ in named]
column = tuple(part for _, part in named)
part_z = np.array([float(part.z) for part in column])

# The gun's crossover is a point source. Its beamlets fill a cone 15 % wider than the largest
# condenser aperture passes. A beamlet's spread in angle is 1.5 times the step between neighbours.
BEAMLETS = 65_536
CONE_PER_APERTURE = 1.15
SPREAD_PER_STEP = 1.5
aperture_z = model["condenser_aperture"]["z_m"]
to_aperture = tuple(part for part in column if float(part.z) < aperture_z) + (Plane(z=aperture_z),)
# A slope along x at the gun gives a position (x, y) at the aperture, turned by the lenses above it.
x_per_slope, y_per_slope = column_matrix(to_aperture, source_z=source_z, voltage=voltage)[:2, 2]
aperture_per_slope = float(np.hypot(x_per_slope, y_per_slope))
cone = CONE_PER_APERTURE * 0.5e-6 * max(HOLES_UM) / aperture_per_slope
slope_step = cone * np.sqrt(np.pi / BEAMLETS)
waist = wavelength / (np.pi * SPREAD_PER_STEP * slope_step)
beam = point_source_wave(BEAMLETS, cone, waist, voltage, z0=source_z)

# Each ray view is 15 % wider than the widest ray in it. Below PL1 the beam widens to tens of millimetres
# on the green screen. In the lower view the beam above PL1 is therefore a thin line. The lenses and
# deflectors stay as wide as the view, because the rays that size them run to the bottom of the view.
VIEW_PER_RAYS = 1.15
SCREEN_NAME = "Green Screen"
# Parts that lie close together share one label, and the coils of CLA1 and CLA2 have none.
LABELS = {"aperture": "", UPPER_COILS: "", LOWER_COILS: "", "specimen": "", "objective turn": ""}


def draw_column(figure, named, hole_um):
    """Draw the two ray views of the column ``named`` on ``figure`` and return their axes."""
    at_rest = {Deflector: lambda part: Deflector(z=part.z, def_x=0.0, def_y=0.0),
               PhaseBiprism: lambda part: PhaseBiprism(z=part.z, strength=0.0, width=WIRE_WIDTH),
               RotatingLens: lambda part: Lens(z=part.z, focal_length=part.focal_length),
               KrivanekLens: lambda part: Lens(z=part.z, focal_length=part.focal_length),
               Rotator: lambda part: Plane(z=part.z),
               InterpolatedSample2D: lambda part: Plane(z=part.z)}
    drawn = [(name, at_rest.get(type(part), lambda part: part)(part)) for name, part in named]
    unturned = [part for _, part in drawn]
    edge = 0.5e-6 * hole_um / aperture_per_slope
    rays = rays_from(source_z, [[0, 0, share * edge, 0] for share in (-1, -0.5, 0.5, 1, 0)], voltage)
    # The rays are straight between the parts. The planes only show where the band narrows.
    planes = [Plane(z=float(z)) for z in np.linspace(source_z + 1e-4, camera_z, 300)]
    z, position = trace(sorted([*unturned, *planes], key=lambda part: float(part.z)), rays)
    views = figure.subplots(1, 2)
    for axes, top, bottom, title in ((views[0], source_z, 0.0, "from the gun's crossover to the specimen"),
                                     (views[1], 0.0, camera_z, f"from the specimen to the {SCREEN_NAME}")):
        parts = [(name, part) for name, part in drawn if top <= float(part.z) <= bottom]
        above = tuple(part for part in unturned if float(part.z) < top) + (Plane(z=top),)
        in_view = (z >= top) & (z <= bottom)
        half_width = VIEW_PER_RAYS * np.abs(position[in_view, :-1]).max()
        draw_parts(axes, [*(part for _, part in parts), Plane(z=bottom)],
                   [*(LABELS.get(name, name) for name, _ in parts), ""], run_to_end(rays, above), half_width)
        if half_width > 1e-3:
            axes.xaxis.set_major_formatter(lambda x, _: f"{x * 1e3:g}")
            axes.set_xlabel("across the axis (mm)")
        draw_side(axes, z, position, "tab:blue")
        axes.set_ylim(bottom, top)
        axes.set_title(title, fontsize=10)
    box = (model["corrector"]["top_z_m"], model["corrector"]["bottom_z_m"])
    box_half_width = 0.7 * views[0].get_xlim()[1]
    views[0].add_patch(Rectangle((-box_half_width, box[0]), 2 * box_half_width, box[1] - box[0],
                                 fill=False, edgecolor="k", linewidth=1, zorder=999))
    figure.subplots_adjust(left=0.12, right=0.97, top=0.93, bottom=0.1, wspace=0.45)
    return views


PIXELS = 512
# Near a crossover a beamlet covers much of the picture and the sum is slow, while the amplitude
# has no fine detail. The picture is then summed on fewer points and its amplitude enlarged:
# on 256 where a beamlet's radius is over 0.2 of the picture's half width, on 128 where it is over 2.
# That is three to eight times faster, and the largest difference is 6 of 255 grey levels.
POINTS_FROM_BEAMLET_WIDTH = ((2.0, 128), (0.2, 256), (0.0, PIXELS))
RAY_SQUARES = 128
VIEW_PER_BEAM = 1.3
SPOT_PER_DIFFRACTION = 6.0
# On these 512 pixel pictures the row kernel is two to three times faster than the block kernel
# where a beamlet covers 30 pixels or more, so the block kernel is off.
# A cutoff of 1e-4 changes a picture by less than a twentieth of a grey level.
RENDER = RenderConfig(cutoff=1e-4, block_radius=None,
                      class_edges=(4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 4096.0))
CAMERA_WIDTH = model["camera"]["pixels"] * model["camera"]["pixel_m"]


@jax.jit
def beam_after_each_part(beam, column):
    """Return the beamlets at the source and after each part of the column, stacked."""
    after = [run_to_end(beam, (Plane(z=source_z),))]
    after += [run_to_end(beam, column[:count]) for count in range(1, len(column) + 1)]
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *after)


def beamlets_at(after_each_part, z):
    """Return the beamlets at the height ``z`` (m) and the half width (m) of an image that holds the beam."""
    parts_above = jnp.searchsorted(jnp.asarray(part_z), z, side="right")
    here = run_to_end(jax.tree.map(lambda leaf: leaf[parts_above], after_each_part), (Plane(z=z),))
    power = jnp.abs(here.amplitude) ** 2
    beam_rms = jnp.sqrt(jnp.sum(power * (here.x**2 + here.y**2)) / jnp.sum(power))
    envelope = jnp.imag(here.Q_inv)
    beamlet_radius = jnp.sqrt(2 / (here.k * jnp.minimum(envelope[:, 0, 0], envelope[:, 1, 1])))
    mean_slope = jnp.sum(power * here.dx) / jnp.sum(power), jnp.sum(power * here.dy) / jnp.sum(power)
    from_mean_slope = (here.dx - mean_slope[0]) ** 2 + (here.dy - mean_slope[1]) ** 2
    slope_rms = jnp.sqrt(jnp.sum(power * from_mean_slope) / jnp.sum(power))
    # Where the rays meet, the spot is a few times the wavelength over the spread of slopes. A beam
    # with no spread of slopes has no such spot, and there two beamlet radii are the margin.
    spot = jnp.minimum(SPOT_PER_DIFFRACTION * wavelength / (jnp.pi * slope_rms),
                       2 * jnp.sum(power * beamlet_radius) / jnp.sum(power))
    # A disc of radius R that is lit evenly has an rms radius of R / sqrt(2).
    half_width = VIEW_PER_BEAM * (jnp.sqrt(2.0) * beam_rms + spot)
    return here, half_width, jnp.sum(power * beamlet_radius) / jnp.sum(power) / half_width


@partial(jax.jit, static_argnames="pixels")
def wave_at(after_each_part, z, fixed_half_width, pixels=PIXELS):
    """Return the amplitude of the wave at ``z`` (m) and the half width (m) of the image.

    The image follows the beam when ``fixed_half_width`` is zero. The wave is summed on ``pixels`` by
    ``pixels`` points and its amplitude enlarged to the picture's 512 by 512.
    """
    here, half_width, _ = beamlets_at(after_each_part, z)
    half_width = jnp.where(fixed_half_width > 0, fixed_half_width, half_width)
    pixel = 2 * half_width / pixels
    detector = Detector(z=z, pixel_size=(pixel, pixel), shape=(pixels, pixels))
    amplitude = jnp.abs(evaluate_gaussians(here, detector, method="sparse", config=RENDER))
    return jax.image.resize(amplitude, (PIXELS, PIXELS), "cubic"), half_width


@jax.jit
def beamlet_per_picture(after_each_part, z):
    """Return the mean radius of a beamlet at ``z`` (m) as a fraction of the picture's half width."""
    return beamlets_at(after_each_part, z)[2]


@jax.jit
def rays_at(after_each_part, z):
    """Return x and y (m) and the power of each ray at ``z`` (m), and the half width (m) of the image."""
    here, half_width, _ = beamlets_at(after_each_part, z)
    return here.x, here.y, jnp.abs(here.amplitude) ** 2, half_width


def ray_picture(x, y, power, half_width):
    """Return the square root of the rays' power in 128 by 128 squares, enlarged to 512 by 512 pixels."""
    edges = np.linspace(-float(half_width), float(half_width), RAY_SQUARES + 1)
    counted, _, _ = np.histogram2d(np.asarray(y), np.asarray(x), bins=(edges, edges),
                                   weights=np.asarray(power))
    # The image's rows run from the highest y to the lowest.
    return np.kron(np.sqrt(gaussian_filter(counted[::-1], 0.7)), np.ones((PIXELS // RAY_SQUARES,) * 2))


def image_at(after_each_part, z, rays_only, fixed_half_width=0.0):
    """Return the image at ``z`` (m), from the wave or from the rays alone, and its half width (m)."""
    if rays_only:
        x, y, power, half_width = rays_at(after_each_part, z)
        half_width = fixed_half_width or float(half_width)
        return ray_picture(x, y, power, half_width), half_width
    beamlet_width = 0.0 if fixed_half_width else float(beamlet_per_picture(after_each_part, z))
    pixels = next(points for width, points in POINTS_FROM_BEAMLET_WIDTH if beamlet_width >= width)
    amplitude, half_width = wave_at(after_each_part, z, fixed_half_width, pixels=pixels)
    return np.asarray(amplitude), float(half_width)


def as_png(picture):
    """Return a picture as PNG bytes. An array is taken as grey and scaled to its largest value."""
    if isinstance(picture, np.ndarray):
        picture = Image.fromarray((255 * picture / picture.max()).astype(np.uint8))
    png = io.BytesIO()
    picture.save(png, format="png", compress_level=1)
    return png.getvalue()


def slider(label, low, high, step, value=0.0):
    return widgets.FloatSlider(value=value, min=low, max=high, step=step, description=label,
                               continuous_update=True, style={"description_width": "230px"},
                               layout=widgets.Layout(width="540px"))


TO_SI = dict(kick=1e-6, c10=1e-6, c12=1e-6, phi12=np.pi / 180, c30=1e-3, tilt_x=1e-6, tilt_y=1e-6,
             shift_x=1e-9, shift_y=1e-9)
# The heights of the height slider run from the SightX up to the gun in steps of 5 mm.
# The steps are 0.5 mm within 10 mm of the specimen and 0.05 mm within 1 mm of it.
# In the first 5 mm below the gun the point spreads into rings and then a disc. The 40 heights there
# start 0.02 mm below the gun, and each is 15 % further from it than the one before.
coarse_mm = np.arange(source_z * 1e3, camera_z * 1e3, 5.0)
near_mm, nearest_mm = np.arange(-10, 10.01, 0.5), np.arange(-1, 1.001, 0.05)
HEIGHTS_BELOW_GUN = 40
below_gun_mm = source_z * 1e3 + np.geomspace(0.02, 5.0, HEIGHTS_BELOW_GUN, endpoint=False)
heights_mm = np.unique(np.round(np.concatenate(
    [coarse_mm, below_gun_mm, near_mm, nearest_mm, [camera_z * 1e3]]), 3))
HEIGHTS_FROM_BOTTOM = heights_mm[::-1] * 1e-3
# The run down the column takes 60 ms a height, and 150 ms a height while the point spreads out.
RUN_MS, SLOW_RUN_MS, SLOW_RUN_STEPS = 60, 150, HEIGHTS_BELOW_GUN + 1


class Console:
    """The sliders, the buttons and the images of the console. `panel` is the widget to show.

    "View column" runs the height from the gun down to the SightX. "Rays only" shows the rays alone.
    """

    def __init__(self):
        self.controls = dict(
            magnification=widgets.SelectionSlider(
                options=list(rows), value=DEFAULTS["magnification"], description="magnification",
                continuous_update=True, style={"description_width": "230px"},
                layout=widgets.Layout(width="540px")),
            hole_um=widgets.Dropdown(options=HOLES_UM, value=DEFAULTS["hole_um"],
                                     description="condenser aperture (µm)",
                                     style={"description_width": "230px"}),
            kick=slider("biprism kick (µrad)", -300, 300, 5, 1e6 * DEFAULTS["kick"]),
            tilt_x=slider("beam tilt x (µrad)", -500, 500, 5),
            tilt_y=slider("beam tilt y (µrad)", -500, 500, 5),
            shift_x=slider("beam shift x (nm)", -300, 300, 5),
            shift_y=slider("beam shift y (nm)", -300, 300, 5),
            c10=slider("defocus C10 (µm)", -50, 50, 0.5),
            c12=slider("astigmatism C12 (µm)", 0, 50, 0.5),
            phi12=slider("astigmatism direction (degrees)", 0, 180, 5),
            c30=slider("spherical C30 (mm)", 0, 2000, 10),
        )
        at_specimen = int(np.argmin(np.abs(HEIGHTS_FROM_BOTTOM)))
        self.height = widgets.IntSlider(value=at_specimen, min=0, max=len(HEIGHTS_FROM_BOTTOM) - 1,
                                        orientation="vertical", readout=False,
                                        layout=widgets.Layout(height="512px"))
        self.run_down = widgets.Play(value=0, min=0, max=len(HEIGHTS_FROM_BOTTOM) - 1, interval=RUN_MS,
                                     show_repeat=False)
        self.view_column = widgets.Button(description="View column", icon="play")
        self.rays_only = widgets.ToggleButton(value=False, description="Rays only")
        self.rays_shown = widgets.Image(format="png", layout=widgets.Layout(width="640px", height="384px"))
        self.beam_shown = widgets.Image(format="png", layout=widgets.Layout(width="512px", height="512px"))
        self.on_camera = widgets.Image(format="png", layout=widgets.Layout(width="384px", height="384px"))
        self.caption, self.camera_caption, self.beam_caption = widgets.HTML(), widgets.HTML(), widgets.HTML()
        self.ray_views_for = {}
        for control in self.controls.values():
            control.observe(self.new_column, names="value")
        self.height.observe(self.show, names="value")
        self.rays_only.observe(self.show_camera, names="value")
        self.run_down.observe(self.follow_run, names="value")
        self.view_column.on_click(self.start_run)
        self.new_column()
        settings = list(self.controls.values())
        self.panel = widgets.VBox([
            widgets.HBox([widgets.VBox(settings[:7]), widgets.VBox(settings[7:])]),
            widgets.HBox([self.view_column, self.run_down, self.rays_only]), self.caption,
            widgets.HBox([self.height, self.rays_shown, widgets.VBox([self.beam_caption, self.beam_shown]),
                          widgets.VBox([self.camera_caption, self.on_camera])])])

    def ray_views(self):
        """Return the picture of the ray views for this magnification and aperture, its axes and its red.

        The picture has a palette of colours, which makes its PNG six times faster to write than one
        of red, green and blue. The red of the height's line is one more colour of the palette.
        """
        key = (self.setting["magnification"], self.setting["hole_um"])
        if key not in self.ray_views_for:
            side = Figure(figsize=(10, 6), dpi=64)
            canvas = FigureCanvasAgg(side)
            views = draw_column(side, self.named, self.setting["hole_um"])
            canvas.draw()
            picture = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB").quantize(255)
            red = len(picture.getcolors())
            picture.putpalette(picture.getpalette()[:3 * red] + [255, 0, 0])
            self.ray_views_for[key] = picture, views, red
        return self.ray_views_for[key]

    def show(self, _=None):
        """Show the ray views with a red line at the slider's height, and the beam at that height."""
        z = float(HEIGHTS_FROM_BOTTOM[self.height.value])
        picture, half_width = image_at(self.after, z, self.rays_only.value)
        side_picture, views, red = self.ray_views()
        side_picture = side_picture.copy()
        view = views[0] if z < 0 else views[1]
        low, high = view.get_xlim()
        left, row = view.transData.transform((low, z))
        right, _ = view.transData.transform((high, 0.0))
        ImageDraw.Draw(side_picture).line([(left, side_picture.height - row), (right, side_picture.height - row)],
                                          fill=red, width=2)
        self.rays_shown.value = as_png(side_picture)
        self.beam_shown.value = as_png(picture)
        self.beam_caption.value = f"<b>Beam at z = {z * 1e3:.2f} mm</b>"
        above = [name for name, at in zip(["gun", *names], [source_z, *part_z]) if at <= z][-1]
        below = [name for name, at in zip([*names, SCREEN_NAME], [*part_z, camera_z])
                 if at > z or name == SCREEN_NAME][0]
        unit, scale = ("mm", 1e3) if half_width > 1e-3 else ("µm", 1e6)
        self.caption.value = (f"z = {z * 1e3:.3f} mm, between {above} and {below}. "
                              f"The image is {2 * half_width * scale:.3g} {unit} wide.")

    def show_camera(self, _=None):
        """Show the whole green screen for the current column, and the beam at the slider's height."""
        picture, _ = image_at(self.after, camera_z, self.rays_only.value, fixed_half_width=CAMERA_WIDTH / 2)
        self.on_camera.value = as_png(picture)
        width_mm = magnification_of[self.setting["magnification"]] * 100e-9 * 1e3
        self.camera_caption.value = (f"<b>Beam on {SCREEN_NAME}</b><br>120 mm wide. In focus, 100 nm of the "
                                     f"specimen are {width_mm:.1f} mm.")
        self.show()

    def new_column(self, _=None):
        """Build the column for the controls and carry the beamlets through it."""
        self.setting = {name: control.value * TO_SI.get(name, 1) for name, control in self.controls.items()}
        self.named = column_for(**self.setting)
        self.after = beam_after_each_part(beam, tuple(part for _, part in self.named))
        self.show_camera()

    def start_run(self, _=None):
        """Put the height at the gun and start the run down the column."""
        self.run_down.value = 0
        self.height.value = len(HEIGHTS_FROM_BOTTOM) - 1
        self.run_down.playing = True

    def follow_run(self, change):
        self.run_down.interval = SLOW_RUN_MS if change["new"] < SLOW_RUN_STEPS else RUN_MS
        self.height.value = len(HEIGHTS_FROM_BOTTOM) - 1 - change["new"]


HOLOGRAM_PIXELS, HOLOGRAM_PIXEL = 1024, 5e-6
READ_PIXELS = 256
hologram_camera = Detector(z=camera_z, pixel_size=(HOLOGRAM_PIXEL, HOLOGRAM_PIXEL),
                           shape=(HOLOGRAM_PIXELS, HOLOGRAM_PIXELS))


@jax.jit
def hologram_of(beam, column):
    """Return the intensity on the hologram camera for the beamlets from the gun and a column."""
    at_camera = run_to_end(beam, (*column, Plane(z=camera_z)))
    return jnp.abs(evaluate_gaussians(at_camera, hologram_camera, method="sparse", config=RENDER)) ** 2


def moved_by_kick():
    """Return how far (m, along x and y) the default kick of the wire moves a point of the image on the camera."""
    below_wire = tuple(part for part in column if part.z > BIPRISM_Z)
    from_wire = column_matrix((*below_wire, Plane(z=camera_z)), source_z=BIPRISM_Z, voltage=voltage)
    return DEFAULTS["kick"] * np.asarray(from_wire)[:2, 2]


def specimen_seen_on_camera():
    """Return the phase (rad) and log amplitude of the specimen at each read pixel, by first-order optics.

    A pixel sees the specimen through the side of the wire that holds the particles.
    """
    below_specimen = tuple(part for part in column if part.z > 0 and not isinstance(part, PhaseBiprism))
    from_specimen = column_matrix((*below_specimen, Plane(z=camera_z)), source_z=0.0, voltage=voltage)
    read_pixel = HOLOGRAM_PIXEL * HOLOGRAM_PIXELS / READ_PIXELS
    pixel_x = (np.arange(READ_PIXELS) - (READ_PIXELS - 1) / 2) * read_pixel
    # The image's rows run from the highest y to the lowest.
    on_camera_xy = np.stack(np.meshgrid(pixel_x, -pixel_x)) - moved_by_kick()[:, None, None]
    seen = np.einsum("ij,jhw->ihw", np.linalg.inv(np.asarray(from_specimen)[:2, :2]), on_camera_xy)
    points = np.stack([seen[1], seen[0]], axis=-1)
    return tuple(RegularGridInterpolator((sample_axis, sample_axis), a_map, bounds_error=False,
                                         fill_value=0.0)(points)
                 for a_map in (sample_phase, sample_log_amplitude))


def show_hologram():
    """Take a hologram at the default setting, read it with LiberTEM-holo and draw it beside the truth.

    The camera has 1024 by 1024 pixels of 5 µm, as the Gatan K3, at the height of the SightX.
    """
    without = tuple(no_specimen if name == "specimen" else part for name, part in named)
    hologram, empty_hologram = np.asarray(hologram_of(beam, column)), np.asarray(hologram_of(beam, without))
    # The two sidebands hold the particles' wave and its complex conjugate. Which one holds the wave
    # follows from the direction in which the kick moves the image.
    side = "lower" if moved_by_kick()[1] > 0 else "upper"
    sideband = HoloParams.from_hologram(empty_hologram, out_shape=(READ_PIXELS, READ_PIXELS), sb=side)
    empty_wave = reconstruct_hologram(empty_hologram, sideband)
    measured = reconstruct_hologram(hologram, sideband) / empty_wave
    true_phase, _ = specimen_seen_on_camera()
    at_centre = np.abs(empty_wave[READ_PIXELS // 2, READ_PIXELS // 2])
    band = binary_erosion(np.abs(empty_wave) > 0.5 * at_centre, iterations=10)
    phase_error = np.angle(measured * np.exp(-1j * true_phase))[band]
    print(f"phase read by LiberTEM-holo: rms error {np.sqrt(np.mean(phase_error**2)):.4f} rad, "
          f"for a largest phase of {true_phase[band].max():.2f} rad")
    extent = np.array([-1, 1, -1, 1]) * HOLOGRAM_PIXELS * HOLOGRAM_PIXEL * 1e3 / 2
    figure, grid = plt.subplots(2, 2, figsize=(11.5, 11), layout="constrained")
    middle = slice(HOLOGRAM_PIXELS // 2 - 24, HOLOGRAM_PIXELS // 2 + 24)
    pictures = (
        (hologram, "gray", "hologram on the camera", None, extent),
        (np.where(band, np.angle(measured), np.nan), "viridis", "phase from LiberTEM-holo (rad)", (0, 2.5),
         extent),
        (hologram[middle, middle], "gray", "fringes", None, None),
        (true_phase, "viridis", "phase of the specimen (rad)", (0, 2.5), extent))
    for axes, (picture, colours, title, limits, size) in zip(grid.ravel(), pictures):
        low, high = limits or (None, None)
        shown_picture = axes.imshow(picture, cmap=colours, extent=size, vmin=low, vmax=high)
        axes.set(title=title, xlabel="x on the camera (mm)" if size is not None else "pixel")
        if limits:
            figure.colorbar(shown_picture, ax=axes, shrink=0.8)
