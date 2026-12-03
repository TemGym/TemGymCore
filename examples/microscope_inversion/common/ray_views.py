"""Ray views of the alignments: TemGym draws the two sides of a test through the column.

The alignment consoles show these under the SightX. A test of an alignment has two sides, such as
the two ends of a wobble, or spot sizes 5 and 1. Red is one side, blue the other, and grey the
same at the right setting. The close view is the plane where
the test is read, mostly the specimen.
"""

import dataclasses
import io

import jax.numpy as jnp
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from simulated_neoarm import DRAWING, SPECIMEN_Z
from temgym_core.components import (
    ABCDTransfer,
    Deflector,
    Lens,
    Plane,
    PolePieceLens,
    SigmoidAperture,
)
from temgym_core.plotting import (
    legacy_beam_plot_params,
    plot_model,
    trace_ray_paths,
)
from temgym_core.ray import Ray

# The balance view: the overview runs from just above the deflector coils to the specimen. The rays
# are straight lines in the last ZOOM_L above the specimen (in L, the specimen-to-SightX length),
# below the objective's field. The close view shows ZOOM_UM above and below the specimen.
# The values are choices.
OVERVIEW_TOP_L, ZOOM_L, ZOOM_UM = -0.62, 0.004, 20.0
# The console's tables call ShiftBal "ShifBal".
CONSOLE_NAME = {"TiltBal": "TiltBal", "ShiftBal": "ShifBal"}
# The views draw the beam as the rays of a bundle of BUNDLE_RAYS rays that leave the gun's
# crossover and pass the condenser aperture. The count is a choice. Enough rays pass the hole to
# show the beam's centre.
BUNDLE_RAYS = 400

# The stigmator's close view shows this far above and below the specimen. With CL3 below its value
# the beam's foci lie there on the simulated NEOARM at X200k. The value is a choice.
STIGMATOR_ZOOM_UM = 2.0


def wobble_columns(scope, wobbler, kick, changed=None, through_objective=False):
    """Return a column for each side of the wobble, from the source to just below the specimen.

    The beam at +kick minus the beam at rest is itself a ray, since the column is linear. So each
    column has only the wobble's kicks. ``through_objective`` runs on to the back focal plane.
    """
    console = dict(scope.physical_setting().console) | (changed or {})

    def parts_drawn(change):
        values = dict(console)
        values[wobbler] = tuple(float(v) for v in np.asarray(values[wobbler]) + change)
        column, _, _, _ = scope.truth.whole_column(values, scope.beam_voltage_v())
        # The objective is two thin lenses, its field above and below the specimen.
        objective_below = [part for part in column if type(part) is Lens
                           and SPECIMEN_Z < float(part.z) < SPECIMEN_Z + ZOOM_L]
        above = [part for part in column if float(part.z) < SPECIMEN_Z]
        return above + objective_below if through_objective else above

    at_rest = parts_drawn(0 * kick)
    columns = []
    for change in (kick, -kick):
        column = []
        for part, rest in zip(parts_drawn(change), at_rest):
            if isinstance(part, Deflector):
                column.append(Deflector(z=part.z, def_x=part.def_x - rest.def_x,
                                        def_y=part.def_y - rest.def_y))
            elif isinstance(part, PolePieceLens):
                column.append(dataclasses.replace(part, x0=0.0, y0=0.0))
            elif not isinstance(part, SigmoidAperture):
                column.append(part)
        above = [part for part in column if float(part.z) < SPECIMEN_Z]
        below = column[len(above):]
        if below:
            back_focal_z = float(below[0].z) + float(below[0].focal_length)
            end = [Plane(z=back_focal_z), Plane(z=back_focal_z + ZOOM_L / 8)]
        else:
            end = [Plane(z=SPECIMEN_Z + ZOOM_L / 8)]
        # The planes below the specimen let the two sides continue past it.
        columns.append(above + [Plane(z=SPECIMEN_Z)] + below + end)
    return columns


def part_names(column, top_z):
    """Return a name for each part of the column below ``top_z``, and "" for the rest."""
    names, lenses = [], iter(("CL1", "CL3", "CM"))
    # CLA1 and CLA2 drive the same pair of coils.
    deflectors = iter(("SpotA", "CLA coils", "CLA coils"))
    for part in column:
        if isinstance(part, PolePieceLens):
            names.append(next(lenses))
        elif isinstance(part, Deflector):
            names.append(next(deflectors))
        elif isinstance(part, ABCDTransfer):
            names.append("corrector")
        elif isinstance(part, Lens):
            names.append("objective")
        elif isinstance(part, SigmoidAperture):
            names.append("aperture")
        else:
            names.append("")
        if float(part.z) < top_z:
            names[-1] = ""
    return names


def line_at(z, position, target_z):
    """Return a traced side's position (m) and slope at ``target_z``, from the stretch above it."""
    k = max(i for i in range(len(z) - 1) if z[i] < target_z)
    slope = (position[k + 1] - position[k]) / (z[k + 1] - z[k])
    return position[k] + slope * (target_z - z[k]), slope


def wobble_lines(columns, source, coordinate, target_z, seen_z):
    """Trace both sides of the wobble and return the crossings, the pivot and the two lines.

    Each line is a side's position and slope at ``target_z``, and at ``seen_z``.
    """
    lines, seen = [], []
    for column in columns:
        z, position = trace_ray_paths(column, source, ray_coordinate=coordinate)
        z, position = np.asarray(z), np.asarray(position)[:, 0]
        lines.append(line_at(z, position, target_z))
        seen.append(line_at(z, position, seen_z))
        if not lines[1:]:
            # The two sides are mirror images. They cross where the + side crosses the axis.
            # The first crossing is the coils' pivot, and each lens images it to the next.
            crossings = [z[k] - position[k] * (z[k + 1] - z[k]) / (position[k + 1] - position[k])
                         for k in range(len(z) - 1)
                         if position[k] * position[k + 1] < 0 and z[k] > OVERVIEW_TOP_L]
    gap = lines[0][0] - lines[1][0]
    slope_gap = lines[0][1] - lines[1][1]
    pivot_z = target_z - gap / slope_gap if slope_gap != 0 else np.inf
    return crossings, pivot_z, lines, seen


def pivot_place(pivot_z, target_z, target):
    """Return in words how far the pivot point is from the ``target`` plane."""
    if not np.isfinite(pivot_z):
        return "nowhere: the two sides are parallel"
    distance_m = (pivot_z - target_z) * DRAWING["Screen"]
    side = "below" if distance_m > 0 else "above"
    if abs(distance_m) < 1e-3:
        return f"{abs(distance_m) * 1e6:.1f} um {side} the {target}"
    return f"{abs(distance_m) * 1e3:.1f} mm {side} the {target}"


def pivot_background(scope, balance, wobbler, kick, coordinate, right_dac, source):
    """Return the lenses, scales, labels and grey sides of the pivot picture, which stay.

    The figure is drawn once. ``region`` keeps that drawing, so a later picture draws only the
    red and blue sides over it.
    """
    shift = balance == "ShiftBal"
    right_columns = wobble_columns(scope, wobbler, kick, {CONSOLE_NAME[balance]: right_dac},
                                   through_objective=shift)
    mm = DRAWING["Screen"] * 1e3
    if not shift:
        # The beam tilts on the specimen without a shift when the pivot is on the specimen.
        target, target_z, seen_z = "specimen", SPECIMEN_Z, SPECIMEN_Z
        half_l = ZOOM_UM / (mm * 1e3)
        close_top, close_bottom = SPECIMEN_Z - half_l, SPECIMEN_Z + half_l
        close_title = f"{2 * ZOOM_UM:.0f} um around the specimen"
        close_ticks = {"specimen": SPECIMEN_Z}
    else:
        # The beam shifts on the specimen without a tilt when the two sides leave it parallel.
        # They do so when they cross at the objective's front focal plane. Then they meet again
        # at its back focal plane, which the SightX shows in DIFF, and the spot stays still.
        prefield = next(part for part in right_columns[0] if type(part) is Lens)
        cm_z = max(float(part.z) for part in right_columns[0]
                   if isinstance(part, PolePieceLens) and float(part.z) < SPECIMEN_Z)
        target = "objective's front focal plane"
        target_z = float(prefield.z) - float(prefield.focal_length)
        seen_z = float(right_columns[0][-2].z)
        close_top, close_bottom = cm_z - ZOOM_L, float(right_columns[0][-1].z)
        close_title = "from CM to the back focal plane"
        close_ticks = {"CM": cm_z, "front focal plane": target_z, "back focal plane": seen_z}
    right_crossings, right_pivot_z, right_lines, _ = wobble_lines(
        right_columns, source, coordinate, target_z, seen_z)
    figure = Figure(figsize=(10, 6), dpi=80)
    canvas = FigureCanvasAgg(figure)
    overview, zoom = figure.subplots(1, 2)
    # plot_model draws each lens as wide as the rays through it, so it is called once. Lenses and
    # scales follow the right balance, so they change with the wobble's amplitude only. Without
    # names, plot_model shows class names.
    for ax in (overview, zoom):
        plot_model(right_columns[0], rays=source, ax=ax, ray_coordinate=coordinate,
                   component_labels=[""] * len(right_columns[0]),
                   plot_params=legacy_beam_plot_params(ray_alpha=0.0, solid_beam=False,
                                                       component_lw=2.5))
        for z in {target_z, seen_z}:
            ax.axhline(z, color="black", linewidth=1)
    # The two coils share one name, so their tick sits halfway between them.
    heights = {}
    for part, name in zip(right_columns[0], part_names(right_columns[0], OVERVIEW_TOP_L)):
        if name:
            heights.setdefault(name, []).append(float(part.z))
    overview.set_yticks([np.mean(z) for z in heights.values()], list(heights))
    overview.set_ylim(max(SPECIMEN_Z + ZOOM_L, float(right_columns[0][-1].z)), OVERVIEW_TOP_L)
    z, position = trace_ray_paths(right_columns[0], source, ray_coordinate=coordinate)
    shown = np.asarray(z) > OVERVIEW_TOP_L
    widest = np.abs(np.asarray(position)[:, 0][shown]).max()
    overview.set_xlim(-1.5 * widest, 1.5 * widest)
    overview.xaxis.set_major_formatter(lambda x, _: f"{x * 1e6:g}")
    overview.set_xlabel("across the axis (um)")
    reach = abs(right_lines[0][1]) * max(target_z - close_top, close_bottom - target_z) * 1.5
    zoom.set_xlim(-reach, reach)
    zoom.set_ylim(close_bottom, close_top)
    zoom.set_yticks(list(close_ticks.values()), list(close_ticks))
    zoom.set_title(close_title, fontsize=10)
    nm = reach < 1e-6
    zoom.xaxis.set_major_formatter(lambda x, _: f"{x * (1e9 if nm else 1e6):g}")
    zoom.set_xlabel(f"across the axis ({'nm' if nm else 'um'})")
    overview.set_title(f"the {wobbler} wobble through the column", fontsize=10)
    figure.subplots_adjust(left=0.1, right=0.97, top=0.93, bottom=0.23, wspace=0.45)
    canvas.draw()
    return dict(
        figure=figure, canvas=canvas, region=canvas.copy_from_bbox(figure.bbox),
        overview=overview, zoom=zoom, shift=shift, target=target, target_z=target_z, seen_z=seen_z,
        mm=mm, right_columns=right_columns, right_crossings=right_crossings,
        right_pivot_z=right_pivot_z, right_lines=right_lines, close_top=close_top,
        close_bottom=close_bottom,
    )


def pivot_picture(scope, balance, wobbler, kick, coordinate, right_dac, show_answer=False,
                  background=None):
    """Return a PNG of the wobble's two sides with the pivot, and the background for the next call.

    ``background`` from the last call makes the drawing fast. ``right_dac`` is the right balance,
    and ``show_answer`` draws it in grey.
    """
    source = Ray(x=jnp.zeros(1), y=jnp.zeros(1), dx=jnp.zeros(1), dy=jnp.zeros(1),
                 z=jnp.full(1, float(DRAWING["Source"] / DRAWING["Screen"])),
                 pathlength=jnp.zeros(1), voltage=jnp.full(1, scope.beam_voltage_v()))
    if background is None:
        background = pivot_background(scope, balance, wobbler, kick, coordinate, right_dac, source)
    b = background
    overview, zoom, target_z, seen_z = b["overview"], b["zoom"], b["target_z"], b["seen_z"]
    columns = wobble_columns(scope, wobbler, kick, through_objective=b["shift"])
    crossings, pivot_z, lines, seen = wobble_lines(columns, source, coordinate, target_z, seen_z)
    mm = b["mm"]
    artists = []
    if show_answer:
        # The grey sides go first, so the red and blue sides of the present balance lie on top.
        for column in b["right_columns"]:
            z, position = trace_with_lens_planes(column, source, coordinate)
            artists += [ax.plot(position[:, 0], z, color="0.65", linewidth=1.6)[0]
                        for ax in (overview, zoom)]
    for column, colour in zip(columns, ("tab:red", "tab:blue")):
        z, position = trace_with_lens_planes(column, source, coordinate)
        artists += [ax.plot(position[:, 0], z, color=colour, linewidth=1.6)[0]
                    for ax in (overview, zoom)]
    artists += overview.plot(np.zeros(len(crossings)), crossings, "o", color="tab:orange",
                             markersize=7)
    # The crossings near the specimen are in the close view.
    for z in crossings:
        if abs(z - SPECIMEN_Z) > 2 * ZOOM_L:
            artists.append(overview.text(
                1.02, z, f"{(z - SPECIMEN_Z) * mm:.0f} mm", color="tab:orange", fontsize=8,
                va="center", transform=overview.get_yaxis_transform(), clip_on=False))
    if np.isfinite(pivot_z):
        artists += zoom.plot([lines[0][0] + lines[0][1] * (pivot_z - target_z)], [pivot_z], "o",
                             color="tab:orange", markersize=9)
    apart_m = abs(seen[0][0] - seen[1][0])
    if not b["shift"]:
        gap = f"The two sides land {apart_m * 1e9:.1f} nm apart on it."
    else:
        gap = f"The two sides meet {apart_m * 1e6:.2f} um apart at the back focal plane."
    results = ["Orange: the pivot point and its images. "
               f"The pivot is {pivot_place(pivot_z, target_z, b['target'])}.", gap]
    if show_answer:
        artists += overview.plot(np.zeros(len(b["right_crossings"])), b["right_crossings"], "o",
                                 markerfacecolor="none", color="0.45", markersize=10)
        if np.isfinite(b["right_pivot_z"]):
            artists += zoom.plot([b["right_lines"][0][0]], [b["right_pivot_z"]], "o",
                                 markerfacecolor="none", color="0.45", markersize=12)
        results.append(f"Grey: the right {balance}. "
                       f"Its pivot is {pivot_place(b['right_pivot_z'], target_z, b['target'])}.")
    artists.append(b["figure"].text(0.5, 0.02, "\n".join(results), ha="center", fontsize=10))
    return draw_over(background, artists), background


def draw_over(background, artists):
    """Return a PNG of ``artists`` drawn over the background's kept drawing. Remove them after.

    The PNG is stored with little compression, which is several times faster to make.
    """
    canvas = background["canvas"]
    canvas.restore_region(background["region"])
    for artist in artists:
        (artist.axes or background["figure"]).draw_artist(artist)
    image = Image.fromarray(np.asarray(canvas.buffer_rgba()))
    png = io.BytesIO()
    image.save(png, format="PNG", compress_level=1)
    for artist in artists:
        artist.remove()
    return png.getvalue()


def kept_or_made(background, name, key, make):
    """Return what ``make()`` gave for ``key`` and the background keeps as ``name``, or make it.

    The right sides depend on every value but the one the test adjusts, so they stay while it
    changes.
    """
    kept = background.get(name)
    if kept is None or kept[0] != key:
        kept = background[name] = (key, make())
    return kept[1]


def values_key(console, adjusted):
    """Return a key of the console's values, without the ``adjusted`` ones."""
    return repr(sorted((name, value) for name, value in console.items() if name not in adjusted))


def column_to_specimen(scope, console):
    """Return the column from the source to just below the specimen, the source's z and the beam.

    The beam is its mean (x, y, dx, dy) and covariance at the source, as whole_column gives them.
    """
    column, source_z, mean, covariance = scope.truth.whole_column(console, scope.beam_voltage_v())
    parts = [part for part in column if float(part.z) < SPECIMEN_Z]
    end = [Plane(z=SPECIMEN_Z), Plane(z=SPECIMEN_Z + ZOOM_L / 8)]
    return parts + end, float(source_z), np.asarray(mean), np.asarray(covariance)


def rays_from(source_z, starts, voltage_v):
    """Return TemGym rays that leave the source with these rows of (x, y, dx, dy)."""
    starts = np.atleast_2d(np.asarray(starts, float))
    count = len(starts)
    return Ray(x=jnp.asarray(starts[:, 0]), y=jnp.asarray(starts[:, 1]),
               dx=jnp.asarray(starts[:, 2]), dy=jnp.asarray(starts[:, 3]),
               z=jnp.full(count, source_z), pathlength=jnp.zeros(count),
               voltage=jnp.full(count, voltage_v))


def position_at(z, position, at_z):
    """Return each traced ray's position (m) at ``at_z``, between the traced points."""
    return np.array([np.interp(at_z, z, position[:, k]) for k in range(position.shape[1])])


# The parts that the two-sides views name. Others sit too close together to label.
NAMED_PARTS = ("CL1", "SpotA", "CL3", "CM", "objective")


def trace(column, rays, coordinate="x_rot"):
    """Return TemGym's traced paths of ``rays``: z (L) and position (m) at each step."""
    z, position = trace_ray_paths(column, rays, ray_coordinate=coordinate)
    return np.asarray(z), np.asarray(position)


def trace_with_lens_planes(column, rays, coordinate="x_rot"):
    """Return z (L) and position (m) of the paths to draw, with each pole piece lens as a jump.

    A ray jumps in z between the two principal planes, at the same distance from the axis. A break
    stands between them when the second plane lies before the first.
    """
    z, position = trace(column, rays, coordinate)
    voltage_v = float(np.mean(np.asarray(rays.voltage)))
    out_z, out_position = [z[0]], [position[0]]
    for i, part in enumerate(column):
        before, entrance, leave, after = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        if not isinstance(part, PolePieceLens):
            out_z += [z[entrance], z[leave]]
            out_position += [position[entrance], position[leave]]
            continue
        first, second = (float(plane) for plane in part.principal_planes(voltage_v))
        slope_in = (position[entrance] - position[before]) / (z[entrance] - z[before])
        at_first = position[before] + slope_in * (first - z[before])
        if after < len(z):
            slope_out = (position[after] - position[leave]) / (z[after] - z[leave])
        else:
            slope_out = 0.0 * position[leave]
        at_second = position[leave] + slope_out * (second - z[leave])
        out_z.append(first)
        out_position.append(at_first)
        if second < first:
            out_z.append(first)
            out_position.append(np.full_like(at_first, np.nan))
        out_z.append(second)
        out_position.append(at_second)
    return np.array(out_z), np.array(out_position)


def draw_side(ax, z, position, colour):
    """Draw a side as a band between its rays, with the mean ray (the last column) as a line.

    The band is the lowest and highest ray at each step. It narrows at a crossover. Return the
    artists.
    """
    rays = position[:, :-1]
    gap = np.isnan(rays).all(axis=1)
    lowest = np.where(gap, np.nan, np.nanmin(np.where(gap[:, None], 0.0, rays), axis=1))
    highest = np.where(gap, np.nan, np.nanmax(np.where(gap[:, None], 0.0, rays), axis=1))
    return [
        ax.fill_betweenx(z, lowest, highest, color=colour, alpha=0.25, linewidth=0),
        *ax.plot(np.column_stack([lowest, highest]), z[:, None], color=colour, linewidth=0.8,
                 alpha=0.7),
        *ax.plot(position[:, -1], z, color=colour, linewidth=1.4, zorder=3),
    ]


def sides_background(parts, traced, close, named):
    """Return the parts, scales and labels of the two-sides picture, which stay, drawn once.

    The scales hold all four sides of ``traced``. ``region`` keeps the drawing.
    """
    centre_z, half_l, close_title, close_ticks = close
    top_z = float(parts[1].z[0])
    widest = max(np.abs(position).max() for z, position in traced)
    nearest = max(np.abs(position_at(z, position, centre_z + side * half_l)).max()
                  for z, position in traced for side in (-1, 1))
    scales = (1.5 * widest, 1.5 * nearest + 1e-12)
    figure = Figure(figsize=(10, 6), dpi=80)
    canvas = FigureCanvasAgg(figure)
    overview, zoom = figure.subplots(1, 2)
    # plot_model draws the parts once, each lens as wide as the right sides' rays through it.
    # Without names it shows class names.
    column, rays = parts
    for ax in (overview, zoom):
        plot_model(column, rays=rays, ax=ax, ray_coordinate="x_rot",
                   component_labels=[""] * len(column),
                   plot_params=legacy_beam_plot_params(ray_alpha=0.0, solid_beam=False,
                                                    component_lw=2.5))
        for z in close_ticks.values():
            ax.axhline(z, color="black", linewidth=1)
    heights = {}
    for part, name in zip(column, part_names(column, top_z)):
        if name in named:
            heights.setdefault(name, []).append(float(part.z))
    overview.set_yticks([np.mean(z) for z in heights.values()], list(heights))
    overview.set_ylim(SPECIMEN_Z + ZOOM_L, top_z)
    overview.set_xlim(-scales[0], scales[0])
    overview.xaxis.set_major_formatter(lambda x, _: f"{x * 1e6:g}")
    overview.set_xlabel("across the axis (um)")
    overview.set_title("from the gun's crossover to the specimen", fontsize=10)
    zoom.set_ylim(centre_z + half_l, centre_z - half_l)
    zoom.set_xlim(-scales[1], scales[1])
    zoom.set_yticks(list(close_ticks.values()), list(close_ticks))
    nm = scales[1] < 1e-6
    zoom.xaxis.set_major_formatter(lambda x, _: f"{x * (1e9 if nm else 1e6):g}")
    zoom.set_xlabel(f"across the axis ({'nm' if nm else 'um'})")
    zoom.set_title(close_title, fontsize=10)
    figure.subplots_adjust(left=0.13, right=0.97, top=0.93, bottom=0.23, wspace=0.45)
    canvas.draw()
    return dict(figure=figure, canvas=canvas, region=canvas.copy_from_bbox(figure.bbox),
                overview=overview, zoom=zoom)


def sides_picture(parts, traced, drawn_paths, show_answer, close, results, background,
                  named=NAMED_PARTS, marks=()):
    """Return a PNG of a test's two sides, red, blue, then the right ones, and the background.

    ``traced`` and ``drawn_paths`` (from trace_with_lens_planes) hold the four sides. ``close`` is
    the close view (centre z, half height in L, title, ticks). Later calls draw over the first.
    """
    if "figure" not in background:
        background.update(sides_background(parts, traced, close, named))
    overview, zoom = background["overview"], background["zoom"]
    drawn = [(drawn_paths[:2], ("tab:red", "tab:blue"))]
    if show_answer:
        # The grey sides go first, so the red and blue sides lie on top.
        drawn.insert(0, (drawn_paths[2:], ("0.65", "0.65")))
    artists = []
    for ax in (overview, zoom):
        for pair, colours in drawn:
            for (z, position), colour in zip(pair, colours):
                artists += draw_side(ax, z, position, colour)
    for x, z, colour in marks:
        artists += zoom.plot([x], [z], "o", color=colour, markersize=8)
    artists.append(background["figure"].text(0.5, 0.02, "\n".join(results), ha="center",
                                             fontsize=10))
    return draw_over(background, artists), background


def beam_rays(column, source_z, mean, covariance, voltage_v):
    """Return the rays of the beam that pass the condenser aperture, and the mean ray last.

    The same bundle is traced at each drawing, so that a change on the screen is a change of the
    column.
    """
    starts = np.random.default_rng(0).multivariate_normal(mean, covariance, BUNDLE_RAYS)
    aperture = next(part for part in column if isinstance(part, SigmoidAperture))
    rays = rays_from(source_z, starts, voltage_v)
    at_aperture = [position_at(*trace(column, rays, axis), float(aperture.z))
                   for axis in ("x", "y")]
    through = np.hypot(at_aperture[0] - float(aperture.x0),
                       at_aperture[1] - float(aperture.y0)) < float(aperture.radius)
    return rays_from(source_z, np.vstack([starts[through], mean]), voltage_v)


def spot_values(scope, spot):
    """Return the values that spot size ``spot`` (PyJEM's index) sets: CL1, CL3, CM and SpotA.

    The simulated NEOARM keeps the SpotA of the spot size set now in its deflectors. It copies it
    to its spot table only when the spot size changes.
    """
    deflectors = scope.spot_deflectors.get(spot, {})
    if spot == scope.spot:
        deflectors = {name: scope.deflectors[name] for name in deflectors}
    return scope.spot_table[spot] | {name: tuple(value) for name, value in deflectors.items()}


def gun_picture(scope, test, right_gun, show_answer, background, cl3_dac_by_spot=None,
                spots=(4, 0)):
    """Return a PNG of the beam's centre for the two sides of a gun test, and the background.

    ``test`` is "anode wobbler" or "spot sizes". ``right_gun`` holds the right GunA1 and GunA2.
    ``cl3_dac_by_spot`` holds the CL3 of the two ``spots`` (PyJEM's index) for "spot sizes".
    """
    background = {} if background is None else background
    voltage_v = scope.beam_voltage_v()
    console = dict(scope.physical_setting().console)

    def sides_for(values):
        """Return the parts, the traced paths and the paths to draw of the test's two sides."""
        if test == "anode wobbler":
            settings = [values | {"A2Wobble": 1.0}, values | {"A2Wobble": -1.0}]
        else:
            settings = [values | spot_values(scope, spot) | {"CL3": cl3_dac_by_spot[spot]}
                        for spot in spots]
        parts, traced, drawn_paths = [], [], []
        for setting in settings:
            column, source_z, mean, covariance = column_to_specimen(scope, setting)
            middle = rays_from(source_z, mean, voltage_v)
            parts.append((column, middle))
            traced.append(trace(column, middle))
            drawn_paths.append(trace_with_lens_planes(
                column, beam_rays(column, source_z, mean, covariance, voltage_v)))
        return parts[0], traced, drawn_paths

    parts, traced, drawn_paths = sides_for(console)
    # Without a right gun, as in the spot alignment, the right sides are the sides themselves.
    right_parts, right_traced, right_drawn = (parts, traced, drawn_paths) if not right_gun else (
        kept_or_made(background, "right sides", values_key(console, right_gun),
                     lambda: sides_for(console | right_gun)))
    _, _, mean, _ = column_to_specimen(scope, console | {"A2Wobble": 0.0})
    ends = [position_at(z, position, SPECIMEN_Z)[0] for z, position in traced]
    names = ("the anode wobbler's two sides" if test == "anode wobbler"
             else f"spot size {spots[0] + 1} (red) and spot size {spots[1] + 1} (blue)")
    # The beam's middle runs from the crossover through the condenser aperture's centre.
    results = [
        f"The crossover sits {np.hypot(*mean[:2]) * 1e6:.1f} um off the axis.",
        f"With {names} the beam lands {abs(ends[0] - ends[1]) * 1e9:.1f} nm apart on the "
        "specimen.",
    ]
    if show_answer:
        results.append("Grey: the right gun.")
    close = (SPECIMEN_Z, ZOOM_UM / (DRAWING["Screen"] * 1e6),
             f"{2 * ZOOM_UM:.0f} um around the specimen", {"specimen": SPECIMEN_Z})
    return sides_picture(right_parts, traced + right_traced, drawn_paths + right_drawn,
                         show_answer, close, results, background)


def aperture_picture(scope, cl3_step_dac, right_position, show_answer, background):
    """Return a PNG of the beam through the aperture, CL3 below and above, and the background.

    A bundle of rays leaves the crossover. The rays that miss the hole stop there. ``cl3_step_dac``
    is how far CL3 goes each way, ``right_position`` the right Apt3 position (x, y).
    """
    background = {} if background is None else background
    voltage_v = scope.beam_voltage_v()
    console = dict(scope.physical_setting().console)
    hole = console["CondenserAperture"][0]

    def sides_at(position):
        """Return the parts, paths, paths to draw, centres and rays through, at ``position``."""
        paths, drawn_paths, centres, passed = [], [], [], []
        for step in (-cl3_step_dac, cl3_step_dac):
            setting = console | {"CL3": console["CL3"] + step,
                                 "CondenserAperture": (hole, *position)}
            column, source_z, mean, covariance = column_to_specimen(scope, setting)
            # The same bundle at each drawing, so that a change on the screen is a change of the
            # column.
            starts = np.random.default_rng(0).multivariate_normal(mean, covariance, BUNDLE_RAYS)
            aperture = next(part for part in column if isinstance(part, SigmoidAperture))
            rays = rays_from(source_z, starts, voltage_v)
            at_aperture = [position_at(*trace(column, rays, axis), float(aperture.z))
                           for axis in ("x", "y")]
            through = np.hypot(at_aperture[0] - float(aperture.x0),
                               at_aperture[1] - float(aperture.y0)) < float(aperture.radius)
            rays = rays_from(source_z, starts[through], voltage_v)
            paths.append(trace(column, rays))
            with_mean = rays_from(source_z, np.vstack([starts[through], mean]), voltage_v)
            drawn_paths.append(trace_with_lens_planes(column, with_mean))
            centres.append(position_at(*paths[-1], SPECIMEN_Z).mean())
            passed.append(through.sum())
        return (column, rays), paths, drawn_paths, centres, passed

    _, paths, drawn_paths, centres, passed = sides_at(console["CondenserAperture"][1:])
    right_parts, right_paths, right_drawn, _, _ = kept_or_made(
        background, "right sides", values_key(console, ("CondenserAperture",)) + repr(hole),
        lambda: sides_at(right_position))
    move_nm = abs(centres[1] - centres[0]) * 1e9
    results = [
        f"Red: CL3 {cl3_step_dac} below its value, blue: above. The hole lets {passed[0]} and "
        f"{passed[1]} of {BUNDLE_RAYS} rays through.",
        f"Through the crossover the beam's centre moves {move_nm:.1f} nm on the specimen.",
    ]
    if show_answer:
        results.append("Grey: the aperture at its right position.")
    marks = [(centres[0], SPECIMEN_Z, "tab:red"), (centres[1], SPECIMEN_Z, "tab:blue")]
    close = (SPECIMEN_Z, ZOOM_UM / (DRAWING["Screen"] * 1e6),
             f"{2 * ZOOM_UM:.0f} um around the specimen", {"specimen": SPECIMEN_Z})
    named = NAMED_PARTS + ("aperture",)
    return sides_picture(right_parts, paths + right_paths, drawn_paths + right_drawn,
                         show_answer, close, results, background, named, marks)


def stigmator_picture(scope, cl3_under_dac, right_cls, show_answer, background):
    """Return a PNG of the beam's two line foci with CL3 below its value, and the background.

    A ring of rays finds the spot's long and short axes at the specimen. A fan along each axis is
    drawn in its own direction: red along one, blue along the other. They focus at two heights.
    """
    background = {} if background is None else background
    voltage_v = scope.beam_voltage_v()
    console = dict(scope.physical_setting().console)
    console["CL3"] = console["CL3"] - cl3_under_dac
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)

    def fans_with(cls):
        """Return the parts, the paths, the paths to draw and the foci of both fans."""
        column, source_z, mean, covariance = column_to_specimen(scope, console | {"CLs": cls})
        spread = np.sqrt(covariance[2, 2])
        ring = mean + spread * np.column_stack(
            [0 * angles, 0 * angles, np.cos(angles), np.sin(angles)])
        rays = rays_from(source_z, ring, voltage_v)
        at_specimen = np.column_stack(
            [position_at(*trace(column, rays, axis), SPECIMEN_Z) for axis in ("x_rot", "y_rot")])
        _, axes = np.linalg.eigh(np.cov(at_specimen.T))
        traced, drawn_paths, foci = [], [], []
        for axis in axes.T:
            fan = mean + spread * np.outer([-1.0, 1.0, 0.0], [0, 0, *axis])
            rays = rays_from(source_z, fan, voltage_v)
            (z, x), (_, y) = trace(column, rays, "x_rot"), trace(column, rays, "y_rot")
            along = x * axis[0] + y * axis[1]
            traced.append((z, along))
            (z_drawn, x_drawn), (_, y_drawn) = (
                trace_with_lens_planes(column, rays, "x_rot"),
                trace_with_lens_planes(column, rays, "y_rot"))
            drawn_paths.append((z_drawn, x_drawn * axis[0] + y_drawn * axis[1]))
            # Below the objective's field the two rays of a fan are straight lines. They cross
            # at the fan's focus.
            here = [line_at(z, along[:, k], SPECIMEN_Z) for k in range(2)]
            foci.append(SPECIMEN_Z - (here[0][0] - here[1][0]) / (here[0][1] - here[1][1]))
        return (column, rays), traced, drawn_paths, foci

    _, traced, drawn_paths, foci = fans_with(console["CLs"])
    right_parts, right_traced, right_drawn, _ = kept_or_made(
        background, "right sides", values_key(console, ("CLs",)), lambda: fans_with(right_cls))
    apart_um = abs(foci[0] - foci[1]) * DRAWING["Screen"] * 1e6
    results = [
        f"With CL3 {cl3_under_dac} below its value, the beam focuses along its two axes "
        f"{apart_um:.1f} um apart.",
        "The spot is round where the red and the blue fan focus together.",
    ]
    if show_answer:
        results.append("Grey: the right CLs.")
    marks = [(0.0, foci[0], "tab:red"), (0.0, foci[1], "tab:blue")]
    close = (SPECIMEN_Z, STIGMATOR_ZOOM_UM / (DRAWING["Screen"] * 1e6),
             f"{2 * STIGMATOR_ZOOM_UM:.0f} um around the specimen", {"specimen": SPECIMEN_Z})
    return sides_picture(right_parts, traced + right_traced, drawn_paths + right_drawn,
                         show_answer, close, results, background, marks=marks)
