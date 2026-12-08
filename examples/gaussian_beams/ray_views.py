"""Ray views of a column: TemGym draws the parts, and the beam is a band between its rays.

The functions come from `examples/microscope_inversion/common/ray_views.py` of the NEOARM work,
where the alignment consoles use them. These are the ones that do not need the simulated NEOARM.
Lengths are in metres here.
"""

import jax.numpy as jnp
import numpy as np

from temgym_core.plotting import legacy_beam_plot_params, plot_model, trace_ray_paths
from temgym_core.ray import Ray


def rays_from(source_z, starts, voltage_v):
    """Return TemGym rays that leave the height ``source_z`` (m) with rows of (x, y, dx, dy)."""
    starts = np.atleast_2d(np.asarray(starts, float))
    count = len(starts)
    return Ray(x=jnp.asarray(starts[:, 0]), y=jnp.asarray(starts[:, 1]),
               dx=jnp.asarray(starts[:, 2]), dy=jnp.asarray(starts[:, 3]),
               z=jnp.full(count, source_z), pathlength=jnp.zeros(count),
               voltage=jnp.full(count, voltage_v))


def trace(column, rays, coordinate="x"):
    """Return TemGym's traced paths of ``rays``: z (m) and position (m) at each step."""
    z, position = trace_ray_paths(column, rays, ray_coordinate=coordinate)
    return np.asarray(z), np.asarray(position)


def draw_side(ax, z, position, colour):
    """Draw a beam as a band between its rays, with the mean ray (the last column) as a line.

    The band is the lowest and highest ray at each step. It narrows at a crossover. Return the
    artists.
    """
    rays = position[:, :-1]
    lowest, highest = rays.min(axis=1), rays.max(axis=1)
    return [
        ax.fill_betweenx(z, lowest, highest, color=colour, alpha=0.25, linewidth=0),
        *ax.plot(np.column_stack([lowest, highest]), z[:, None], color=colour, linewidth=0.8,
                 alpha=0.7),
        *ax.plot(position[:, -1], z, color=colour, linewidth=1.4, zorder=3),
    ]


def draw_parts(ax, column, names, rays, half_width):
    """Draw the parts of ``column`` on ``ax`` with z down the page, and name them on the left.

    ``half_width`` (m) is the half width of the view. Each lens is drawn 0.4 times as wide as the
    view, whatever the width of ``rays``. An empty name leaves a part without a label.
    """
    plot_model(column, rays=rays, ax=ax, ray_coordinate="x", component_labels=[""] * len(column),
               plot_params=legacy_beam_plot_params(ray_alpha=0.0, solid_beam=False, fill_alpha=0.0,
                                                component_lw=2.5, fixed_xmax=0.4 * half_width))
    heights = {}
    for part, name in zip(column, names):
        if name:
            heights.setdefault(name, []).append(float(part.z))
    ax.set_yticks([np.mean(z) for z in heights.values()], list(heights))
    ax.set_xlim(-half_width, half_width)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x * 1e6:g}")
    ax.set_xlabel("across the axis (um)")
