from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence, Tuple

import numpy as np

try:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
except ImportError as error:  # matplotlib is an optional extra
    raise ImportError(
        "Plotting needs matplotlib: pip install 'temgym-core[plot]'."
    ) from error

from .components import (
    ABCDTransfer,
    Component,
    DeflectionBiprism,
    Deflector,
    Detector,
    DoubleDeflector,
    ElectromagneticLens,
    GlaserLens,
    HardEdgeSolenoid,
    Lens,
    PhaseBiprism,
    PolePieceLens,
    SigmoidAperture,
)
from .ray import Ray
from .run import run_iter_vmapped


@dataclass
class PlotParams:
    figsize: Tuple[float, float] = (9.0, 5.0)
    extent_scale: float = 0.7
    label_fontsize: int = 11
    font_family: str = "DejaVu Sans"
    text_color: str = "black"
    tick_color: str = "black"
    figure_facecolor: str = "white"
    axes_facecolor: str = "white"
    grid_major_color: str = "lightgrey"
    grid_minor_color: str = "#EEEEEE"
    grid_major_ls: str = "--"
    grid_minor_ls: str = ":"
    grid_major_lw: float = 0.5
    grid_minor_lw: float = 0.5
    ray_color: str = "tab:blue"
    ray_lw: float = 1.2
    ray_alpha: float = 0.8
    interior_ray_lw: float = 0.7
    interior_ray_alpha: float = 0.25
    center_ray_lw: float = 1.0
    center_ray_alpha: float = 0.45
    fill_color: str = "#87cefa"  # light sky blue
    fill_alpha: float = 0.20
    edge_lw: float = 1.8
    solid_beam: bool = False
    component_lw: float = 3.0
    x_padding_frac: float = 0.0
    fixed_xmax: float | None = None
    component_half_width_frac: float = 0.02
    label_gap_frac: float = 0.04
    label_right_pad_frac: float = 0.35
    show_side_guides: bool = False
    side_guide_color: str = "#D9D9D9"
    side_guide_lw: float = 1.0
    side_guide_ls: str = "--"
    side_guide_alpha: float = 0.9
    lens_height: float = 1e-5  # relative to figure height
    auto_lens_height: bool = False
    lens_height_frac: float = 0.03
    biprism_radius: float = 1e-7  # radius of circle to draw biprism
    solution_waist_color: str = "tab:red"
    solution_divergence_color: str = "tab:green"
    solution_ray_lw: float = 2.0
    solution_ray_alpha: float = 0.95
    solution_ray_ls: str = "-"


def legacy_beam_plot_params(**overrides) -> PlotParams:
    """Return a pre-tuned dark plotting style with solid beam rendering."""
    params = PlotParams(
        figsize=(6.0, 10.0),
        extent_scale=0.80,
        label_fontsize=12,
        font_family="DejaVu Sans",
        text_color="black",
        tick_color="black",
        figure_facecolor="white",
        axes_facecolor="white",
        grid_major_color="black",
        grid_minor_color="black",
        ray_color="black",
        ray_lw=0.65,
        ray_alpha=0.28,
        interior_ray_lw=0.65,
        interior_ray_alpha=0.30,
        center_ray_lw=1.0,
        center_ray_alpha=0.50,
        fill_color="#43C78E",
        fill_alpha=0.50,
        edge_lw=1.5,
        solid_beam=True,
        component_lw=6.0,
        x_padding_frac=0.20,
        component_half_width_frac=0.92,
        label_gap_frac=0.04,
        label_right_pad_frac=0.42,
        show_side_guides=True,
        side_guide_color="#DFE4EA",
        side_guide_lw=1.1,
        side_guide_ls="--",
        side_guide_alpha=0.85,
        lens_height=1e-5,
        auto_lens_height=True,
        lens_height_frac=0.03,
    )
    unknown = set(overrides) - set(PlotParams.__dataclass_fields__)
    if unknown:
        unknown_fmt = ", ".join(sorted(unknown))
        raise TypeError(f"Unknown PlotParams override(s): {unknown_fmt}")
    return replace(params, **overrides)


def _as_name(obj: object) -> str:
    return type(obj).__name__


def _detector_half_width_x(detector: Detector) -> float:
    # Detector is ShapeYX / ScaleYX, i.e. (y, x). Width in x uses index 1.
    try:
        return float(detector.pixel_size[1] * detector.shape[1] / 2.0)
    except Exception:
        return float(detector.pixel_size[0] * detector.shape[0] / 2.0)


def _detector_half_width_y(detector: Detector) -> float:
    # Detector is ShapeYX / ScaleYX, i.e. (y, x). Height in y uses index 0.
    try:
        return float(detector.pixel_size[0] * detector.shape[0] / 2.0)
    except Exception:
        return float(detector.pixel_size[1] * detector.shape[1] / 2.0)


def _detector_radius(detector: Detector) -> float:
    return float(np.hypot(_detector_half_width_x(detector), _detector_half_width_y(detector)))


def _style_axes(ax: mpl.axes.Axes, p: PlotParams) -> None:
    ax.figure.patch.set_facecolor(p.figure_facecolor)
    ax.set_facecolor(p.axes_facecolor)

    ax.tick_params(axis="both", which="major", labelsize=12, colors=p.tick_color)
    ax.tick_params(axis="both", which="minor", labelsize=10, colors=p.tick_color)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    ax.grid(color=p.grid_major_color, linestyle=p.grid_major_ls, linewidth=p.grid_major_lw)
    ax.grid(which="minor", color=p.grid_minor_color, linestyle=p.grid_minor_ls, linewidth=p.grid_minor_lw)

    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        label.set_fontfamily(p.font_family)
        label.set_color(p.tick_color)


def _label_component(
    ax: mpl.axes.Axes,
    x: float,
    z: float,
    name: str,
    p: PlotParams,
    *,
    zorder: int = 1000,
) -> None:
    ax.text(
        x,
        z,
        name,
        fontsize=p.label_fontsize,
        va="center",
        ha="left",
        zorder=zorder,
        color=p.text_color,
        fontfamily=p.font_family,
        clip_on=False,
    )


def _half_plot_metric(rays: Ray) -> np.ndarray:
    x0 = np.ravel(np.atleast_1d(np.asarray(rays.x, dtype=float)))
    dx0 = np.ravel(np.atleast_1d(np.asarray(rays.dx, dtype=float)))
    n = x0.size

    if dx0.size not in (1, n):
        raise ValueError(
            "Cannot infer half-ray split: rays.dx must be scalar or match rays.x size."
        )
    if dx0.size == 1 and n > 1:
        dx0 = np.broadcast_to(dx0, (n,))

    x_scale = max(1.0, float(np.max(np.abs(x0))))
    x_tol = 10.0 * np.finfo(float).eps * x_scale
    if float(np.max(x0) - np.min(x0)) > x_tol:
        return x0

    dx_scale = max(1.0, float(np.max(np.abs(dx0))))
    dx_tol = 10.0 * np.finfo(float).eps * dx_scale
    if float(np.max(dx0) - np.min(dx0)) > dx_tol:
        return dx0

    # Final fallback: deterministic split by index order.
    return np.arange(n, dtype=float) - 0.5 * (n - 1)


def _subset_rays_by_half_sign(
    rays: Ray,
    ray_half_sign: int | None,
) -> Ray:
    if ray_half_sign is None:
        return rays

    sign = int(ray_half_sign)
    if sign not in (-1, 1):
        raise ValueError("ray_half_sign must be one of {None, -1, +1}.")

    metric = _half_plot_metric(rays)
    if metric.size <= 1:
        return rays

    metric_scale = max(1.0, float(np.max(np.abs(metric))))
    metric_tol = 10.0 * np.finfo(float).eps * metric_scale

    if sign > 0:
        keep = metric >= -metric_tol
    else:
        keep = metric <= metric_tol

    idx = np.flatnonzero(keep)
    if idx.size == 0:
        idx = np.asarray([int(np.argmax(sign * metric))], dtype=int)
    return rays[idx]


def _ray_side_sign_from_metric(rays: Ray) -> np.ndarray:
    metric = np.ravel(np.atleast_1d(np.asarray(_half_plot_metric(rays), dtype=float)))
    if metric.size == 0:
        return metric
    scale = max(1.0, float(np.max(np.abs(metric))))
    tol = 10.0 * np.finfo(float).eps * scale
    sign = np.zeros_like(metric)
    sign[metric > tol] = 1.0
    sign[metric < -tol] = -1.0
    return sign


# Valid ray_coordinate modes
_RAY_COORD_MODES = ("x", "y", "x_rot", "y_rot", "r")
_RAY_COORD_ALIASES = {
    "x_corot": "x_rot",
    "aligned": "x_rot",
    "co_rot": "x_rot",
    "co-rot": "x_rot",
}


def _plotting_voltage_from_rays(rays: Ray, default: float = 200e3) -> float | np.ndarray:
    """Return scalar or per-ray voltage values for plotting helpers."""
    voltage = getattr(rays, "voltage", None)
    if voltage is None:
        return float(default)

    voltage_arr = np.asarray(voltage, dtype=float)
    if voltage_arr.size == 0:
        return float(default)
    if voltage_arr.ndim == 0 or voltage_arr.size == 1:
        return float(np.ravel(voltage_arr)[0])
    return np.ravel(voltage_arr)


def _normalize_ray_coordinate_mode(ray_coordinate: str) -> str:
    mode = str(ray_coordinate).lower().strip()
    mode = _RAY_COORD_ALIASES.get(mode, mode)
    if mode not in _RAY_COORD_MODES:
        raise ValueError(
            f"ray_coordinate must be one of {set(_RAY_COORD_MODES) | set(_RAY_COORD_ALIASES)}, "
            f"got {ray_coordinate!r}."
        )
    return mode


def _through_principal_planes(
    steps: Sequence[Ray],
    components: Sequence[Component],
    voltage: float | np.ndarray,
    include_input_rays: bool,
) -> tuple[Ray, ...]:
    """Move the two ray steps of each thick lens to its principal planes.

    `run_iter` gives a thick lens's rays at its centre plane, as the straight lines in and out.
    These lines do not meet at the centre plane, so a plot of them jumps there. The line in goes
    on to the first principal plane and the line out back to the second. There they meet, so the
    drawn ray is continuous. The bundle uses the planes of its mean voltage.

    In a thick magnetic lens the second plane often lies before the first. A ray drawn to the
    two planes would then run back along the axis. So both lines go to the midpoint of the two
    planes. The two lines then end at one z, apart by the distance between them, and the plot
    breaks the drawn ray there for that short gap.
    """
    steps = list(steps)
    first = 1 if include_input_rays else 0
    mean_voltage = float(np.mean(np.asarray(voltage, dtype=float)))
    for i, c in enumerate(components):
        if not isinstance(c, (PolePieceLens, GlaserLens)):
            continue
        planes = [float(plane_z) for plane_z in c.principal_planes(mean_voltage)]
        if planes[1] < planes[0]:
            planes = [0.5 * (planes[0] + planes[1])] * 2
        for k, plane_z in zip((first + 2 * i, first + 2 * i + 1), planes):
            ray = steps[k]
            run = float(plane_z) - float(c.z)
            steps[k] = ray.derive(x=ray.x + ray.dx * run, y=ray.y + ray.dy * run, z=ray.z + run)
    return tuple(steps)


def _compute_cumulative_rotation(
    components: Sequence[Component],
    *,
    voltage: float | np.ndarray = 200e3,
    include_input_rays: bool = True,
) -> np.ndarray:
    """Compute the cumulative Larmor rotation angle at each ray step.

    `run_iter` yields 2 steps per component: (propagation, application).
    Rotation is applied during electromagnetic-lens and solenoid steps.

    Returns an array of shape ``(n_steps,)`` for scalar voltage, or
    ``(n_steps, n_rays)`` for per-ray voltage, with cumulative angles
    in radians.
    """
    from .components import ElectromagneticLens as _EMLens

    voltage_arr = np.asarray(voltage, dtype=float)
    vector_voltage = voltage_arr.ndim > 0 and voltage_arr.size > 1
    voltage_use: float | np.ndarray
    if vector_voltage:
        voltage_use = np.ravel(voltage_arr)
        zero_angle: float | np.ndarray = np.zeros_like(voltage_use, dtype=float)
        cum: float | np.ndarray = zero_angle.copy()
    else:
        voltage_use = float(np.ravel(voltage_arr)[0]) if voltage_arr.size else 200e3
        zero_angle = 0.0
        cum = 0.0

    angles: list[float | np.ndarray] = []
    if include_input_rays:
        angles.append(np.asarray(zero_angle, dtype=float).copy())  # prepended input-ray step

    for c in components:
        # Propagation step – no rotation change
        angles.append(np.asarray(cum, dtype=float).copy())
        # Component application step
        if isinstance(c, (_EMLens, PolePieceLens, GlaserLens)):
            cum = np.asarray(cum, dtype=float) + np.asarray(
                c.rotation_angle(voltage_use), dtype=float
            )
        elif isinstance(c, HardEdgeSolenoid):
            cum = np.asarray(cum, dtype=float) - np.asarray(c.q, dtype=float)
        angles.append(np.asarray(cum, dtype=float).copy())

    return np.asarray(angles, dtype=float)


def plot_model(
    components: Sequence[Component],
    *,
    rays: Ray | None = None,
    solution_rays: Ray | None = None,
    plot_params: PlotParams = legacy_beam_plot_params(),
    ax: mpl.axes.Axes | None = None,
    band_mode: str = "fill",  # "fill", "gradient", or "lines"
    ray_coordinate: str = "x",  # "x", "y", "x_rot", "y_rot", or "r"
    ray_half_sign: int | None = None,  # None=all rays, +1=positive half, -1=negative half
    r_side_by_sign: bool = False,
    break_same_z_jumps: bool = True,
    yscale: str = "linear",   # "linear", "log", or "symlog"
    y_linthresh: float = 1e-6,  # linthresh for symlog
    include_input_rays: bool = True,
    component_labels: Sequence[str] | None = None,
):
    """Plot a  schematic of a model (components vs z) with ray bundle.

    Parameters
    ----------
    components : sequence of Component
        Model elements ordered by increasing z.
    rays : Ray, optional
        A Ray or a Ray bundle to use as the starting input.
    solution_rays : Ray, optional
        Optional 2-ray bundle overlaid as (waist ray, divergence ray).
        See `make_waist_divergence_rays` to construct this directly from
        an input waist and voltage/wavelength.
    plot_params : PlotParams, optional
        Style parameters for the plot. Set `fixed_xmax` to keep horizontal
        scene geometry fixed across frames (useful for animations).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If None, a new figure and axes are created.
    band_mode : {"fill", "gradient", "lines"}, default "fill"
        "fill": fill between the two edge rays (envelope).
        "lines": draw horizontal line segments between adjacent rays at each z.
    ray_coordinate : {"x", "y", "x_rot", "y_rot", "r"}, default "x"
        Horizontal coordinate used for plotting rays.

        * ``"x"`` / ``"y"`` – lab-frame position.
        * ``"x_rot"`` / ``"y_rot"`` – position in the co-rotating frame
          obtained by undoing the cumulative Larmor rotation of every
          `ElectromagneticLens` in *components*.  Rays stay "aligned"
          through rotations so the diagram is easier to read.
        * ``"r"`` – radial magnitude ``sqrt(x**2 + y**2)``.

        Legacy aliases ``"x_corot"`` and ``"aligned"`` map to ``"x_rot"``.
    ray_half_sign : {None, -1, +1}, default None
        Optionally plot only one half of the input `rays` bundle.
        The split is inferred from the initial bundle sign (x if spread exists,
        otherwise dx). Use +1 for the non-negative half and -1 for the
        non-positive half. `solution_rays` are not filtered.
    r_side_by_sign : bool, default False
        If True and `ray_coordinate="r"`, apply a per-ray sign inferred from
        the input bundle (x if spread exists, otherwise dx) and plot signed
        radius (±sqrt(x^2 + y^2)). This places rays on left/right without
        duplicating mirrored copies.
    break_same_z_jumps : bool, default True
        If True, split polylines where successive samples have the same z but
        different x (avoids horizontal jump segments at component planes). Set
        False to keep those same-z jumps visually connected.
    yscale : {"linear", "log", "symlog"}, default "linear"
        Set y-axis (z) scaling. "log" requires all z>0; otherwise falls back to "symlog".
    y_linthresh : float, default 1e-6
        Linear range around zero used when yscale="symlog".
    include_input_rays : bool, default True
        If True, prepend the input ray state so plotting starts at the
        initial ray z-position instead of the first component step.
    component_labels : sequence of str, optional
        One label per component, replacing the class names. An empty string
        leaves that component unlabelled.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    p = plot_params
    if rays is None:
        raise ValueError("plot_model requires `rays` to be provided.")
    coord_mode = _normalize_ray_coordinate_mode(ray_coordinate)
    side_sign_in_r = bool(r_side_by_sign and coord_mode == "r")
    two_sided_r = bool(side_sign_in_r)
    rays_for_plot = _subset_rays_by_half_sign(rays, ray_half_sign)
    radial_sign = _ray_side_sign_from_metric(rays_for_plot) if side_sign_in_r else None

    # Compute cumulative rotation from EM lenses for _rot modes
    _voltage = _plotting_voltage_from_rays(rays_for_plot)
    cum_rotation = (
        _compute_cumulative_rotation(components, voltage=_voltage, include_input_rays=include_input_rays)
        if coord_mode in ("x_rot", "y_rot")
        else None
    )

    # Accumulate rays after each step (including propagations)
    steps = tuple(run_iter_vmapped(rays_for_plot, components))
    if include_input_rays:
        steps = (rays_for_plot,) + steps
    steps = _through_principal_planes(steps, components, _voltage, include_input_rays)

    X, Z = _stack_ray_positions(
        steps,
        ray_coordinate=coord_mode,
        radial_sign=radial_sign,
        cumulative_rotation=cum_rotation,
    )

    # Optional solution-ray overlay (waist/divergence basis)
    X_solution = None
    Z_solution = None
    if solution_rays is not None:
        solution_steps = tuple(run_iter_vmapped(solution_rays, components))
        if include_input_rays:
            solution_steps = (solution_rays,) + solution_steps
        solution_steps = _through_principal_planes(
            solution_steps,
            components,
            _plotting_voltage_from_rays(solution_rays),
            include_input_rays,
        )
        solution_radial_sign = _ray_side_sign_from_metric(solution_rays) if side_sign_in_r else None
        solution_cum_rotation = (
            _compute_cumulative_rotation(
                components,
                voltage=_plotting_voltage_from_rays(solution_rays),
                include_input_rays=include_input_rays,
            )
            if coord_mode in ("x_rot", "y_rot")
            else None
        )
        X_solution, Z_solution = _stack_ray_positions(
            solution_steps,
            ray_coordinate=coord_mode,
            radial_sign=solution_radial_sign,
            cumulative_rotation=solution_cum_rotation,
        )
        if X_solution.size > 0 and X_solution.shape[1] != 2:
            raise ValueError(
                "`solution_rays` must contain exactly 2 rays "
                "(waist ray, divergence ray)."
            )

    if X.size == 0:
        # Nothing to plot
        if ax is None:
            fig, ax = plt.subplots(figsize=p.figsize)
        else:
            fig = ax.figure
        _style_axes(ax, p)
        return fig, ax

    # Determine x extent using both beam and detector width if present.
    # When fixed_xmax is provided, keep horizontal scene scaling stable.
    detector_range_x = 0.0
    for c in components:
        if isinstance(c, Detector):
            # Detector horizontal range in current plotting coordinate.
            if coord_mode == "r":
                detector_extent = _detector_radius(c)
            elif coord_mode in ("y", "y_rot"):
                detector_extent = _detector_half_width_y(c)
            else:
                detector_extent = _detector_half_width_x(c)
            detector_range_x = max(
                detector_range_x,
                detector_extent,
            )

    if p.fixed_xmax is None:
        max_beam_x = float(np.max(np.abs(X)))
        if X_solution is not None and X_solution.size > 0:
            max_beam_x = max(max_beam_x, float(np.max(np.abs(X_solution))))
        base_max_x = max(max_beam_x, detector_range_x, np.finfo(float).eps)
    else:
        fixed_xmax = float(p.fixed_xmax)
        if not np.isfinite(fixed_xmax):
            raise ValueError("plot_params.fixed_xmax must be finite when provided.")
        base_max_x = max(abs(fixed_xmax), detector_range_x, np.finfo(float).eps)

    max_x = base_max_x * (1.0 + max(0.0, p.x_padding_frac))
    component_x = max_x * float(np.clip(p.component_half_width_frac, 0.0, 1.0))

    # z limits and ticks
    comp_zs = [float(getattr(c, "z")) for c in components if hasattr(c, "z")]
    min_z_candidates = [float(np.min(Z))]
    max_z_candidates = [float(np.max(Z))]
    if X_solution is not None and X_solution.size > 0:
        min_z_candidates.append(float(np.min(Z_solution)))
        max_z_candidates.append(float(np.max(Z_solution)))
    min_z = min(min_z_candidates + comp_zs) if comp_zs else min(min_z_candidates)
    max_z = max(max_z_candidates + comp_zs) if comp_zs else max(max_z_candidates)
    z_span = max(np.finfo(float).eps, max_z - min_z)
    lens_height = p.lens_height
    if p.auto_lens_height:
        lens_height = max(lens_height, p.lens_height_frac * z_span)

    label_gap_x = max(np.finfo(float).eps, p.label_gap_frac * max_x)
    label_x = max(p.extent_scale * max_x, component_x + label_gap_x)
    x_max_plot = max(max_x, label_x + p.label_right_pad_frac * max_x)

    if ax is None:
        fig, ax = plt.subplots(figsize=p.figsize)
    else:
        fig = ax.figure

    # Style
    _style_axes(ax, p)

    # Y-axis scaling (z-axis)
    scale = str(yscale).lower().strip()
    if scale == "log":
        # Require strictly positive z for log
        if min_z <= 0:
            ax.set_yscale("symlog", linthresh=y_linthresh)
            scale = "symlog"
        else:
            ax.set_yscale("log")
    elif scale == "symlog":
        ax.set_yscale("symlog", linthresh=y_linthresh)
    else:
        ax.set_yscale("linear")

    # Ticks and limits
    ytick_values = [float(np.min(Z)), float(np.max(Z))]
    if X_solution is not None and X_solution.size > 0:
        ytick_values.extend([float(np.min(Z_solution)), float(np.max(Z_solution))])
    yticks = sorted(set(ytick_values + comp_zs))
    if scale == "log":
        yticks = [t for t in yticks if t > 0]
    ax.set_yticks(yticks)
    if coord_mode == "r" and not two_sided_r:
        ax.set_xlim([0.0, x_max_plot])
    else:
        ax.set_xlim([-x_max_plot, x_max_plot])
    ax.set_ylim([max_z, min_z])  # invert z-axis (optical drawings convention)

    if p.show_side_guides and component_x > 0:
        for xg in (-component_x, component_x):
            ax.plot(
                [xg, xg],
                [min_z, max_z],
                color=p.side_guide_color,
                linewidth=p.side_guide_lw,
                linestyle=p.side_guide_ls,
                alpha=p.side_guide_alpha,
                zorder=2,
            )

    # Rays
    _ = plot_ray_bundle(
        ax,
        X,
        Z,
        p,
        band_mode=band_mode,
        break_same_z_jumps=break_same_z_jumps,
    )
    if X_solution is not None and X_solution.size > 0:
        _ = plot_solution_rays(
            ax,
            X_solution,
            Z_solution,
            p,
            break_same_z_jumps=break_same_z_jumps,
        )

    # Components
    aspect = p.figsize[1] / p.figsize[0]
    left_x = 0.0 if (coord_mode == "r" and not two_sided_r) else -component_x
    right_x = component_x

    def _draw_deflector(z_pos: float) -> None:
        ax.plot(
            [left_x, 0], [z_pos, z_pos], color="lightcoral",
            linewidth=p.component_lw, zorder=999,
        )
        ax.plot(
            [0, right_x], [z_pos, z_pos], color="lightblue",
            linewidth=p.component_lw, zorder=999,
        )
        ax.plot(
            [left_x, right_x], [z_pos, z_pos], color="k", alpha=0.8,
            linewidth=p.component_lw + 2, zorder=998,
        )

    if component_labels is not None and len(component_labels) != len(components):
        raise ValueError("Supply one label per component.")
    for i, c in enumerate(components):
        name = _as_name(c) if component_labels is None else component_labels[i]
        if isinstance(c, DoubleDeflector):
            _label_component(ax, label_x, c.z, name, p)
            _draw_deflector(c.z)
            _draw_deflector(c.z_second)
        elif isinstance(c, Deflector):
            _label_component(ax, label_x, c.z, name, p)
            _draw_deflector(c.z)
        elif isinstance(c, (Lens, HardEdgeSolenoid, ElectromagneticLens, PolePieceLens, GlaserLens)):
            # A finite solenoid, or a thick electromagnetic lens, is drawn as a lens at its centre.
            body = getattr(c, "length", None)
            if body is None and isinstance(c, ElectromagneticLens):
                body = float(c.thickness)
            lens_z = c.z + (body or 0.0) / 2
            lens_width = max(np.finfo(float).eps, 2.0 * component_x)
            _label_component(ax, label_x, lens_z, name, p)
            ax.add_patch(
                mpl.patches.Arc(
                    (0, lens_z), lens_width, height=lens_height / aspect,
                    theta1=0, theta2=180, linewidth=1,
                    fill=False, zorder=999, edgecolor="k",
                )
            )
            ax.add_patch(
                mpl.patches.Arc(
                    (0, lens_z), lens_width, height=lens_height / aspect,
                    theta1=180, theta2=0, linewidth=1,
                    fill=False, zorder=-1, edgecolor="k",
                )
            )
            planes = []
            if isinstance(c, (PolePieceLens, GlaserLens)):
                mean_voltage = float(np.mean(np.asarray(_voltage)))
                planes = [float(z) for z in c.principal_planes(mean_voltage)]
            if planes and planes[1] >= planes[0]:
                # The principal planes, where the drawn ray meets the lens. Crossed planes are not
                # drawn, because the ray goes to their midpoint (_through_principal_planes).
                for plane_z in planes:
                    ax.plot(
                        [left_x, right_x], [float(plane_z)] * 2, color="grey",
                        linestyle="--", linewidth=0.8, zorder=998,
                    )
        elif isinstance(c, ABCDTransfer) and float(c.length) > 0:
            # A transfer over a region of the column is drawn as a box over that region.
            _label_component(ax, label_x, float(c.z) + float(c.length) / 2, name, p)
            ax.add_patch(
                mpl.patches.Rectangle(
                    (left_x, float(c.z)), right_x - left_x, float(c.length),
                    linewidth=1, fill=False, edgecolor="k", zorder=999,
                )
            )
        elif isinstance(c, Detector):
            _label_component(ax, label_x, c.z, name, p)
            if coord_mode == "r":
                det_rx = _detector_radius(c)
                if two_sided_r:
                    ax.plot([-det_rx, det_rx], [c.z, c.z], color="dimgrey", zorder=1000, linewidth=5)
                else:
                    ax.plot([0.0, det_rx], [c.z, c.z], color="dimgrey", zorder=1000, linewidth=5)
            else:
                det_rx = _detector_half_width_x(c)
                ax.plot([-det_rx, det_rx], [c.z, c.z], color="dimgrey", zorder=1000, linewidth=5)
        elif isinstance(c, (DeflectionBiprism, PhaseBiprism)):
            ax.add_patch(plt.Circle((0, c.z), p.biprism_radius, edgecolor="k", facecolor="w", zorder=1000))
        else:
            # Generic annotation at z
            if hasattr(c, "z"):
                _label_component(ax, label_x, float(getattr(c, "z")), name, p, zorder=500)

    return fig, ax


def plot_ray_bundle(
    ax: mpl.axes.Axes,
    X: np.ndarray,
    Z: np.ndarray,
    p: PlotParams,
    *,
    band_mode: str = "fill",
    break_same_z_jumps: bool = True,
):
    """
    Plot a ray bundle and optional band/envelope.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    X : ndarray, shape (nsteps, nrays)
        Ray x positions along propagation.
    Z : ndarray, shape (nsteps,)
        z positions corresponding to rows in X.
    p : PlotParams
        Plot styling parameters.
    band_mode : {"fill", "gradient", "lines"}
        "fill": fill between edge rays; "gradient": soft transverse shading
        within the pointwise envelope; "lines": horizontal segments between
        rays. Gradient shading is a display style, not calibrated intensity.
    break_same_z_jumps : bool, default True
        If True, insert NaN separators where equal-z samples would otherwise
        draw horizontal jump segments.
    """
    nrays = X.shape[1] if X.ndim == 2 else 1
    mode = str(band_mode).lower().strip()
    if break_same_z_jumps:
        X_plot, Z_plot = _break_same_z_jumps(X, Z)
    else:
        X_plot, Z_plot = _coerce_plot_arrays(X, Z)

    # Draw rays (optionally as "solid beam" with faint interior lines)
    ray_lines = []
    center_lines = []
    if p.solid_beam and nrays >= 2:
        order0 = np.argsort(X[0, :])
        interior_idx = order0[1:-1]
        if interior_idx.size > 0 and p.interior_ray_alpha > 0:
            ray_lines += ax.plot(
                X_plot[:, interior_idx],
                Z_plot[:, None],
                color=p.ray_color,
                linewidth=p.interior_ray_lw,
                alpha=p.interior_ray_alpha,
                zorder=1,
            )
        if nrays >= 3 and p.center_ray_alpha > 0:
            center_idx = int(order0[nrays // 2])
            center_lines += ax.plot(
                X_plot[:, center_idx],
                Z_plot,
                color=p.ray_color,
                linewidth=p.center_ray_lw,
                alpha=p.center_ray_alpha,
                zorder=2,
            )
    else:
        ray_lines = ax.plot(
            X_plot, Z_plot[:, None],
            color=p.ray_color,
            linewidth=p.ray_lw,
            alpha=p.ray_alpha,
            zorder=1,
        )

    # Band/envelope rendering
    band_artists = []
    edge_lines = []

    if nrays >= 2:
        min_x_idx = int(np.argmin(X[0, :]))
        max_x_idx = int(np.argmax(X[0, :]))

        if mode == "gradient":
            # Nested vector fills avoid a bitmap and remain smooth in SVG/PDF.
            # Min/max at each plane preserves the envelope through crossings.
            lower, upper = np.min(X_plot,axis=1), np.max(X_plot,axis=1)
            centre = .5*(lower+upper)
            radius = .5*(upper-lower)
            previous_opacity = 0.
            for fraction in np.linspace(1.,0.,40,endpoint=False):
                profile = (np.exp(-2*fraction**2)-np.exp(-2))/(1-np.exp(-2))
                opacity = np.clip(p.fill_alpha,0.,1.)*(.025+.975*profile)
                layer_alpha = (opacity-previous_opacity)/max(1-previous_opacity,np.finfo(float).eps)
                band_artists.append(ax.fill_betweenx(
                    Z_plot,centre-fraction*radius,centre+fraction*radius,
                    facecolor=p.fill_color,edgecolor="none",linewidth=0.,
                    antialiased=False,alpha=layer_alpha,zorder=0,
                ))
                previous_opacity = opacity
            if p.edge_lw > 0:
                for edge in (lower,upper):
                    edge_lines += ax.plot(edge,Z_plot,color=p.ray_color,
                        linewidth=p.edge_lw,alpha=p.ray_alpha,zorder=1,
                        solid_joinstyle="round",solid_capstyle="round")
        elif mode == "fill":
            band_artists.append(
                ax.fill_betweenx(
                    Z_plot,
                    X_plot[:, min_x_idx],
                    X_plot[:, max_x_idx],
                    color=p.fill_color,
                    edgecolor=p.fill_color,
                    zorder=0,
                    alpha=p.fill_alpha,
                    linewidth=0.0,
                )
            )
            edge_lines += ax.plot(
                X_plot[:, min_x_idx], Z_plot,
                color=p.ray_color,
                linewidth=p.edge_lw,
                alpha=p.ray_alpha,
                zorder=1,
            )
            edge_lines += ax.plot(
                X_plot[:, max_x_idx], Z_plot,
                color=p.ray_color,
                linewidth=p.edge_lw,
                alpha=p.ray_alpha,
                zorder=1,
            )
        elif mode == "lines":
            for k, z in enumerate(Z):
                xrow = np.sort(X[k, :])
                for i in range(nrays - 1):
                    edge_lines += ax.plot(
                        [xrow[i], xrow[i + 1]],
                        [z, z],
                        color=p.ray_color,
                        linewidth=max(0.6, p.ray_lw * 0.7),
                        alpha=min(0.9, p.ray_alpha),
                        zorder=0,
                    )

    return {
        "ray_lines": ray_lines,
        "center_lines": center_lines,
        "band_artists": band_artists,
        "edge_lines": edge_lines,
    }


def plot_solution_rays(
    ax: mpl.axes.Axes,
    X_solution: np.ndarray,
    Z_solution: np.ndarray,
    p: PlotParams,
    *,
    break_same_z_jumps: bool = True,
):
    """Plot the two solution rays (waist and divergence)."""
    if X_solution.ndim != 2 or X_solution.shape[1] != 2:
        raise ValueError(
            "Expected `X_solution` shape (nsteps, 2) for "
            "(waist ray, divergence ray)."
        )
    if break_same_z_jumps:
        X_plot, Z_plot = _break_same_z_jumps(X_solution, Z_solution)
    else:
        X_plot, Z_plot = _coerce_plot_arrays(X_solution, Z_solution)

    waist_line = ax.plot(
        X_plot[:, 0],
        Z_plot,
        color=p.solution_waist_color,
        linewidth=p.solution_ray_lw,
        alpha=p.solution_ray_alpha,
        linestyle=p.solution_ray_ls,
        zorder=3,
    )
    divergence_line = ax.plot(
        X_plot[:, 1],
        Z_plot,
        color=p.solution_divergence_color,
        linewidth=p.solution_ray_lw,
        alpha=p.solution_ray_alpha,
        linestyle=p.solution_ray_ls,
        zorder=3,
    )
    return {
        "waist_line": waist_line,
        "divergence_line": divergence_line,
    }


def _coerce_plot_arrays(
    X: np.ndarray,
    Z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    X_arr = np.asarray(X, dtype=float)
    Z_arr = np.asarray(Z, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if X_arr.ndim != 2 or Z_arr.ndim != 1 or X_arr.shape[0] != Z_arr.shape[0]:
        raise ValueError("Expected X shape (nsteps, nrays) and Z shape (nsteps,).")
    return X_arr, Z_arr


def _break_same_z_jumps(
    X: np.ndarray,
    Z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Insert NaN separators where equal-z samples would draw x jumps."""
    X_arr, Z_arr = _coerce_plot_arrays(X, Z)
    if X_arr.shape[0] < 2:
        return X_arr, Z_arr

    z_scale = max(1.0, float(np.nanmax(np.abs(Z_arr))))
    x_scale = max(1.0, float(np.nanmax(np.abs(X_arr))))
    z_atol = 10.0 * np.finfo(float).eps * z_scale
    x_atol = 10.0 * np.finfo(float).eps * x_scale

    same_z = np.isclose(np.diff(Z_arr), 0.0, rtol=0.0, atol=z_atol)
    same_x = np.all(
        np.isclose(np.diff(X_arr, axis=0), 0.0, rtol=0.0, atol=x_atol),
        axis=1,
    )
    break_after = np.flatnonzero(same_z & ~same_x)
    if break_after.size == 0:
        return X_arr, Z_arr

    n_steps, n_rays = X_arr.shape
    X_out = np.empty((n_steps + break_after.size, n_rays), dtype=float)
    Z_out = np.empty((n_steps + break_after.size,), dtype=float)

    out_idx = 0
    break_mask = np.zeros((n_steps - 1,), dtype=bool)
    break_mask[break_after] = True
    for step_idx in range(n_steps - 1):
        X_out[out_idx] = X_arr[step_idx]
        Z_out[out_idx] = Z_arr[step_idx]
        out_idx += 1
        if break_mask[step_idx]:
            X_out[out_idx] = np.nan
            Z_out[out_idx] = np.nan
            out_idx += 1

    X_out[out_idx] = X_arr[-1]
    Z_out[out_idx] = Z_arr[-1]
    return X_out, Z_out


# Functionalized: build X (positions) and Z (z positions) from simulation steps
def _stack_ray_positions(
    steps_seq: Sequence[Ray],
    *,
    ray_coordinate: str = "x",
    radial_sign: np.ndarray | None = None,
    cumulative_rotation: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract plotting coordinates from a sequence of Ray steps.

    Parameters
    ----------
    steps_seq : sequence of Ray
        One Ray per simulation step.
    ray_coordinate : str
        One of ``"x"``, ``"y"``, ``"x_rot"``, ``"y_rot"``, ``"r"``.
    radial_sign : ndarray, optional
        Per-ray sign array for ``"r"`` mode with side-by-sign.
    cumulative_rotation : ndarray, optional
        Per-step cumulative Larmor rotation (radians) for ``"x_rot"`` /
        ``"y_rot"`` modes.  Length must match ``len(steps_seq)``.
    """
    coord_mode = _normalize_ray_coordinate_mode(ray_coordinate)
    if radial_sign is not None and coord_mode != "r":
        raise ValueError("`radial_sign` is only valid when ray_coordinate='r'.")
    if cumulative_rotation is not None and coord_mode not in ("x_rot", "y_rot"):
        raise ValueError("`cumulative_rotation` is only valid for 'x_rot' / 'y_rot' modes.")

    sign_arr: np.ndarray | None = None
    if radial_sign is not None:
        sign_arr = np.ravel(np.atleast_1d(np.asarray(radial_sign, dtype=float)))

    cum_rot: np.ndarray | None = None
    if cumulative_rotation is not None:
        cum_rot = np.asarray(cumulative_rotation, dtype=float)

    xs: list[np.ndarray] = []
    zs: list[float] = []
    for step_idx, r in enumerate(steps_seq):
        x_arr = np.asarray(r.x, dtype=float)
        y_arr = np.asarray(r.y, dtype=float)

        if coord_mode == "r":
            x_b, y_b = np.broadcast_arrays(x_arr, y_arr)
            rmag = np.sqrt(x_b * x_b + y_b * y_b)
            if sign_arr is not None:
                sign_use = sign_arr
                r_flat = np.ravel(np.atleast_1d(rmag))
                if sign_use.size not in (1, r_flat.size):
                    raise ValueError(
                        "radial_sign size must be scalar or match rays per step."
                    )
                if sign_use.size == 1 and r_flat.size > 1:
                    sign_use = np.broadcast_to(sign_use, (r_flat.size,))
                val = r_flat * sign_use
            else:
                val = np.atleast_1d(rmag)

        elif coord_mode in ("x_rot", "y_rot"):
            # De-rotate by cumulative Larmor angle.  With per-ray voltages,
            # `angle` is a vector and NumPy broadcasts it across the bundle.
            angle = 0.0 if cum_rot is None else np.asarray(cum_rot[step_idx], dtype=float)
            cos_a = np.cos(-angle)
            sin_a = np.sin(-angle)
            x_b, y_b = np.broadcast_arrays(x_arr, y_arr)
            x_derot = np.ravel(np.atleast_1d(x_b * cos_a - y_b * sin_a))
            y_derot = np.ravel(np.atleast_1d(x_b * sin_a + y_b * cos_a))
            val = x_derot if coord_mode == "x_rot" else y_derot

        elif coord_mode == "y":
            val = np.atleast_1d(y_arr)

        else:  # "x"
            val = np.atleast_1d(x_arr)

        z_arr = np.asarray(r.z)
        z_val = float(np.mean(z_arr))  # z identical across bundle; use scalar mean
        xs.append(val)
        zs.append(z_val)

    if not xs:
        return np.empty((0, 0), dtype=float), np.empty((0,), dtype=float)

    X_out = np.stack(xs, axis=0)  # (nsteps, nrays)
    Z_out = np.asarray(zs, dtype=float)  # (nsteps,)
    return X_out, Z_out


def plot_model_plotly(
    components: Sequence[Component],
    *,
    rays: Ray | None = None,
    solution_rays: Ray | None = None,
    component_labels: Sequence[str] | None = None,
    band_mode: str = "lines",
    ray_coordinate: str = "x",
    ray_half_sign: int | None = None,
    r_side_by_sign: bool = False,
    break_same_z_jumps: bool = True,
    yscale: str = "linear",
    y_linthresh: float = 1e-6,
    include_input_rays: bool = True,
    width: int = 900,
    height: int = 700,
    label_stagger: float = 0.12,
    show_component_labels: bool = True,
):
    """Plot a model and ray bundle using Plotly.

    This is a Plotly equivalent of :func:`plot_model` and uses the same
    ray propagation and coordinate extraction pipeline.
    """
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        raise ImportError(
            "plot_model_plotly requires plotly. Install with `pip install plotly`."
        ) from exc

    if rays is None:
        raise ValueError("plot_model_plotly requires `rays` to be provided.")

    labels: Sequence[str] | None = None
    if component_labels is not None:
        labels = tuple(component_labels)

    coord_mode = _normalize_ray_coordinate_mode(ray_coordinate)
    side_sign_in_r = bool(r_side_by_sign and coord_mode == "r")
    two_sided_r = bool(side_sign_in_r)
    rays_for_plot = _subset_rays_by_half_sign(rays, ray_half_sign)
    radial_sign = _ray_side_sign_from_metric(rays_for_plot) if side_sign_in_r else None

    _voltage = _plotting_voltage_from_rays(rays_for_plot)
    cum_rotation = (
        _compute_cumulative_rotation(components, voltage=_voltage, include_input_rays=include_input_rays)
        if coord_mode in ("x_rot", "y_rot")
        else None
    )

    steps = tuple(run_iter_vmapped(rays_for_plot, components))
    if include_input_rays:
        steps = (rays_for_plot,) + steps
    steps = _through_principal_planes(steps, components, _voltage, include_input_rays)

    X, Z = _stack_ray_positions(
        steps,
        ray_coordinate=coord_mode,
        radial_sign=radial_sign,
        cumulative_rotation=cum_rotation,
    )

    X_solution = None
    Z_solution = None
    if solution_rays is not None:
        solution_steps = tuple(run_iter_vmapped(solution_rays, components))
        if include_input_rays:
            solution_steps = (solution_rays,) + solution_steps
        solution_steps = _through_principal_planes(
            solution_steps,
            components,
            _plotting_voltage_from_rays(solution_rays),
            include_input_rays,
        )
        solution_radial_sign = _ray_side_sign_from_metric(solution_rays) if side_sign_in_r else None
        solution_cum_rotation = (
            _compute_cumulative_rotation(
                components,
                voltage=_plotting_voltage_from_rays(solution_rays),
                include_input_rays=include_input_rays,
            )
            if coord_mode in ("x_rot", "y_rot")
            else None
        )
        X_solution, Z_solution = _stack_ray_positions(
            solution_steps,
            ray_coordinate=coord_mode,
            radial_sign=solution_radial_sign,
            cumulative_rotation=solution_cum_rotation,
        )
        if X_solution.size > 0 and X_solution.shape[1] != 2:
            raise ValueError(
                "`solution_rays` must contain exactly 2 rays "
                "(waist ray, divergence ray)."
            )

    if X.size == 0:
        return go.Figure()

    detector_range_x = 0.0
    for c in components:
        if isinstance(c, Detector):
            if coord_mode == "r":
                detector_extent = _detector_radius(c)
            elif coord_mode in ("y", "y_rot"):
                detector_extent = _detector_half_width_y(c)
            else:
                detector_extent = _detector_half_width_x(c)
            detector_range_x = max(detector_range_x, detector_extent)

    max_beam_x = float(np.max(np.abs(X)))
    if X_solution is not None and X_solution.size > 0:
        max_beam_x = max(max_beam_x, float(np.max(np.abs(X_solution))))
    max_x = max(max_beam_x, detector_range_x, np.finfo(float).eps)

    comp_zs = [float(getattr(c, "z")) for c in components if hasattr(c, "z")]
    min_z_candidates = [float(np.min(Z))]
    max_z_candidates = [float(np.max(Z))]
    if X_solution is not None and X_solution.size > 0:
        min_z_candidates.append(float(np.min(Z_solution)))
        max_z_candidates.append(float(np.max(Z_solution)))
    min_z = min(min_z_candidates + comp_zs) if comp_zs else min(min_z_candidates)
    max_z = max(max_z_candidates + comp_zs) if comp_zs else max(max_z_candidates)

    if break_same_z_jumps:
        X_plot, Z_plot = _break_same_z_jumps(X, Z)
    else:
        X_plot, Z_plot = _coerce_plot_arrays(X, Z)

    fig = go.Figure()

    nrays = X_plot.shape[1]
    for idx in range(nrays):
        fig.add_trace(
            go.Scattergl(
                x=np.asarray(X_plot[:, idx], dtype=float).tolist(),
                y=np.asarray(Z_plot, dtype=float).tolist(),
                mode="lines",
                line=dict(color="rgba(60,60,60,0.35)", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    mode = str(band_mode).lower().strip()
    if nrays >= 2 and mode == "fill":
        min_x_idx = int(np.argmin(X[0, :]))
        max_x_idx = int(np.argmax(X[0, :]))
        fig.add_trace(
            go.Scatter(
                x=np.asarray(X_plot[:, min_x_idx], dtype=float).tolist(),
                y=np.asarray(Z_plot, dtype=float).tolist(),
                mode="lines",
                line=dict(color="rgba(80,120,200,0.0)", width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=np.asarray(X_plot[:, max_x_idx], dtype=float).tolist(),
                y=np.asarray(Z_plot, dtype=float).tolist(),
                mode="lines",
                fill="tonextx",
                fillcolor="rgba(80,200,140,0.2)",
                line=dict(color="rgba(80,120,200,0.0)", width=0),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if X_solution is not None and X_solution.size > 0:
        if break_same_z_jumps:
            X_sol_plot, Z_sol_plot = _break_same_z_jumps(X_solution, Z_solution)
        else:
            X_sol_plot, Z_sol_plot = _coerce_plot_arrays(X_solution, Z_solution)

        fig.add_trace(
            go.Scattergl(
                x=np.asarray(X_sol_plot[:, 0], dtype=float).tolist(),
                y=np.asarray(Z_sol_plot, dtype=float).tolist(),
                mode="lines",
                line=dict(color="red", width=2),
                name="waist",
            )
        )
        fig.add_trace(
            go.Scattergl(
                x=np.asarray(X_sol_plot[:, 1], dtype=float).tolist(),
                y=np.asarray(Z_sol_plot, dtype=float).tolist(),
                mode="lines",
                line=dict(color="green", width=2),
                name="divergence",
            )
        )

    component_half_width = 0.92 * max_x
    left_x = 0.0 if (coord_mode == "r" and not two_sided_r) else -component_half_width
    right_x = component_half_width

    component_tick_zs: list[float] = []
    for comp_idx, c in enumerate(components):
        if not hasattr(c, "z"):
            continue
        zc = float(getattr(c, "z"))
        if labels is not None and comp_idx < len(labels):
            cname = str(labels[comp_idx])
        else:
            cname = _as_name(c)
        component_tick_zs.append(zc)

        if isinstance(c, Detector):
            if coord_mode == "r":
                det_rx = _detector_radius(c)
                x0 = 0.0 if not two_sided_r else -det_rx
                x1 = det_rx
            elif coord_mode in ("y", "y_rot"):
                det_rx = _detector_half_width_y(c)
                x0, x1 = -det_rx, det_rx
            else:
                det_rx = _detector_half_width_x(c)
                x0, x1 = -det_rx, det_rx
            fig.add_trace(
                go.Scatter(
                    x=[float(x0), float(x1)],
                    y=[zc, zc],
                    mode="lines",
                    line=dict(color="dimgray", width=4),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=[float(left_x), float(right_x)],
                    y=[zc, zc],
                    mode="lines",
                    line=dict(color="black", width=2),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        if show_component_labels:
            fig.add_trace(
                go.Scatter(
                    x=[float(right_x + (0.08 + label_stagger * (comp_idx % 3)) * max_x)],
                    y=[zc],
                    mode="text",
                    text=[f"{cname}  (z={zc:.4f} m)"],
                    textposition="middle left",
                    textfont=dict(size=11, color="black"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    fig.update_layout(
        width=int(width),
        height=int(height),
        template="plotly_white",
        margin=dict(l=40, r=280, t=30, b=40),
        showlegend=bool(solution_rays is not None),
    )

    if coord_mode == "r" and not two_sided_r:
        fig.update_xaxes(range=[0.0, max_x])
    else:
        fig.update_xaxes(range=[-max_x, max_x])

    scale = str(yscale).lower().strip()
    if scale == "log" and min_z > 0:
        fig.update_yaxes(type="log")
    elif scale == "symlog":
        fig.update_yaxes(type="linear")
        _ = y_linthresh
    else:
        fig.update_yaxes(type="linear")

    if component_tick_zs:
        tickvals = sorted(set([float(np.min(Z)), float(np.max(Z))] + component_tick_zs))
        fig.update_yaxes(tickmode="array", tickvals=tickvals)

    fig.update_yaxes(autorange="reversed", range=[max_z, min_z])
    fig.update_xaxes(title_text=coord_mode)
    fig.update_yaxes(title_text="z [m]")
    return fig


def _rotation_matrix_5x5(theta):
    """Build a 5×5 rotation matrix for angle *theta* (radians).

    Rotates (x, y) and (dx, dy) simultaneously::

        [[c, -s, 0, 0, 0],
         [s,  c, 0, 0, 0],
         [0,  0, c,-s, 0],
         [0,  0, s, c, 0],
         [0,  0, 0, 0, 1]]
    """
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(5)
    R[0, 0] = c;  R[0, 1] = -s
    R[1, 0] = s;  R[1, 1] = c
    R[2, 2] = c;  R[2, 3] = -s
    R[3, 2] = s;  R[3, 3] = c
    return R


def plot_abcd_profile(
    z,
    cumulative,
    labels=None,
    axis="x",
    elements=("A", "B", "C", "D"),
    rotation=None,
    reference=None,
    axes=None,
    **fig_kw,
):
    """Plot ABCD transfer-matrix elements as a function of z.

    Parameters
    ----------
    z : array-like, shape (N,)
        z-positions along the column (from :func:`solve_model_with_z`).
    cumulative : array-like, shape (N, 5, 5)
        Cumulative ABCD matrices at each step.
    labels : list of str, optional
        Step labels from :func:`solve_model_with_z`.  Steps whose label
        is *not* ``'drift'`` are drawn as vertical component markers.
    axis : {'x', 'y'}
        Transverse axis to plot.  ``'x'`` uses matrix indices (0, 2);
        ``'y'`` uses (1, 3).
    elements : tuple of str
        Which of ``('A', 'B', 'C', 'D')`` to include as sub-plots.
    rotation : array-like, shape (N,), optional
        Cumulative Larmor rotation angles (radians) at each step,
        as returned by :func:`solve_model_with_z`.  When provided the
        inverse rotation is applied to each cumulative matrix before
        extracting ABCD elements (co-rotating frame).
    reference : int or str, optional
        Reference plane for the transfer matrices.  If an *int*, it is
        the index into the step arrays.  If a *str*, it is matched
        against *labels* (uses the last match).  The ABCD elements are
        then computed relative to this plane:
        ``M_ref_to_k = M_cumulative[k] @ inv(M_cumulative[ref])``.
        Useful for checking imaging conditions (e.g. B = 0 from the
        sample to the detector).
    axes : array of Axes, optional
        Pre-existing matplotlib axes (one per element).  Created if *None*.
    **fig_kw
        Forwarded to :func:`matplotlib.pyplot.subplots`.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : numpy.ndarray of matplotlib.axes.Axes
    """
    z = np.asarray(z)
    cumulative = np.asarray(cumulative)

    # Apply inverse Larmor rotation (co-rotating frame)
    if rotation is not None:
        rotation = np.asarray(rotation)
        cumulative = np.stack([
            _rotation_matrix_5x5(-theta) @ M
            for theta, M in zip(rotation, cumulative)
        ])

    # Re-reference cumulative matrices to a chosen plane
    if reference is not None:
        if isinstance(reference, str):
            # Find the last label match
            ref_idx = None
            if labels is not None:
                for i, lbl in enumerate(labels):
                    if lbl == reference:
                        ref_idx = i
            if ref_idx is None:
                raise ValueError(
                    f"reference label {reference!r} not found in labels"
                )
        else:
            ref_idx = int(reference)
        M_ref_inv = np.linalg.inv(cumulative[ref_idx])
        cumulative = np.stack([M @ M_ref_inv for M in cumulative])

    pos_idx, slope_idx = (0, 2) if axis == "x" else (1, 3)
    element_map = {
        "A": (pos_idx, pos_idx),
        "B": (pos_idx, slope_idx),
        "C": (slope_idx, pos_idx),
        "D": (slope_idx, slope_idx),
    }

    n_panels = len(elements)
    if axes is None:
        fig_kw.setdefault("figsize", (10, 2.5 * n_panels))
        fig, axes = plt.subplots(n_panels, 1, sharex=True, **fig_kw)
        if n_panels == 1:
            axes = np.array([axes])
    else:
        axes = np.atleast_1d(axes)
        fig = axes.flat[0].figure

    # Identify component (non-drift) positions for vertical markers
    comp_z, comp_names = [], []
    if labels is not None:
        for zi, lbl in zip(z, labels):
            if lbl != "drift":
                comp_z.append(float(zi))
                comp_names.append(lbl)

    for ax, elem in zip(axes.flat, elements):
        r, c = element_map[elem]
        ax.plot(z, cumulative[:, r, c], linewidth=1.5)
        ax.set_ylabel(f"{elem}  ({axis})")
        ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
        for cz in comp_z:
            ax.axvline(cz, color="grey", linewidth=0.5, linestyle=":")

    axes.flat[-1].set_xlabel("z (m)")

    # Component-name ticks along the top of the first panel
    if comp_z:
        ax_top = axes.flat[0].twiny()
        ax_top.set_xlim(axes.flat[0].get_xlim())
        ax_top.set_xticks(comp_z)
        ax_top.set_xticklabels(comp_names, rotation=45, ha="left", fontsize=8)

    fig.tight_layout()
    return fig, axes
def trace_ray_paths(
    components: Sequence[Component],
    rays: Ray,
    *,
    ray_coordinate: str = "x",
    include_input_rays: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace a ray bundle and return ``(z, transverse_position)`` arrays.

    The returned transverse array has shape ``(n_steps, n_rays)``.  The helper
    uses the same propagation and Larmor de-rotation path as :func:`plot_model`
    without coupling numerical tracing to a particular renderer.
    """

    mode = _normalize_ray_coordinate_mode(ray_coordinate)
    steps = tuple(run_iter_vmapped(rays, components))
    if include_input_rays:
        steps = (rays,) + steps
    steps = _through_principal_planes(
        steps, components, _plotting_voltage_from_rays(rays), include_input_rays
    )
    rotation = (
        _compute_cumulative_rotation(
            components,
            voltage=_plotting_voltage_from_rays(rays),
            include_input_rays=include_input_rays,
        )
        if mode in ("x_rot", "y_rot")
        else None
    )
    X, Z = _stack_ray_positions(
        steps,
        ray_coordinate=mode,
        cumulative_rotation=rotation,
    )
    return Z, X


def trace_ray_envelope(components, rays, *, ray_coordinate="x_rot"):
    """Return ``(z, lower/upper bounds)`` segments of a geometric ray bundle.

    Trace native components, resolving solenoid bodies with 16 slices and
    free-space crossovers with 65 samples. At a sigmoid aperture, rays outside
    its nominal circular radius stop. This diagram is a geometric illustration;
    it does not represent the smooth transmission or diffracted wave intensity.
    Separate segments preserve aperture clipping and scanner position jumps.
    """
    mode = _normalize_ray_coordinate_mode(ray_coordinate)
    rotation, segments = 0.0, []
    voltage = _plotting_voltage_from_rays(rays)

    def coordinate(ray, angle):
        x, y = np.broadcast_arrays(np.asarray(ray.x), np.asarray(ray.y))
        if mode == "x_rot":
            return x * np.cos(angle) + y * np.sin(angle)
        if mode == "y_rot":
            return -x * np.sin(angle) + y * np.cos(angle)
        return {"x": x, "y": y, "r": np.hypot(x, y)}[mode]

    for component in components:
        pieces = (component,)
        if isinstance(component, DoubleDeflector):
            pieces = component.deflectors
        elif isinstance(component, HardEdgeSolenoid):
            pieces = tuple(
                replace(component, z=component.z + i * component.length / 16,
                        length=component.length / 16, q=component.q / 16)
                for i in range(16)
            )
        for piece in pieces:
            entrance, exit_ray = run_iter_vmapped(rays, (piece,))
            delta = _compute_cumulative_rotation(
                (piece,), voltage=voltage, include_input_rays=False
            )[-1]
            for end, angle in ((entrance, rotation), (exit_ray, rotation + delta)):
                start_x, end_x = coordinate(rays, rotation), coordinate(end, angle)
                t = np.linspace(0, 1, 65)[:, None]
                x = (1 - t) * start_x + t * end_x
                z = np.linspace(float(np.mean(rays.z)), float(np.mean(end.z)), len(t))
                segments.append((z, np.column_stack((x.min(axis=1), x.max(axis=1)))))
                rays, rotation = end, angle
            if isinstance(piece, SigmoidAperture):
                keep = np.hypot(np.asarray(rays.x) - piece.x0,
                                np.asarray(rays.y) - piece.y0) <= piece.radius
                if not np.any(keep):
                    return segments
                rays = rays[np.flatnonzero(keep)]
    return segments
