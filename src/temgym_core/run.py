from itertools import chain
import dataclasses
from typing import TYPE_CHECKING, Sequence, Union, Any, Callable, Generator

import jax
import jax.numpy as jnp
from .propagator import FreeSpaceParaxial, Propagator
from .components import Component
from .config import require_x64
from .source import Source
from .ray import Ray

if TYPE_CHECKING:
    from .tree_utils import PathBuilder


def propagate_gaussian_mixture(source, components, extra_covariance):
    """Transport a Gaussian field plus Gaussian-distributed ray-centre offsets.

    The coherent component traverses the actual lens components. First-order
    transport maps the incoherent centre distribution through the same column.
    Their covariances add; no ray/intensity replacement of field interference
    is made when the resulting state is later decomposed at the specimen.
    """
    from .gaussian import FreeSpacePropagator

    output = run_to_end(
        source,
        components,
        propagator=FreeSpacePropagator(),
    )
    mean, covariance = output.moments()
    matrix = column_matrix(components, source_z=source.z, voltage=source.voltage)[:4, :4]
    return mean, covariance + matrix @ extra_covariance @ matrix.T


def jacobian_and_value(fn, argnums: int = 0, **jac_kwargs):

    def inner(*args, **kwargs):
        out = fn(*args, **kwargs)
        return out, out

    return jax.jacobian(inner, argnums=argnums, has_aux=True, **jac_kwargs)


def passthrough_transform(component: Union[Component, Source]):

    def inner(ray: Ray) -> tuple[Ray, Ray]:
        out = component(ray)
        return out, out

    return inner


def jacobian_transform(component: Union[Component, Source]):

    def inner(ray: Ray) -> tuple[Ray, Any]:
        jac, out = jacobian_and_value(component)(ray)
        return out, jac

    return inner


TransformT = Callable[[Union[Component, Source]], Callable[[Ray], tuple[Ray, Any]]]


def _default_propagator_for_ray(ray: Ray):
    if getattr(ray, "ray_family", "ray") == "gaussian":
        from .gaussian import FreeSpacePropagator

        return FreeSpacePropagator()
    if getattr(ray, "ray_family", "ray") == "series":
        from .series import SeriesFreeSpace

        return SeriesFreeSpace()
    return FreeSpaceParaxial()


def run_iter(
    ray: Ray,
    components: Sequence[Union[Component, Source]],
    transform: TransformT = passthrough_transform,
    propagator: Any | None = None,
) -> Generator[tuple[Propagator | Source | Component, Ray], Any, None]:
    """Iterate a ray through the model, yielding each step's output.

    Parameters
    ----------
    ray : Ray
        Initial ray state.
    components : sequence of Component or Source
        Model sequence ordered along increasing z.
    transform : callable, default passthrough_transform
        Wraps each call to produce `(ray_out, aux)`; see helpers above.
    propagator : optional
        Propagator used between elements based on z spacing. If None,
        defaults to `FreeSpaceParaxial` for `ray_family='ray'` and to
        gaussian `FreeSpacePropagator` for `ray_family='gaussian'`.

    Yields
    ------
    step : (Propagator|Source|Component, Ray)
        The operation applied and its output ray.
    """
    require_x64("run_iter/run_to_end")
    if propagator is None:
        propagator = _default_propagator_for_ray(ray)
    elif getattr(ray, "ray_family", "ray") == "series":
        from .series import SeriesFreeSpace

        if not isinstance(propagator, SeriesFreeSpace):
            propagator = SeriesFreeSpace(propagator)

    for component in components:
        if isinstance(component, (Source, Component)):
            distance = component.z - ray.z
            propagator_d = propagator.with_distance(distance)
            ray, out = transform(propagator_d)(ray)
            yield propagator_d, out
        ray, out = transform(component)(ray)
        yield component, out


def run_to_end(
    ray: Ray,
    components: Sequence[Union[Component, Source]],
    propagator: Any | None = None,
) -> Ray:
    """Propagate a ray through all components and return the final state.

    Parameters
    ----------
    ray : Ray
        Initial ray.
    components : sequence of Component or Source
        Model sequence ordered along z.
    propagator : optional
        Propagation model between elements. If None, a default is selected
        from the input ray representation.

    Returns
    -------
    ray_out : Ray
        Final ray after propagating through the full model.

    Examples
    --------
    >>> from temgym_core.components import Plane
    >>> r0 = Ray.origin()
    >>> out = run_to_end(r0, [Plane(z=0.0)])
    >>> isinstance(out, Ray)
    True
    """
    for _, ray in run_iter(ray, components, propagator=propagator):
        pass
    return ray


def _normalize_ray_batch_for_vmap(ray: Ray) -> Ray:
    x = jnp.asarray(ray.x)
    batch_size = 1 if x.ndim == 0 else x.shape[0]

    params = {}
    for key, value in dataclasses.asdict(ray).items():
        if isinstance(value, str) or value is None:
            params[key] = value
            continue

        arr = jnp.asarray(value)
        if arr.ndim == 0:
            arr = jnp.broadcast_to(arr, (batch_size,))
        elif arr.shape[0] == batch_size:
            pass
        elif arr.shape[0] == 1 and batch_size > 1:
            arr = jnp.broadcast_to(arr, (batch_size,) + arr.shape[1:])
        elif batch_size == 1:
            arr = jnp.expand_dims(arr, axis=0)
        else:
            raise ValueError(
                f"Incompatible leading dimension for '{key}': "
                f"expected {batch_size} or 1, got {arr.shape[0]}."
            )
        params[key] = arr
    return type(ray)(**params)


def _run_iter_outputs(
    ray: Ray,
    components: Sequence[Union[Component, Source]],
    transform: TransformT = passthrough_transform,
    propagator: Any | None = None,
):
    return tuple(
        out_ray
        for _, out_ray in run_iter(
            ray,
            components,
            transform=transform,
            propagator=propagator,
        )
    )


_run_iter_vmapped_impl = jax.jit(
    jax.vmap(_run_iter_outputs, in_axes=(0, None, None, None)),
    static_argnums=(2, 3),
)


_run_to_end_vmapped_impl = jax.jit(
    jax.vmap(run_to_end, in_axes=(0, None, None)),
    static_argnums=(2,),
)


def run_iter_vmapped(
    ray: Ray,
    components: Sequence[Union[Component, Source]],
    transform: TransformT = passthrough_transform,
    propagator: Any | None = None,
):
    """Vectorized run_iter returning only per-step output rays."""
    ray = _normalize_ray_batch_for_vmap(ray)
    return _run_iter_vmapped_impl(ray, components, transform, propagator)


def run_to_end_vmapped(
    ray: Ray,
    components: Sequence[Union[Component, Source]],
    propagator: Any | None = None,
) -> Ray:
    """Vectorized run_to_end over the leading ray axis."""
    ray = _normalize_ray_batch_for_vmap(ray)
    return _run_to_end_vmapped_impl(ray, components, propagator)


def calculate_derivatives(ray: Ray, model: Sequence[Union[Component, Source]], order: int):
    """Compute successive forward-mode derivatives of run_to_end w.r.t. the ray.

    Parameters
    ----------
    ray : Ray
        Input ray.
    model : sequence of Component or Source
        Model sequence.
    order : int
        Number of successive jacfwd calls (derivative order).

    Returns
    -------
    derivs : list
        List of derivative objects up to the given order.

    Notes
    -----
    Uses `jax.jacfwd` repeatedly; primarily for experimentation.
    TODO: Specify the exact structure of each derivative object.
    """
    derivs = []
    current_func = run_to_end
    for _ in range(order):
        current_func = jax.jacfwd(current_func, argnums=0)
        deriv_val = current_func(ray, model)
        derivs.append(deriv_val)
    return derivs


def solve_model(
    ray: Ray,
    model: Sequence[Union[Component, Source]],
    propagator: Any | None = None,
):
    """Compute per-step 5×5 ABCD matrices along the model using Jacobians.

    Parameters
    ----------
    ray : Ray
        Input ray.
    model : sequence of Component or Source
        Model elements in order.
    propagator : optional
        Propagation model between elements. If None, a default is selected
        from the input ray representation.

    Returns
    -------
    abcd : jnp.ndarray, shape (num_steps, 5, 5)
        ABCD matrices at each propagation/component step.

    Notes
    -----
    Uses `jax.jacobian` and `custom_jacobian_matrix` internally.
    """
    model_ray_jacobians = []
    for _, jac in run_iter(ray, model, transform=jacobian_transform, propagator=propagator):
        jac = custom_jacobian_matrix(jac)
        model_ray_jacobians.append(jac)
    return jnp.array(model_ray_jacobians)  # ABCD matrices at each component


def solve_model_with_z(
    ray: Ray,
    model: Sequence[Union[Component, Source]],
    propagator: Any | None = None,
    names: Sequence[str] | None = None,
):
    """Compute cumulative 5×5 ABCD matrices and z-positions along the model.

    Each element in *model* produces two steps: a free-space drift to the
    element's z followed by the element interaction itself.

    Parameters
    ----------
    ray : Ray
        Input scalar ray.
    model : sequence of Component or Source
        Model elements ordered along increasing z.
    propagator : optional
        Propagation model between elements.  If *None*, auto-selected
        from the ray representation.
    names : sequence of str, optional
        Human-readable name for each element in *model*.  If *None*,
        ``type(c).__name__`` is used.

    Returns
    -------
    z : jnp.ndarray, shape (N,)
        z-position after each step (*N* = 2 × ``len(model)`` + 1).
    cumulative : jnp.ndarray, shape (N, 5, 5)
        Cumulative ABCD matrix from the input plane through step *k*.
    labels : list of str
        ``'drift'`` for propagation steps, otherwise the component name.
    rotation : jnp.ndarray, shape (N,)
        Cumulative Larmor rotation angle (radians) at each step.
    """
    from .components import ElectromagneticLens as _EMLens

    if propagator is None:
        propagator = _default_propagator_for_ray(ray)
    if names is None:
        names = [type(c).__name__ for c in model]

    # Start with the identity at the source position
    z_list: list[float] = [float(ray.z)]
    cumulative: list[jnp.ndarray] = [jnp.eye(5)]
    labels: list[str] = ["source"]
    rotation: list[float] = [0.0]
    cum_angle = 0.0

    for comp, name in zip(model, names):
        if isinstance(comp, (Source, Component)):
            distance = comp.z - ray.z
            propagator_d = propagator.with_distance(distance)
            jac, ray = jacobian_and_value(propagator_d)(ray)
            mat = custom_jacobian_matrix(jac) @ cumulative[-1]
            cumulative.append(mat)
            z_list.append(float(ray.z))
            labels.append("drift")
            rotation.append(cum_angle)
        jac, ray = jacobian_and_value(comp)(ray)
        mat = custom_jacobian_matrix(jac) @ cumulative[-1]
        cumulative.append(mat)
        z_list.append(float(ray.z))
        labels.append(name)
        if isinstance(comp, _EMLens):
            cum_angle += float(comp.rotation_angle(ray.voltage))
        rotation.append(cum_angle)

    return (
        jnp.array(z_list),
        jnp.stack(cumulative),
        labels,
        jnp.array(rotation),
    )


def run_with_grads(
    input_ray: Ray,
    model: Sequence[Union[Component, Source]],
    grad_vars: Sequence["PathBuilder"],
    propagator: Any | None = None,
) -> tuple[Ray, dict[Sequence[Any], Ray]]:
    """Run the model and compute Jacobians w.r.t. selected variables.

    Parameters
    ----------
    input_ray : Ray
        Initial ray; can be scalar or vectorized.
    model : sequence of Component or Source
        Model to execute.
    grad_vars : sequence of PathBuilder
        Variables to differentiate, selected by symbolic paths built with
        `HasParamsMixin.params`.

    Returns
    -------
    value : Ray
        Final output ray.
    grads : dict
        Mapping from variable path (tuple of keys) to `Ray`-shaped Jacobian.

    Notes
    -----
    Internally rebuilds the ray and model from flattened parameter lists.
    Pure and JIT-friendly for static model/graph structures.

    Raises
    ------
    RuntimeError
        If a requested variable cannot be located in flattened parameters.
    """
    ray_params, ray_tree = jax.tree.flatten(input_ray)
    model_params, model_tree = jax.tree.flatten(model)

    grad_idxs = {}
    grad_ray_idxs = {}
    for var in grad_vars:
        num_vars = len(grad_idxs) + len(grad_ray_idxs)
        if var is input_ray:
            for field in dataclasses.fields(var):
                builder = getattr(var.params, field.name)
                idx = builder._build()[-1].key
                path = builder._build(original=True)
                grad_ray_idxs[path] = idx
        elif var._resolve_root() is input_ray:
            idx = var._build()[-1].key
            path = var._build(original=True)
            grad_ray_idxs[path] = idx
        else:
            grad_idxs.update(var._find_in(model))
        if (len(grad_idxs) + len(grad_ray_idxs)) == num_vars:
            raise RuntimeError(f"Cannot find {var._build(original=True)} in parameters")

    def run_wrap(num_ray_params: int, *grad_params):
        # build the input ray from the params
        grad_iter = iter(grad_params[:num_ray_params])
        grad_ray_params = [
            p if ix not in grad_ray_idxs.values() else next(grad_iter)
            for ix, p in enumerate(ray_params)
        ]
        input_ray = jax.tree.unflatten(ray_tree, grad_ray_params)
        # build the model from the params
        grad_iter = iter(grad_params[num_ray_params:])
        grad_model_params = [
            p if ix not in grad_idxs.values() else next(grad_iter)
            for ix, p in enumerate(model_params)
        ]
        grad_model = jax.tree.unflatten(model_tree, grad_model_params)
        out = run_to_end(input_ray, grad_model, propagator=propagator)
        return out, out  # double return lets us do jacobian_and_value via has_aux=True

    jac_fn = jax.jacobian(
        run_wrap,
        argnums=tuple(range(1, len(grad_ray_idxs) + len(grad_idxs) + 1)),
        has_aux=True,  # return will be (jac, value)
    )
    grad_ray_params = list(ray_params[idx] for idx in grad_ray_idxs.values())
    grad_model_params = list(model_params[idx] for idx in grad_idxs.values())
    grads, value = jac_fn(len(grad_ray_params), *(grad_ray_params + grad_model_params))
    grads = {
        k: grads[i] for i, k in enumerate(chain(grad_ray_idxs.keys(), grad_idxs.keys()))
    }
    return value, grads


def column_matrix(components, *, source_z=0., voltage=200e3,
                  reference=(0., 0., 0., 0.)):
    """Differentiate native ray propagation in [x,y,theta_x,theta_y,1] order.

    For q_out = F(q), return J = dF/dq at ``reference`` and offset F(q) - Jq.
    This is exact for affine optics and a local linearisation for aberrated
    optics. It describes ray coordinates, not transmission or interference.
    Source z is in metres, voltage in volts, and reference angles in radians.
    Component parameters remain differentiable through this calculation. The trace is compiled
    once for each column structure, so a call with new component values runs it as one call.
    """
    return _column_matrix_compiled(
        list(components), source_z, voltage, jnp.asarray(reference, dtype=float)
    )


@jax.jit
def _column_matrix_compiled(components, source_z, voltage, reference):
    def trace(q):
        ray = Ray(x=q[0], y=q[1], dx=q[2], dy=q[3],
                  z=source_z, pathlength=0., voltage=voltage)
        out = run_to_end(ray, components)
        values = jnp.stack((out.x, out.y, out.dx, out.dy))
        return values, values

    linear, values = jax.jacfwd(trace, has_aux=True)(reference)
    offset = values - linear @ reference
    return jnp.eye(5).at[:4, :4].set(linear).at[:4, 4].set(offset)


def position_and_angle_response(components, *, source_z=0., voltage=200e3):
    """How far a ray moves at the last plane per unit shift (A) and per unit tilt (B) at the first.

    Both are complex numbers ``x + iy``: where a ray ends up for a shift (or tilt) along x at the
    start. For round optics -- lenses and solenoids, which only scale and rotate -- that complex
    number describes a shift or tilt in any direction: |A| is the magnification, |B| the
    "camera length" (m/rad), and their angles the image rotation. Read off :func:`column_matrix`.

    Parameters
    ----------
    components : sequence of Component
        The column, from the start plane to the last.
    source_z, voltage : float
        As for :func:`column_matrix`.

    Returns
    -------
    A, B : complex
        Position per unit position (m/m) and position per unit angle (m/rad).
    """
    m = column_matrix(components, source_z=source_z, voltage=voltage)
    return m[0, 0] + 1j * m[1, 0], m[0, 2] + 1j * m[1, 2]


def custom_jacobian_matrix(ray_jac):
    """Convert a Ray Jacobian to [..., 5, 5] in [x, y, dx, dy, _one] order."""
    coordinates = ('x', 'y', 'dx', 'dy', '_one')
    return jnp.stack([
        jnp.stack([getattr(getattr(ray_jac, row), col) for col in coordinates], axis=-1)
        for row in coordinates
    ], axis=-2)
