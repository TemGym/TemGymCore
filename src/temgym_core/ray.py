import dataclasses
import jax_dataclasses as jdc
import jax.numpy as jnp
from .tree_utils import HasParamsMixin


@jdc.pytree_dataclass
class Ray(HasParamsMixin):
    """Parametric ray with positions, transverse momenta, z, and pathlength.

    Parameters
    ----------
    x : float or jnp.ndarray
        X position(s), metres.
    y : float or jnp.ndarray
        Y position(s), metres.
    dx : float or jnp.ndarray
        X transverse momentum, dimensionless: the x direction cosine of the ray times the
        refractive index. For an angle theta to the axis in the x-z plane it is
        n * sin(theta). For small angles it equals the slope and the angle in radians. See
        Notes.
    dy : float or jnp.ndarray
        Y transverse momentum, as ``dx``.
    z : float or jnp.ndarray
        Axial position(s), metres.
    pathlength : float or jnp.ndarray
        Excess optical path, metres: the optical path accumulated beyond the straight-line
        axial travel from the launch plane. Free space adds ``d * (dx**2 + dy**2) / 2``, a
        thin element adds its optical path, and the wave phase is ``k * pathlength``. A ray
        parallel to the axis in free space accumulates none.
    voltage : float or jnp.ndarray
        Accelerating voltage in volts.
    _one : float, default 1.0
        Homogeneous coordinate carrier; do not modify.
    amplitude : float or jnp.ndarray, default 1.0
        Field amplitude that the ray carries. An absorbing component, such as an aperture,
        multiplies it by its field transmission at the ray. The intensity that the ray
        brings to a detector is ``amplitude**2``
        (:meth:`temgym_core.components.Detector.intensity_image`). A ray has no phase and no
        width, so this is the image of geometric optics, without diffraction.

    Notes
    -----
    ``dx`` and ``dy`` are momenta, not slopes. A thin element changes them by the gradient of
    its optical path, which is exact at any angle. With these variables every step of a
    column keeps the pathlength consistent with the positions, which a wave calculation
    needs. The slope is ``slope_x`` = dx / sqrt(1 - dx**2 - dy**2) in a medium of index 1.
    The names ``dx`` and ``dy`` are kept from the time when they meant slopes. In the
    small-angle model of :class:`~temgym_core.propagator.FreeSpaceParaxial` the two meanings
    give the same numbers.

    Instances are immutable; use `derive()` to create modified copies.
    Vectorized rays are supported by using array fields with matching size.

    Examples
    --------
    >>> Ray.origin()
    Ray(x=0.0, y=0.0, dx=0.0, dy=0.0, z=0.0, pathlength=0.0, voltage=200000.0)
    """
    x: float
    y: float
    dx: float
    dy: float
    z: float
    pathlength: float
    voltage: float = 200e3
    _one: float = 1.0
    amplitude: float = 1.0

    @property
    def ray_family(self) -> str:
        return "ray"

    @classmethod
    def origin(cls):
        """Create a ray at the origin with zero slopes and zero pathlength.

        Returns
        -------
        ray : Ray
            Ray(x=0, y=0, dx=0, dy=0, z=0, pathlength=0, voltage=200e3).
        """
        return cls(*((0.0,) * 6))

    @property
    def size(self):
        """Return the number of elements represented by this ray.

        Returns
        -------
        n : int
            1 for scalar rays, otherwise the vector length.

        Raises
        ------
        AssertionError
            If fields have mismatched sizes.
        """
        sizes = set(
            1 if jnp.isscalar(v) else jnp.asarray(v).size
            for v in dataclasses.asdict(self).values()
        )
        assert len(sizes) == 1
        return tuple(sizes)[0]

    @property
    def slope_x(self):
        """Return dx/dz of the ray in a medium of index 1."""
        return self.dx / jnp.sqrt(1 - self.dx**2 - self.dy**2)

    @property
    def slope_y(self):
        """Return dy/dz of the ray in a medium of index 1."""
        return self.dy / jnp.sqrt(1 - self.dx**2 - self.dy**2)

    @property
    def r_xy(self):
        x = jnp.asarray(self.x, dtype=jnp.float64)
        y = jnp.asarray(self.y, dtype=jnp.float64)

        # Broadcast (supports scalars, (1,), and (N,))
        xb, yb = jnp.broadcast_arrays(x, y)

        arr = jnp.stack((xb, yb), axis=-1)  # shape: (), (1,2), or (N,2)

        # Treat length-1 as scalar → (2,)
        if arr.ndim == 2 and arr.shape[0] == 1:
            return arr[0]  # (2,)

        # True scalars → (2,)
        if arr.ndim == 1:
            return arr  # (2,)

        # Vectorized → (N,2)
        return arr  # (N,2)

    @property
    def d_xy(self):
        dx = jnp.asarray(self.dx, dtype=jnp.float64)
        dy = jnp.asarray(self.dy, dtype=jnp.float64)

        # Broadcast (handles scalars, (1,), and vectorized (N,)).
        dxb, dyb = jnp.broadcast_arrays(dx, dy)
        arr = jnp.stack((dxb, dyb), axis=-1)  # shape: (), (1,2), or (N,2)

        # Treat length-1 as scalar → (2,)
        if arr.ndim == 2 and arr.shape[0] == 1:
            return arr[0]  # (2,)

        # True scalars - (2,)
        if arr.ndim == 1:
            return arr  # (2,)

        # Vectorized - (N,2)
        return arr  # (N,2)

    def __getitem__(self, arg):
        params = {}
        for k, v in dataclasses.asdict(self).items():
            if isinstance(v, str) or v is None:
                params[k] = v
            else:
                arr = jnp.atleast_1d(v)
                try:
                    params[k] = arr[arg]
                except Exception:
                    params[k] = arr
        return type(self)(**params)

    def to_ray(self):
        return self

    def item(self):
        """Convert a single-element ray to scalars.

        Returns
        -------
        ray : Ray
            Ray with scalar Python floats instead of arrays.

        Notes
        -----
        Useful to extract a single result from vectorized computations.
        """
        params = {
            k: v.item()
            if hasattr(v, "size")
            else v
            for k, v
            in dataclasses.asdict(self).items()
        }
        return type(self)(**params)

    def to_vector(self):
        params = {}
        for k, v in dataclasses.asdict(self).items():
            params[k] = v if isinstance(v, str) or v is None else jnp.atleast_1d(v)
        return type(self)(**params)

    def derive(
        self,
        x: float | None = None,
        y: float | None = None,
        dx: float | None = None,
        dy: float | None = None,
        z: float | None = None,
        pathlength: float | None = None,
        voltage: float | None = None,
        amplitude: float | None = None,
    ) -> 'Ray':
        """Return a modified copy of the ray with selected fields changed.

        Parameters
        ----------
        x, y : float or None, default None
            New positions in metres.
        dx, dy : float or None, default None
            New transverse momenta.
        z : float or None, default None
            New axial position in metres.
        pathlength : float or None, default None
            New pathlength in metres.
        voltage : float or None, default None
            New accelerating voltage in volts.
        amplitude : float or None, default None
            New amplitude.

        Returns
        -------
        ray : Ray
            Modified copy of the ray.

        Notes
        -----
        `_one` is preserved unchanged.
        """
        return Ray(
            x=x if x is not None else self.x,
            y=y if y is not None else self.y,
            dx=dx if dx is not None else self.dx,
            dy=dy if dy is not None else self.dy,
            z=z if z is not None else self.z,
            pathlength=pathlength if pathlength is not None else self.pathlength,
            voltage=voltage if voltage is not None else self.voltage,
            _one=self._one,
            amplitude=amplitude if amplitude is not None else self.amplitude,
        )
