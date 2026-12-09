"""Side view of the beamlet of `beamlet_at_biprism_edge.py`: it comes straight down and leaves the wire tilted.

The wire's voltage turns the beamlet towards the wire by 50 µrad, and the wire's edge moves its centre
22 nm away from the wire. The band is the beamlet's 1/e radius of amplitude, which TemGym propagates
below the wire. The height runs in millimetres and the width in micrometres, so the tilt shows. The
figure is saved as `beamlet_side_view.png` beside this script.
"""
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from temgym_core.components import PhaseBiprism, Plane
from temgym_core.run import run_to_end
from temgym_core.source import gaussian_waist

jax.config.update("jax_enable_x64", True)

# The same wire and beamlet as in beamlet_at_biprism_edge.py.
VOLTAGE = 200e3
WIRE_WIDTH, WIRE_EDGE, KICK = 1.0e-6, 0.2e-6, 50e-6
BEAMLET_X, BEAMLET_RMS = 0.55e-6, 60e-9
# The view runs from 1 mm above the wire to 4 mm below it, where the tilt has moved the beamlet 200 nm.
ABOVE, BELOW = 1e-3, 4e-3

wire = PhaseBiprism(z=0.0, strength=KICK, width=WIRE_WIDTH, sharpness=4 / WIRE_EDGE, eps=0.02)
incident = gaussian_waist(z=0.0, voltage=VOLTAGE, rms_size=BEAMLET_RMS, x=BEAMLET_X)
transmitted = run_to_end(incident, (wire,))


def centre_and_radius(beamlet):
    """Return the centre x (m) and the 1/e radius of amplitude along x (m) of a beamlet."""
    envelope = float(np.imag(np.asarray(beamlet.Q_inv)).reshape(2, 2)[0, 0])
    return float(np.asarray(beamlet.x).ravel()[0]), np.sqrt(2 / (float(np.asarray(beamlet.k).ravel()[0]) * envelope))


heights = np.linspace(0.0, BELOW, 41)
below = np.array([centre_and_radius(run_to_end(transmitted, (Plane(z=float(z)),))) for z in heights])
incident_x, incident_radius = centre_and_radius(incident)
turned = float(np.asarray(transmitted.dx).ravel()[0])
moved = below[0, 0] - incident_x

um, mm = 1e6, 1e3
blue, grey = "#3b75af", "0.3"
figure, axes = plt.subplots(figsize=(5.2, 6.4), layout="constrained")
axes.fill_betweenx([-ABOVE * mm, 0], (incident_x - incident_radius) * um, (incident_x + incident_radius) * um,
                   color=blue, alpha=0.2, linewidth=0)
axes.plot([incident_x * um] * 2, [-ABOVE * mm, 0], color=blue, linewidth=2)
axes.fill_betweenx(heights * mm, (below[:, 0] - below[:, 1]) * um, (below[:, 0] + below[:, 1]) * um,
                   color=blue, alpha=0.2, linewidth=0)
axes.plot(below[:, 0] * um, heights * mm, color=blue, linewidth=2)
axes.plot([0.2, WIRE_WIDTH / 2 * um], [0, 0], color=grey, linewidth=10, solid_capstyle="butt")
axes.text(0.21, -0.12, "wire", color=grey, fontsize=12, va="bottom")
axes.set(xlim=(0.2, 0.8), ylim=(BELOW * mm, -ABOVE * mm), xlabel="x (µm)", ylabel="z (mm)")
for side in ("top", "right"):
    axes.spines[side].set_visible(False)
figure.savefig(Path(__file__).with_suffix(".png"), dpi=150)
print(f"turned {turned * 1e6:+.2f} µrad, centre moved {moved * 1e9:+.2f} nm, "
      f"centre {below[-1, 0] * 1e9 - incident_x * 1e9:+.1f} nm from the incident line at {BELOW * mm:g} mm")
