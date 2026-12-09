"""One Gaussian beamlet on the edge of a biprism wire, seen in the plane just below the wire.

The wire runs along y. TemGym expands the biprism's phase and log amplitude to second order at the
beamlet's centre and returns one new Gaussian. The exact wave below the wire is the incident wave times
the wire's transmission. The figure shows amplitude and phase of the incident beamlet and of TemGym's new
beamlet, with the wire drawn on top. It prints how far the new beamlet is from the exact wave. It is saved as `beamlet_at_biprism_edge.png` beside this script.
"""
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from temgym_core.components import Detector, PhaseBiprism
from temgym_core.constants import energy2wavelength
from temgym_core.evaluate import evaluate_gaussians
from temgym_core.run import run_to_end
from temgym_core.source import gaussian_waist

jax.config.update("jax_enable_x64", True)

VOLTAGE = 200e3
# The wire of the NEOARM notebooks: 1 µm wide, a soft edge of 0.2 µm, and a kick of 50 µrad.
WIRE_WIDTH, WIRE_EDGE, KICK = 1.0e-6, 0.2e-6, 50e-6
# The beamlet sits just outside the wire's edge at x = 0.5 µm, and it is about as wide as the soft edge.
BEAMLET_X, BEAMLET_RMS = 0.55e-6, 60e-9
# The image covers x from -0.9 to 0.9 µm and y from -0.3 to 0.3 µm in pixels of 2.5 nm.
PIXEL, ROWS, COLUMNS = 2.5e-9, 241, 721
k = 2 * np.pi / float(energy2wavelength(VOLTAGE))

wire = PhaseBiprism(z=0.0, strength=KICK, width=WIRE_WIDTH, sharpness=4 / WIRE_EDGE, eps=0.02)
incident = gaussian_waist(z=0.0, voltage=VOLTAGE, rms_size=BEAMLET_RMS, x=BEAMLET_X)
updated = run_to_end(incident, (wire,))

below_wire = Detector(z=0.0, pixel_size=(PIXEL, PIXEL), shape=(ROWS, COLUMNS))
x = (np.arange(COLUMNS) - (COLUMNS - 1) / 2) * PIXEL
# The detector's rows run from the highest y to the lowest.
y = -(np.arange(ROWS) - (ROWS - 1) / 2) * PIXEL
points = np.stack(np.meshgrid(x, y), axis=-1)
transmission = np.exp(np.asarray(wire.log_transmission(points)))
wire_phase = k * np.asarray(wire.phase_shift(points))
incident_wave = np.asarray(evaluate_gaussians(incident, below_wire))
exact_wave = incident_wave * transmission * np.exp(1j * wire_phase)
beamlet_wave = np.asarray(evaluate_gaussians(updated, below_wire))
waves = {"incident beamlet": incident_wave, "transmitted beamlet": beamlet_wave}

um = 1e6
extent = (x[0] * um, x[-1] * um, y[-1] * um, y[0] * um)
# Each image is a square of 8 rms sizes around the incident beamlet.
shown_x = ((BEAMLET_X - 4 * BEAMLET_RMS) * um, (BEAMLET_X + 4 * BEAMLET_RMS) * um)
shown_y = (-4 * BEAMLET_RMS * um, 4 * BEAMLET_RMS * um)
scale = np.abs(incident_wave).max()
figure, grid = plt.subplots(2, 2, figsize=(9.5, 8.8), layout="constrained")
for column_of_axes, (title, wave) in zip(grid.T, waves.items()):
    amplitude_axes, phase_axes = column_of_axes
    amplitude_picture = amplitude_axes.imshow(np.abs(wave) / scale, cmap="gray", extent=extent, vmin=0, vmax=1)
    # The phase is shown only where the amplitude is above 2 % of the incident peak.
    phase = np.where(np.abs(wave) > 0.02 * scale, np.angle(wave), np.nan)
    phase_picture = phase_axes.imshow(phase, cmap="twilight", extent=extent, vmin=-np.pi, vmax=np.pi)
    amplitude_axes.set_title(f"{title} amplitude")
    phase_axes.set_title(f"{title} phase")
    for axes in column_of_axes:
        axes.axvspan(-WIRE_WIDTH / 2 * um, WIRE_WIDTH / 2 * um, color="0.3", zorder=3)
        axes.text((shown_x[0] + WIRE_WIDTH / 2 * um) / 2, 0.0, "wire", color="white", ha="center",
                  va="center", rotation=90, fontsize=12, zorder=4)
        axes.set(xlim=shown_x, ylim=shown_y, xlabel="x (µm)", ylabel="y (µm)")
figure.colorbar(amplitude_picture, ax=grid[0], shrink=0.8, label="amplitude")
figure.colorbar(phase_picture, ax=grid[1], shrink=0.8, label="phase (rad)")

moved = float(np.asarray(updated.x - incident.x).ravel()[0])
turned = float(np.asarray(updated.dx - incident.dx).ravel()[0])
kept = float(np.abs(np.asarray(updated.amplitude)).ravel()[0] / np.abs(np.asarray(incident.amplitude)).ravel()[0])
error = np.linalg.norm(beamlet_wave - exact_wave) / np.linalg.norm(exact_wave)
figure.savefig(Path(__file__).with_suffix(".png"), dpi=150)
print(f"incident peak at x = {x[np.argmax(np.abs(incident_wave).max(axis=0))] * 1e9:.1f} nm")
print(f"centre moved {moved * 1e9:+.2f} nm, slope turned {turned * 1e6:+.2f} µrad, amplitude × {kept:.3f}, "
      f"difference {100 * error:.1f} %")
