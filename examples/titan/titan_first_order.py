"""First-order optics of the Thermo Fisher Titan 300 (3217) column of EDMORE's TEM twin.

The column comes from the NeXus files of EDMORE (`vendor/talos-twin/nexus/titan_3217_*.yaml`). The
script downloads them into `edmore/` beside it, at a fixed EDMORE commit. Each lens there is a Glaser
bell with a half-width and a peak field. emtwin cuts each bell off at a number of half-widths.

The script makes the first-order optics from the specimen to the BM-Ceta camera in two ways.
The first integrates the paraxial ray equation in the Larmor frame through the sum of the cut-off
fields, as emtwin's design solver does. The second uses one TemGym `GlaserLens`, a full bell, per lens.

The script prints three things. These are the magnification of each low-magnification row, the camera
length of each diffraction row, and the magnification of the nominal TEM setting. Each comes with the
image rotation. The script writes the table to `titan_first_order.csv` beside it.
"""
import csv
import math
import urllib.request
from pathlib import Path

import jax
import numpy as np
import yaml
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from temgym_core.components import GlaserLens, Plane
from temgym_core.run import column_matrix

jax.config.update("jax_enable_x64", True)

EDMORE_COMMIT = "89da5c7"
NEXUS_FILES = ("titan_3217_tem.yaml", "titan_3217_diffraction.yaml")
HERE = Path(__file__).parent
MU0 = 4e-7 * math.pi
ELECTRON_CHARGE, ELECTRON_MASS, LIGHT_SPEED = 1.602176634e-19, 9.1093837015e-31, 299792458.0
RELATIVISTIC_PER_VOLT = ELECTRON_CHARGE / (2 * ELECTRON_MASS * LIGHT_SPEED**2)
CHARGE_PER_MASS_ROOT = math.sqrt(ELECTRON_CHARGE / (2 * ELECTRON_MASS))
# The integration step must resolve the narrowest field, the objective's half-width of 2 mm.
MAX_STEP_M = 0.1e-3
# emtwin takes the weakest field that focuses a lens. It finds the first sign change in 80 steps.
SEARCH_STEPS = 80

for name in NEXUS_FILES:
    local = HERE / "edmore" / name
    if not local.exists():
        local.parent.mkdir(exist_ok=True)
        url = (f"https://raw.githubusercontent.com/ben-mengz/EDMORE/{EDMORE_COMMIT}"
               f"/vendor/talos-twin/nexus/{name}")
        urllib.request.urlretrieve(url, local)

imaging, diffraction = (yaml.safe_load((HERE / "edmore" / name).read_text()) for name in NEXUS_FILES)
instrument = imaging["entry1"]["measurement"]["instrument"]
column = instrument["ebeam_column"]
voltage = 1e3 * column["electron_source"]["voltage"]["value"]
specimen_z = 1e-3 * column["objective_lens"]["transformations"]["z"]["value"]
camera_z = 1e-3 * instrument["bm_ceta"]["transformations"]["z"]["value"]
lens_names = [name for name, part in column.items()
              if isinstance(part, dict) and part.get("optics_model", {}).get("model") == "glaser"]
lens_z = {name: 1e-3 * column[name]["transformations"]["z"]["value"] for name in lens_names}
half_width = {name: 1e-3 * column[name]["optics_model"]["half_width"]["value"] for name in lens_names}
tail_cutoff = {name: column[name]["optics_model"]["tail_cutoff"] for name in lens_names}
nominal_field = {name: column[name]["optics_model"]["peak_field"]["value"] for name in lens_names}
potential = voltage * (1 + RELATIVISTIC_PER_VOLT * voltage)
plane_z = {"sa_aperture": 1e-3 * column["sa_aperture"]["transformations"]["z"]["value"],
           "bm_ceta": camera_z}


def axial_field(z, peak_field):
    """Return the field on the axis (T) at ``z`` (m), the sum of emtwin's cut-off Glaser bells."""
    total = 0.0
    for name, field in peak_field.items():
        distance, a, cutoff = z - lens_z[name], half_width[name], tail_cutoff[name]
        if field and abs(distance) < cutoff * a:
            floor = 1 / (1 + cutoff**2)
            total += field / (1 - floor) * (a * a / (a * a + distance * distance) - floor)
    return total


def larmor_optics(peak_field, end_z=camera_z):
    """Return the 2x2 map from the specimen to ``end_z`` (m) in the Larmor frame, and the rotation (rad)."""
    def rate(z, state):
        r, slope, s, s_slope, angle = state
        field = axial_field(z, peak_field)
        focusing = CHARGE_PER_MASS_ROOT**2 * field**2 / (4 * potential)
        return [slope, -focusing * r, s_slope, -focusing * s,
                CHARGE_PER_MASS_ROOT * field / (2 * math.sqrt(potential))]

    end = solve_ivp(rate, (specimen_z, end_z), [1.0, 0.0, 0.0, 1.0, 0.0], method="DOP853",
                    max_step=MAX_STEP_M, rtol=1e-10, atol=1e-14).y[:, -1]
    return np.array([[end[0], end[2]], [end[1], end[3]]]), end[4]


def focus(peak_field, name):
    """Return the fields with lens ``name`` set to the weakest field that images the specimen on its target."""
    excitation = column[name]["optics_model"]["excitation"]
    target = excitation["target"]
    target_z = plane_z[target] if isinstance(target, str) else 1e-3 * target["value"]
    if "search_range" in excitation:
        low, high = excitation["search_range"]["value"]
    else:
        low, high = 1e-6, math.sqrt(24 * potential) / (CHARGE_PER_MASS_ROOT * half_width[name])

    def axial_ray_at_target(field):
        return larmor_optics(peak_field | {name: field}, target_z)[0][0, 1]

    fields = np.linspace(low, high, SEARCH_STEPS)
    values = [axial_ray_at_target(field) for field in fields]
    first = next(k for k in range(SEARCH_STEPS - 1) if values[k] * values[k + 1] < 0)
    return peak_field | {name: brentq(axial_ray_at_target, fields[first], fields[first + 1], xtol=1e-12)}


def temgym_optics(peak_field):
    """Return the 4x4 map from the specimen to the camera with one TemGym GlaserLens per lens."""
    parts = [GlaserLens(z=lens_z[name], turns=1.0, half_width=half_width[name],
                        current=math.pi * half_width[name] * field / MU0)
             for name, field in peak_field.items() if field and lens_z[name] > specimen_z]
    matrix = column_matrix([*parts, Plane(z=camera_z)], source_z=specimen_z, voltage=voltage)
    return np.asarray(matrix)[:4, :4]


def program(nexus, key):
    """Return the lens names and the rows of one lens program of a NeXus file."""
    table = nexus["entry1"]["measurement"]["instrument"]["optics"][key]
    return table["lenses"], table["settings"]


rows = []
names, settings = program(imaging, "low_magnification_program")
for _, label, *fields in settings:
    peak_field = nominal_field | {"objective_lens": 0.0} | dict(zip(names, fields))
    larmor, rotation = larmor_optics(peak_field)
    temgym = temgym_optics(peak_field)
    rows.append(dict(mode="LM", label=label, larmor=larmor[0, 0], focus_m=larmor[0, 1],
                     temgym=math.sqrt(abs(np.linalg.det(temgym[:2, :2]))),
                     temgym_focus_m=np.linalg.norm(temgym[:2, 2:], ord=2),
                     rotation_deg=math.degrees(rotation)))

names, settings = program(diffraction, "camera_length_program")
for _, label, *fields in settings:
    peak_field = focus(nominal_field | dict(zip(names, fields)), "objective_lens")
    larmor, rotation = larmor_optics(peak_field)
    rows.append(dict(mode="DIFF", label=label, larmor=1e3 * larmor[0, 1], focus_m=larmor[0, 0],
                     temgym=float("nan"), temgym_focus_m=float("nan"),
                     rotation_deg=math.degrees(rotation)))

peak_field = nominal_field
for name in sorted(lens_names, key=lens_z.get):
    if column[name]["optics_model"]["excitation"]["mode"] == "focus" and lens_z[name] >= specimen_z:
        peak_field = focus(peak_field, name)
        print(f"{name}: {peak_field[name]:.4f} T, {nominal_field[name]:.4f} T in the file")
larmor, rotation = larmor_optics(peak_field)
rows.append(dict(mode="TEM", label=float("nan"), larmor=larmor[0, 0], focus_m=larmor[0, 1],
                 temgym=float("nan"), temgym_focus_m=float("nan"), rotation_deg=math.degrees(rotation)))

print("mode  label     Larmor ODE   off  focus error   TemGym Glaser   off   rotation")
for row in rows:
    off = 100 * (abs(row["larmor"]) / row["label"] - 1)
    temgym_off = 100 * (row["temgym"] / row["label"] - 1)
    print(f"{row['mode']:5s} {row['label']:8g}  {abs(row['larmor']):10.4g} {off:+6.2f} % {row['focus_m']:+10.2e}"
          f"   {row['temgym']:10.4g} {temgym_off:+6.2f} %  {row['rotation_deg']:8.1f} deg")
with open(HERE / "titan_first_order.csv", "w", newline="") as table:
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
