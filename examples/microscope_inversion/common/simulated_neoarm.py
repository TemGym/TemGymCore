"""A simulated NEOARM with the ground truth of neoarm_model.ipynb behind PyJEM's names.

The optics are the truth that notebook 1 writes to neoarm_truth.json: its lenses, positions,
objective, corrector, source and lens hysteresis. The console's own tables of 2026-11-17 drive it,
so selecting a magnification or a spot size sets the lenses as the real console does. The SightX
is the camera.

A script calls install_simulated_neoarm() once, before it imports PyJEM. After that, `import PyJEM`
finds this microscope, so the rest of the script is the same as at the real microscope:

    from simulated_neoarm import install_simulated_neoarm
    install_simulated_neoarm()
    from PyJEM import TEM3, detector, sightx

Run this file to poll every value that jemwrap reads, once, and print jemwrap's state table.

HIDDEN below adds the parts that notebook 2 does not model. These are the deflectors, the balances,
the SightX's place and turn, the gun, the stigmators, and the other holes and offset of the
condenser aperture. Notebook 2 reads neither HIDDEN nor neoarm_truth.json. It predicts the beam
for settings that it never saw.

The condenser follows only the spot table of alpha 1, the alpha of the condenser fit. The alpha
selector accepts a new value but changes nothing. SimulatedMicroscope.reset() puts CLA1 and CLA2
back to neutral, SpotA to the spot table's value and the selector to the first MAG row.

Along the axis, lengths are in units of L, the distance from the specimen to the SightX. Across
the axis, positions are in metres, so a slope is in metres per L.
"""

import dataclasses
import functools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from temgym_core.components import (
    ABCDTransfer,
    CrossGrating,
    PolycrystallineFilm,
    Deflector,
    Lens,
    Plane,
    PolePieceLens,
    QuadraticPhaseShift,
    Rotator,
    Scanner,
    SigmoidAperture,
)
from temgym_core.components.specimens import AU_RINGS, AU_WEIGHTS
from temgym_core.constants import compute_Rc_from_voltage, magnetic_strength_ratio
from temgym_core.pyjem_simulator import CameraModel, LensHysteresis, SimulatedMicroscope, install
from temgym_core.ray import Ray
from temgym_core.run import position_and_angle_response, run_to_end

jax.config.update("jax_enable_x64", True)

# The folder fitting/ holds the recordings and the json files.
EXAMPLE_FOLDER = Path(__file__).resolve().parents[1] / "fitting"
CONSOLE = json.loads(
    (EXAMPLE_FOLDER / "recordings/console_tables_2026-11-17.json").read_text()
)
# The ground truth, written by notebook 1 (neoarm_model.ipynb).
TRUTH = json.loads((EXAMPLE_FOLDER / "neoarm_truth.json").read_text())
DRAWING = json.loads((EXAMPLE_FOLDER / "neoarm_column_diagram.json").read_text())["z_m"]
Z = {name: z / DRAWING["Screen"] for name, z in DRAWING.items()}

# The deflector values of the console's MAG 40k row are the aligned state of CLA1 and CLA2. The
# aligned state of SpotA is its value at spot 2 and alpha 1, the start of the simulated NEOARM. A
# deflector kicks the beam only when its value moves away from its aligned state. The positions of
# SpotA, CLA1 and CLA2 are the start values of notebook 1.
ALIGNED = next(r for r in CONSOLE["rows"]["MAG"] if r["mag"][2] == "X40k")
SPOT_2 = next(r for r in CONSOLE["spot_alpha"] if r["spot"] == 2 and r["alpha"] == 1)
ALIGNED_DEFLECTORS = {"SpotA": SPOT_2["SpotA"], "CLA1": ALIGNED["CLA1"], "CLA2": ALIGNED["CLA2"]}
DEFLECTOR_Z = {"SpotA": -0.66, "CLA1": -0.5786, "CLA2": -0.5623}

# The parts of the simulated NEOARM that notebook 1 does not show. Each number is a choice. Each
# deflector kicks with about 1e-7 rad per DAC unit, a third of notebook 1's guess. The directions
# turn, with some crosstalk between x and y.
HIDDEN = dict(
    # Radians per DAC unit. The kick (x, y) is this matrix times the change of (x, y). The
    # strength of CLA1 and CLA2 follows from the ranges of a beam shift and tilt (COIL_RANGES).
    kick_per_dac={
        "SpotA": 1.0431e-7 * DRAWING["Screen"] * np.array([[0.95, 0.25], [-0.22, 1.05]]),
        # These are the shapes of CLA1 and CLA2. COIL_RANGES below scales them after the column
        # exists.
        "CLA1": np.array([[0.98, -0.20], [0.17, 1.02]]),
        "CLA2": np.array([[1.03, 0.12], [-0.15, 0.97]]),
    },
    # The projector deflector PLA (diffraction shift), midway between IL3 and PL1, in rad per DAC
    # unit about 32768. No source gives its place or strength. There 1.2e-6 rad per unit moves a
    # DIFF pattern about 0.015 px per unit, about two SightX widths over half the range.
    pla_kick_per_dac=1.2e-6 * np.array([[1.02, -0.10], [0.08, 0.97]]),
    # The fine focus OLf changes the objective's excitation by this fraction per DAC unit. The
    # strength of a magnetic lens goes as the square of its excitation, so the focal length goes as
    # its inverse square. 4e-7 per unit is about 1.7 nm of focus per unit.
    objective_excitation_per_dac=4e-7,
    # SpotA sits about 4 mm lower, CLA1 3 mm lower and CLA2 2 mm higher. At spot size 2, CL1 puts
    # its crossover close to SpotA, so SpotA moves the converged beam least there. Lower than
    # this place, SpotA moves it by 37 px for 8192 units at X25k, enough for spot_alignment.py.
    # The SightX sits off the axis by (1.5, -1.0) mm, about (24, -16) px, and its turn is 20 mrad.
    deflector_z_shift={"SpotA": 0.006, "CLA1": 0.004, "CLA2": -0.003},
    # CLA1 (beam shift) and CLA2 (beam tilt) are two commands to the same two pairs of coils. The
    # upper pair sits at notebook 1's CLA1 and the lower 0.7 mm below notebook 1's CLA2. The pairs
    # share each command's kick. Its balance sets the share of the upper pair, and with it the
    # pivot point, but not the kick.
    cla_coils_z=(DEFLECTOR_Z["CLA1"], DEFLECTOR_Z["CLA2"] + 0.001),
    # The share changes by balance_per_dac per DAC unit of ShifBal or TiltBal. No source gives
    # JEOL's scale. One unit moves a pivot by 0.01 of the coils' spacing of 0.0173 L, about 124 um.
    # The prefield demagnifies the coils' space strongly. With a scale 50 times smaller, the hidden
    # errors below moved the beam by less than a pixel at every row.
    balance_per_dac=1e-2,
    # How far the console's ShifBal and TiltBal are from the pivot points (DAC units). These are
    # choices. The TiltBal error oscillates the beam about 25 px at X500k under a tilt wobble of
    # 2000 units. The ShifBal error oscillates it about 26 px at 80 cm under a shift wobble of 70.
    pivot_error_dac={"ShifBal": (-300, 200), "TiltBal": (600, -400)},
    sightx_centre_m=(1.5e-3, -1.0e-3),
    sightx_turn_rad=0.020,
    # The condenser aperture sets the beam's width. Hole 1 and the place are the truth's: a 50 um
    # radius at the drawing's CLAperture. The other holes, the step per Apt3 DAC unit about 2048
    # and the soft edge are those of the virtual NEOARM (tests/data/virtual_neoarm/condenser.json).
    # No source gives the real NEOARM's values.
    condenser_aperture_z=TRUTH["condenser_aperture"]["z"],
    condenser_aperture_holes_m=(2 * TRUTH["condenser_aperture"]["radius_m"], 70e-6, 40e-6, 10e-6),
    condenser_aperture_m_per_dac=1e-7,
    condenser_aperture_edge_m=0.5e-6,
    # The centre sits off the axis by this offset at the Apt3 value 2048, so that the guide's
    # aperture centring has work to do. The offset is a choice.
    condenser_aperture_offset_m=(5e-6, -3e-6),
    # The gun (the guide's GUN1 and GUN2): GunA1 shifts the crossover, GunA2 tilts the beam. Which
    # is which at the NEOARM is not known. The anode wobbler moves the crossover along the optical
    # axis by +-anode_wobble_l (L), so only a tilted beam moves sideways. The beam's change of size
    # is left out. The numbers are choices, large enough that both gun tests show the gun.
    gun_shift_m_per_dac=3e-8,
    gun_tilt_rad_per_dac=1e-7,
    gun_error_dac={"GunA1": (800, -600), "GunA2": (-500, 300)},
    anode_wobble_l=0.3,
    # Each stigmator is a thin quadrupole (QuadraticPhaseShift) after its lens. CLs sits just below
    # CL3, and OLs just below the objective's field after the specimen. The X value sets the
    # strength along x and y, and the Y value along the diagonals. The strength is the distance
    # from the right value times stigmator_per_dac (1/L).
    stigmator_per_dac={"CLs": 1e-4, "OLs": 1e-5},
    # The console's values miss the right ones by stigmator_error_dac. Both stigmator numbers are
    # choices, made before any fit with a stigmator. With them, the spot at X200k has an
    # ellipticity of about 0.3 a little off its focus. An operator sees such an astigmatism at once.
    stigmator_error_dac={"CLs": (1500, -1000), "OLs": (-2000, 1500)},
)

# The SightX has 1916 pixels of 62.6 um, 12 cm in all. An offset of 100 counts keeps every count
# above zero. A reader that takes the frame as unsigned, as jemwrap does, then gets the same
# numbers.
SIGHTX = CameraModel(
    name="screenCamera",
    sensor_shape=(1916, 1916),
    sensor_pixel_m=62.6e-6,
    binnings=(1, 2, 4),
    data_bits=16,
    offset_adu=100.0,
)


def condenser_aperture(console):
    """Return the condenser aperture for the console's hole and Apt3 position, or [] for hole 0."""
    hole, x_dac, y_dac = console.get("CondenserAperture", (0, 2048, 2048))
    if int(hole) == 0:
        return []
    offset = HIDDEN["condenser_aperture_offset_m"]
    step = HIDDEN["condenser_aperture_m_per_dac"]
    return [
        SigmoidAperture(
            z=HIDDEN["condenser_aperture_z"],
            radius=HIDDEN["condenser_aperture_holes_m"][int(hole) - 1] / 2,
            edge_width=HIDDEN["condenser_aperture_edge_m"],
            x0=(float(x_dac) - 2048) * step + offset[0],
            y0=(float(y_dac) - 2048) * step + offset[1],
        )
    ]


# How the balances act. No source gives this for the real NEOARM, so the balance scripts are
# rehearsed on several versions of the simulated NEOARM. A notebook passes another version to
# install_simulated_neoarm. whole_column says what each entry does.

# Every recording and fit uses BALANCE_AS_BUILT. It shares the whole coil current (at_rest 1).
# The principal said: "as you adjust the balance, because we adjust the total balance, the center
# of the beam moves".
BALANCE_AS_BUILT = dict(at_rest=1.0, sign=1.0, curve=0.0, coil_turn_rad=0.0, scale=1.0)

# The share of each condenser deflector's kick in the upper coils at the console's balances. The
# code below sets it after the column exists.
CONSOLE_SHARE = None


def whole_column(console, voltage_v, aligning_kick=None, balance=BALANCE_AS_BUILT):
    """Return the column from the source to the SightX, and the beam, for these DAC values.

    ``aligning_kick`` holds the CLA1 and CLA2 kicks (x, y, x, y) of the operator's alignment. By
    default it is ALIGNING_KICK. ``balance`` is how the balances act (BALANCE_AS_BUILT).
    """
    if aligning_kick is None:
        aligning_kick = ALIGNING_KICK
    corrector_top, corrector_bottom = TRUTH["corrector_z"]
    excitation = 1 + HIDDEN["objective_excitation_per_dac"] * (
        float(console["OLf"]) - float(ALIGNED["OLf"])
    )
    # A magnetic lens's focal length grows with the beam's momentum squared. The objective follows
    # the high tension here, as the pole-piece lenses do by themselves.
    momentum_squared = 1 / magnetic_strength_ratio(voltage_v, 200e3) ** 2
    objective = TRUTH["objective"]
    objective_f = objective["f"] / excitation**2 * momentum_squared
    objective_z = objective["z"]
    # The objective turns the image in proportion to OLf, with the coil strength of the truth.
    objective_turn_rad = (
        compute_Rc_from_voltage(voltage_v)
        * objective["turn_ampere_turns_per_dac_of_olf"]
        * float(console["OLf"])
    )
    spot_kick = HIDDEN["kick_per_dac"]["SpotA"] @ (
        np.asarray(console["SpotA"], float) - np.asarray(ALIGNED_DEFLECTORS["SpotA"], float)
    )
    spot_z = DEFLECTOR_Z["SpotA"] + HIDDEN["deflector_z_shift"]["SpotA"]
    deflectors = [Deflector(z=spot_z, def_x=spot_kick[0], def_y=spot_kick[1])]
    upper, lower = HIDDEN["cla_coils_z"]
    upper_kick, lower_kick = np.zeros(2), np.zeros(2)
    for name, balance_name in (("CLA1", "ShifBal"), ("CLA2", "TiltBal")):
        change = HIDDEN["kick_per_dac"][name] @ (
            np.asarray(console[name], float) - np.asarray(ALIGNED_DEFLECTORS[name], float)
        )
        aligning = aligning_kick[2 * ("CLA1", "CLA2").index(name) :][:2]
        # The upper pair gives a share s of a kick k, and the lower pair gives (1 - s) k. Together
        # they act as one kick k at the plane s (lower - upper) above the lower pair. The balance
        # sets the share of the change, and with it the change's pivot point, but not the kick.
        if CONSOLE_SHARE is None:  # CONSOLE_SHARE is None only while the code below finds it.
            single_z = DEFLECTOR_Z[name] + HIDDEN["deflector_z_shift"][name]
            console_share = (lower - single_z) / (lower - upper)
        else:
            console_share = CONSOLE_SHARE[name]
        share_change = balance["scale"] * HIDDEN["balance_per_dac"] * (
            np.asarray(console[balance_name], float) - np.asarray(ALIGNED[balance_name], float)
        )
        # sign -1 makes a balance that turns the other way. curve bends the straight-line change d
        # of the share to d (1 + curve d), so that the oscillation is not straight in the balance.
        share_change = balance["sign"] * share_change * (1 + balance["curve"] * share_change)
        share = console_share + share_change
        # The operator's aligning kick stands for the alignment of the hidden lens offsets. It
        # takes the part at_rest of the change of share. At 0, a balance moves the beam only while
        # CLA1 or CLA2 is away from its aligned value. At 1, it moves the beam at rest too.
        aligning_share = console_share + balance["at_rest"] * share_change
        # coil_turn_rad turns the lower coils' kick of a change against the upper coils' kick. Then
        # an x wobble also oscillates the beam along y. The console's ANGLE BALANCE removes that.
        turn = balance["coil_turn_rad"]
        lower_change = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ (
            (1 - share) * change
        )
        upper_kick += share * change + aligning_share * aligning
        lower_kick += lower_change + (1 - aligning_share) * aligning
    deflectors += [
        Deflector(z=upper, def_x=upper_kick[0], def_y=upper_kick[1]),
        Deflector(z=lower, def_x=lower_kick[0], def_y=lower_kick[1]),
    ]
    projector = [
        PolePieceLens(
            z=lens["z"],
            turns=1.0,
            current=lens["ampere_turns_per_dac"] * console[name],
            gap=lens["gap"],
            bore_radius=lens["bore"],
            x0=lens["centre_m"][0],
            y0=lens["centre_m"][1],
        )
        for name, lens in TRUTH["projector"].items()
    ]
    pla_z = 0.5 * (TRUTH["projector"]["IL3"]["z"] + TRUTH["projector"]["PL1"]["z"])
    pla_kick = HIDDEN["pla_kick_per_dac"] @ (np.asarray(console["PLA"], float) - 32768)
    projector.append(Deflector(z=pla_z, def_x=pla_kick[0], def_y=pla_kick[1]))
    stigmators = {}
    for name in ("CLs", "OLs"):
        along, diagonal = HIDDEN["stigmator_per_dac"][name] * (
            np.asarray(console[name], float)
            - np.asarray(ALIGNED[name], float)
            - np.asarray(HIDDEN["stigmator_error_dac"][name], float)
        )
        stigmators[name] = np.array([[along, diagonal], [diagonal, -along]])
    condenser = {
        name: PolePieceLens(
            z=lens["z"],
            turns=lens["turns"],
            current=console[name],
            gap=lens["gap"],
            bore_radius=lens["bore"],
            x0=lens["centre_m"][0],
            y0=lens["centre_m"][1],
        )
        for name, lens in TRUTH["condenser"].items()
    }
    column = [
        condenser["CL1"],
        condenser["CL3"],
        QuadraticPhaseShift(
            z=TRUTH["condenser"]["CL3"]["z"] + 0.002, quadratic_phase_shift=stigmators["CLs"]
        ),
        *deflectors,
        *condenser_aperture(console),
        # The corrector is off: free space from its top to its bottom.
        ABCDTransfer(
            A=np.eye(2),
            B=(corrector_bottom - corrector_top) * np.eye(2),
            D=np.eye(2),
            z=corrector_top,
            length=corrector_bottom - corrector_top,
        ),
        condenser["CM"],
        Lens(z=-objective_z, focal_length=objective_f),
        Lens(z=objective_z, focal_length=objective_f * objective["post_factor"]),
        Rotator(z=objective_z, angle=float(np.degrees(objective_turn_rad))),
        QuadraticPhaseShift(z=objective_z + 0.001, quadratic_phase_shift=stigmators["OLs"]),
        *projector,
        # The SightX off the axis and turned. The sort below keeps these two before the plane.
        Scanner(
            z=1.0,
            scan_pos_x=-HIDDEN["sightx_centre_m"][0],
            scan_pos_y=-HIDDEN["sightx_centre_m"][1],
        ),
        Rotator(z=1.0, angle=float(np.degrees(HIDDEN["sightx_turn_rad"]))),
        Plane(z=1.0),
    ]
    column = sorted(column, key=lambda component: float(component.z))
    size = TRUTH["source_size_m"]
    # The crossover's offset (m) and the beam's slope there (m per L), from GunA1 and GunA2.
    gun_shift = HIDDEN["gun_shift_m_per_dac"] * (
        np.asarray(console["GunA1"], float)
        - np.asarray(ALIGNED["GunA1"], float)
        - np.asarray(HIDDEN["gun_error_dac"]["GunA1"], float)
    )
    gun_slope = (
        HIDDEN["gun_tilt_rad_per_dac"]
        * DRAWING["Screen"]
        * (
            np.asarray(console["GunA2"], float)
            - np.asarray(ALIGNED["GunA2"], float)
            - np.asarray(HIDDEN["gun_error_dac"]["GunA2"], float)
        )
    )
    # While the anode wobbler runs, the crossover moves a distance d along the optical axis. In the
    # source's plane, a beam of slope s then lies s * d to the side.
    gun_shift = gun_shift + gun_slope * console.get("A2Wobble", 0.0) * HIDDEN["anode_wobble_l"]
    # The gun lights the condenser aperture fully, so the aperture sets the beam. Its middle is the
    # ray from the crossover through the aperture's centre. The gun's tilt changes only how bright
    # the aperture is lit, which the simulated NEOARM leaves out. Without a hole, nothing cuts the
    # cone. The beam is then the whole cone drawn for hole 1, wider than any real beam.
    aperture = condenser_aperture(console) or [
        SigmoidAperture(
            z=HIDDEN["condenser_aperture_z"], radius=HIDDEN["condenser_aperture_holes_m"][0] / 2
        )
    ]
    to_aperture = [part for part in column if float(part.z) < float(aperture[0].z)]
    to_aperture.append(Plane(z=float(aperture[0].z)))
    _, b = position_and_angle_response(to_aperture, source_z=Z["Source"], voltage=voltage_v)
    b = complex(b)
    crossing = run_to_end(
        Ray(x=gun_shift[0], y=gun_shift[1], dx=gun_slope[0], dy=gun_slope[1], z=Z["Source"],
            pathlength=0.0, voltage=voltage_v),
        to_aperture,
    )
    miss = complex(float(aperture[0].x0 - crossing.x), float(aperture[0].y0 - crossing.y))
    through_centre = complex(*gun_slope) + miss / b
    source_mean = np.array([*gun_shift, through_centre.real, through_centre.imag])
    # Most rays of the gun's wide cone stop at the aperture. So the simulated NEOARM draws a cone of
    # rms width 2 hole radii at the aperture. The hole then passes 12 % of the rays, as a disc 88 %
    # as bright at its edge as in its middle.
    spread = 2 * float(aperture[0].radius) / abs(b)
    covariance = np.diag([size**2, size**2, spread**2, spread**2])
    return column, Z["Source"], source_mean, covariance


# The lag of every lens that a script changes, from the truth.
HYSTERESIS = LensHysteresis(
    widths_dac=tuple(TRUTH["hysteresis"]["widths_dac"]),
    fractions=tuple(TRUTH["hysteresis"]["fractions"]),
)


# The operator's alignment. The lenses of the hidden condenser are off the axis. So with the
# console's aligned values at MAG 40k and spot 2, the beam leaves the axis. An operator moves
# CLA1 and CLA2 until the beam is on the axis at the specimen and parallel to it. Here these two
# deflectors get the extra kick that does that. It is the same at every row.
ALIGNED_STATE = ALIGNED | {name: SPOT_2[name] for name in ("CL1", "CL3", "CM", "SpotA")}
# A lens brought to its value from 2000 units below acts as if its value were lower by this lag.
# The lag is the sum of the fractions times the widths of the hidden hysteresis. The operator
# aligns the beam below with CL1 and CL3 in that state, the state every script leaves them in.
FROM_BELOW_LAG_DAC = sum(
    fraction * width
    for fraction, width in zip(HYSTERESIS.fractions, HYSTERESIS.widths_dac)
)
ALIGNED_FROM_BELOW = ALIGNED_STATE | {
    name: ALIGNED_STATE[name] - FROM_BELOW_LAG_DAC for name in ("CL1", "CL3")
}


# The operator aligned CLA1 and CLA2 while the gun was right. The gun has moved since, by
# gun_error_dac. So the aligned state has the gun at its right values.
GUN_RIGHT = {
    name: [value + error for value, error in zip(ALIGNED[name], HIDDEN["gun_error_dac"][name])]
    for name in ("GunA1", "GunA2")
}


def beam_at_specimen(aligning_kick):
    """Return x, y, dx and dy of the central ray at the specimen, in the aligned state."""
    aligned = ALIGNED_FROM_BELOW | GUN_RIGHT
    column, source_z, source_mean, _ = whole_column(aligned, 200e3, aligning_kick)
    above_specimen = [part for part in column if float(part.z) < 0] + [Plane(z=0.0)]
    x, y, dx, dy = source_mean
    ray = Ray(x=x, y=y, dx=dx, dy=dy, z=source_z, pathlength=0.0, voltage=200e3)
    out = run_to_end(ray, above_specimen)
    return jnp.stack([out.x, out.y, out.dx, out.dy])


# A first aligning kick, while the code below finds the specimen's height and the console's
# pivots. Only the column below the coils matters for those.
ALIGNING_KICK = np.zeros(4)


def specimen_to_camera(position_and_slope):
    """Return where a ray from the plane z = 0 with x, y, dx and dy lands on the SightX.

    The column is in the aligned state at MAG 40k.
    """
    column, _, _, _ = whole_column(ALIGNED_STATE, 200e3)
    below_specimen = [part for part in column if float(part.z) > 0]
    x, y, dx, dy = position_and_slope
    out = run_to_end(
        Ray(x=x, y=y, dx=dx, dy=dy, z=0.0, pathlength=0.0, voltage=200e3), below_specimen
    )
    return jnp.stack([out.x, out.y])


# The operator's focus. The plane that the projector images onto the SightX lies about 5 um above
# z = 0. An operator brings the specimen there with stage Z.
_to_camera = jax.jacfwd(specimen_to_camera)(jnp.zeros(4))
_A, _B = _to_camera[:, :2], _to_camera[:, 2:]
# A ray through that plane at height 0 crosses z = 0 at x = -h dx and lands on the SightX at
# A x + B dx. This point does not depend on dx when B = h A. So h is the least-squares solution of
# B = h A. It is the same, within 0.2 um, at every row from MAG 30k up.
SPECIMEN_Z = float(jnp.sum(_A * _B) / jnp.sum(_A * _A))


def coils_to_specimen():
    """Return the transfer (A, B, C, D), along x, from the lower condenser coils to the specimen."""
    _, lower = HIDDEN["cla_coils_z"]
    column, _, _, _ = whole_column(ALIGNED_STATE, 200e3)
    between = [
        part
        for part in column
        if lower < float(part.z) < SPECIMEN_Z and not isinstance(part, Deflector)
    ]

    def at_specimen(position_and_slope):
        x, dx = position_and_slope
        ray = Ray(x=x, y=0.0, dx=dx, dy=0.0, z=lower, pathlength=0.0, voltage=200e3)
        out = run_to_end(ray, [*between, Plane(z=SPECIMEN_Z)])
        return jnp.stack([out.x, out.dx])

    (a, b), (c, d) = np.asarray(jax.jacfwd(at_specimen)(jnp.zeros(2)))
    return a, b, c, d


# The console's pivot points are nearly right, as after a recent alignment loaded on the console
# (the principal's "near-aligned start"). The console's balances miss them by
# HIDDEN["pivot_error_dac"], for the pivot-point scripts to find.
_upper, _lower = HIDDEN["cla_coils_z"]
_a, _b, _c, _d = coils_to_specimen()
# A kick k at the plane L above the lower coils shifts the beam at the specimen by (A L + B) k.
# It tilts the beam there by (C L + D) k. Beam tilt pivots on the specimen at L = -B / A. Beam
# shift does not tilt at L = -D / C. The share of the upper coils that puts a kick at L is
# L / (lower - upper).
CONSOLE_SHARE = {
    name: right / (_lower - _upper)
    - HIDDEN["balance_per_dac"] * np.asarray(HIDDEN["pivot_error_dac"][balance], float)
    for name, balance, right in (("CLA1", "ShifBal", -_d / _c), ("CLA2", "TiltBal", -_b / _a))
}

# Over half their range (32768 units), CLA1 gives a pure beam shift of 50 um and CLA2 a pure beam
# tilt of 38 mrad. No source gives the shift. 50 um brings the beam onto the SightX at X2000, a
# field about 60 um wide. Beam-tilt coils reach precession angles of 0 to 3 degrees, and on a JEOL
# 2100F 1 degree (17.5 mrad) is common (en.wikipedia.org/wiki/Precession_electron_diffraction).

# At its pivot, a kick k shifts the beam by -k / C (pure shift) or tilts it by k / A (pure tilt).
COIL_RANGES = {"CLA1": 50e-6 * abs(_c), "CLA2": 38e-3 * abs(_a)}
for _name, _range in COIL_RANGES.items():
    HIDDEN["kick_per_dac"][_name] = _range / 32768 * HIDDEN["kick_per_dac"][_name]

# The beam at the specimen is linear in the kicks, so one Newton step solves it exactly.
_no_kick = jnp.zeros(4)
ALIGNING_KICK = np.asarray(
    -jnp.linalg.solve(jax.jacfwd(beam_at_specimen)(_no_kick), beam_at_specimen(_no_kick))
)


# A cross-grating replica, after the standard 2160 lines/mm (a 463 nm period). Its holes, its bars'
# transmission, its soft edges and its turn are choices, made to look like the SightX images of
# a grating. The specimen sits at the operator's focus, SPECIMEN_Z.
CROSS_GRATING = CrossGrating(
    z=SPECIMEN_Z,
    period=463e-9,
    hole_fraction=0.6,
    bar_transmission=0.05,
    edge_width=20e-9,
    rotation=0.3,
)

# A gold film at the operator's focus: TemGym's PolycrystallineFilm, with 5 nm grains, 30 % of them
# diffracting into the 111, 200 and 220 rings. A slope here is in metres per L. The film adds
# wavelength / spacing to the slope, so its spacings are divided by L (m), and the rings lie at
# their true angles.
GOLD_FILM = PolycrystallineFilm(
    spacings=jnp.array([AU_RINGS[ring] for ring in AU_RINGS]) / DRAWING["Screen"],
    weights=jnp.array([AU_WEIGHTS[ring] for ring in AU_RINGS]),
    z=SPECIMEN_Z,
)
# The operator's parallel beam at DIFF 80 cm. CL3 goes this far below its table value. The
# simulated table has IL1 at the diffraction focus, so the rings are sharp and the DIFF FOCUS knob
# is right at 0 steps. The real table's IL1 lies DIFF_TABLE_IL1_MISSES_DAC below the truth's back
# focal plane, found by scans in steps of 50 units. The simulated table adds it.
PARALLEL_CL3_DAC = -2100
DIFF_TABLE_IL1_MISSES_DAC = 2350
DIFF_FOCUS_IL1_DAC = 0


# How far the HT wobbler moves the high tension each way. The NEOARM's value is not known. This
# value is a choice. With it, the cross grating's image oscillates 7 px at MAG X30k with the aligned
# CLA2. Then 1000 units of CLA2 change the oscillation by about 12 px.
HT_WOBBLER_V = 100.0


def simulated_neoarm(
    ray_sample_power=19,
    condenser_hole=1,
    specimen=None,
    wave_beamlets=None,
    balance=BALANCE_AS_BUILT,
):
    """Return the simulated NEOARM at MAG 40k, spot 2 and alpha 1, with aligned deflectors.

    ``specimen`` is a TemGym component at the specimen plane, such as CROSS_GRATING. Rays image it
    as a shadow, or one coherent Gaussian beam of ``wave_beamlets`` beamlets across images it.
    """
    scope = SimulatedMicroscope.from_console(
        CONSOLE,
        functools.partial(whole_column, balance=balance),
        alpha=1,
        camera=SIGHTX,
        hysteresis={
            name: HYSTERESIS for name in ("CL1", "CL3", "IL1", "IL2", "IL3", "PL1")
        },
        magnification=40000,
        spot=2,
        ray_sample_power=ray_sample_power,
    )
    for _, row in scope.diffraction_table:
        row["IL1"] += DIFF_TABLE_IL1_MISSES_DAC
    # The simulator starts every deflector at 32768. The real console row has the aligned values.
    # SpotA already has the value of spot 2 from the spot table.
    scope.deflectors.update(
        {
            name: list(ALIGNED[name])
            for name in scope.deflectors
            if name in ALIGNED and name != "SpotA"
        }
    )
    # The operator's choice of condenser aperture hole (see HIDDEN): 1 is 100 um, 4 is 10 um.
    scope.apertures[1]["size"] = condenser_hole
    scope.specimen = specimen
    scope.wave_beamlets = wave_beamlets
    scope.ht_wobbler_v = HT_WOBBLER_V
    # The operator's last change brought every lens with hysteresis to its value from below, as
    # every script does.
    for name, law in scope.electronics.hysteresis.items():
        dac = scope.lens_dac(name)
        scope.lens_memory[name] = (dac, law.move(law.at_rest(dac - 2000), dac))
    # from_console takes the objective of the first MAG row (MAG 2000). The rows from MAG 8k up,
    # which this model uses, have the objective of the MAG 40k row.
    scope.electronics = dataclasses.replace(
        scope.electronics, objective_dac=(ALIGNED["OLc"], ALIGNED["OLf"])
    )
    return scope


# The entered install() context and its microscope. Python closes a context that nobody holds at
# once, and closing it removes the simulated PyJEM again.
_INSTALLED = []


def install_simulated_neoarm(
    ray_sample_power=19,
    condenser_hole=1,
    specimen=None,
    wave_beamlets=None,
    balance=BALANCE_AS_BUILT,
):
    """Make `import PyJEM` find a new simulated NEOARM until the program ends, and return it.

    If a simulated NEOARM exists already, the function returns that one unchanged. Then the
    scripts in alignment.ipynb work on one microscope, each from where the last one left it.
    """
    if _INSTALLED:
        return _INSTALLED[0][1]
    scope = simulated_neoarm(ray_sample_power, condenser_hole, specimen, wave_beamlets, balance)
    # install() is a context manager. Entering it without leaving keeps the simulated PyJEM for the
    # whole run, so a script needs no `with` block around its steps.
    context = install(scope)
    context.__enter__()
    _INSTALLED.append((context, scope))
    return scope


def uninstall_simulated_neoarm():
    """Remove the simulated NEOARM, so that the next install_simulated_neoarm makes a new one.

    A notebook that rehearses a script on several versions of the simulated NEOARM calls it between
    two versions.
    """
    context, _ = _INSTALLED.pop()
    context.__exit__(None, None, None)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "jemwrap/src"))
    from jemwrap import ENDPOINTS, MicroscopeMonitor, PyJEMAdapter, render_state_table

    with install(simulated_neoarm()):
        from PyJEM import TEM3, detector, sightx

        adapter = PyJEMAdapter(
            connect=False, tem3_module=TEM3, detector_module=detector, sightx_module=sightx
        )
        monitor = MicroscopeMonitor(adapter=adapter)
        # One poll of every value. The monitor normally spreads these polls over time.
        for endpoint in ENDPOINTS:
            monitor._poll_endpoint(endpoint, raise_errors=False)
        print(render_state_table(monitor.snapshot()))
