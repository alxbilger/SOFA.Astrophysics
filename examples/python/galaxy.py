# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
N-body simulation of a spiral galaxy, with gravity computed on the GPU.

The forces are computed by two components of the plugin SOFA.Astrophysics (CUDA device required):

 * BarnesHutGravityForceField: mutual attraction of the stars. Distant groups of stars are approximated by their
   center of mass, so the complexity is O(N log N). NBodyGravityForceField is the exact equivalent, in O(N^2).
 * HernquistHaloForceField: attraction of a static dark matter halo, which holds the fast outer stars

The whole simulation runs on the GPU, using the CUDA data types of SofaCUDA. The positions are transferred
to the CPU only for the rendering.

The stars are initially distributed in a smooth, rotating, axisymmetric disc around a bulge. The spiral
arms are not prescribed: they emerge from the self-gravity of the disc. Later on, they fade and leave a
central bar, as there is no gas in this model to keep the disc cold.

Time integration: orbits must remain stable over many revolutions, without numerical damping nor energy
drift. This calls for a symplectic scheme. CentralDifferenceIntegrationScheme is the leapfrog scheme:
symplectic, second-order, and it requires a single evaluation of the (expensive) forces per time step.
An implicit scheme would be a poor choice: it dissipates energy, and the stiffness matrix is dense.

Units: the parameters are defined with their physical units using Sofa.Units, and converted to the units
of the scene: kiloparsec, million years and 1e10 solar masses. SI units would lead to extreme values, out
of the range of the single precision used on the GPU.

Usage: `runSofa galaxy.py` or `python galaxy.py [--particles N]`
"""
import numpy as np

import Sofa
import Sofa.Simulation
from Sofa.Units.Core import ScaledUnit
from Sofa.Units.Definitions import kg, m, s
from Sofa.Units.UnitSystem import MechanicalUnitSystem

# Astronomical units, not provided by Sofa.Units
kpc = ScaledUnit(m, 3.0857e19)  # kiloparsec
Myr = ScaledUnit(s, 1e6 * 365.25 * 24 * 3600)  # million years
Msun = ScaledUnit(kg, 1.98841e30)  # solar mass

scene_unit = MechanicalUnitSystem(time=Myr, length=kpc, mass=ScaledUnit(Msun, 1e10))

# All the constants below are converted: they are plain numbers expressed in the units of the scene
G = scene_unit(6.6743e-11, m**3 / (kg * s**2))  # gravitational constant

DT = scene_unit(0.5, Myr)  # a star at 8 kpc from the center makes a revolution in ~450 steps
SOFTENING = scene_unit(0.15, kpc)  # smooths the close encounters: a particle represents many stars
OPENING_ANGLE = 0.5  # accuracy of the gravity between stars: 0 is exact, but slow. Must not exceed 1

DISC_MASS = scene_unit(5e10, Msun)
DISC_RADIUS = scene_unit(3.0, kpc)  # scale length of the exponential surface density
DISC_HEIGHT = scene_unit(0.3, kpc)
DISC_CUTOFF = 5.0 * DISC_RADIUS
TOOMRE_Q = 0.9  # disc stability: the lower, the sharper the spiral arms. Above 1.5, the disc is featureless

BULGE_MASS = scene_unit(1e10, Msun)
BULGE_RADIUS = scene_unit(0.6, kpc)

HALO_MASS = scene_unit(1e12, Msun)
HALO_RADIUS = scene_unit(30.0, kpc)

SIMULATION_PLUGINS = [
    "SOFA.Astrophysics",  # BarnesHutGravityForceField, HernquistHaloForceField
    "Sofa.Component.IntegrationScheme.Forward",  # CentralDifferenceIntegrationScheme
    "SofaCUDA.Component",  # GPU versions of IdentityMapping, MechanicalObject, UniformMass
]


def add_stars(node, star_mass, particle_mass, **state):
    """Add to the node the mechanical state of the stars, their mass, and the gravity of the stars and the halo"""
    stars = node.addObject("MechanicalObject", name="stars", template="CudaVec3f", **state)
    node.addObject("UniformMass", name="mass", template="CudaVec3f", vertexMass=star_mass)
    node.addObject("BarnesHutGravityForceField", name="selfGravity", template="CudaVec3f", gravitationalConstant=G,
                   particleMass=particle_mass, softening=SOFTENING, openingAngle=OPENING_ANGLE)
    node.addObject("HernquistHaloForceField", name="haloGravity", template="CudaVec3f", gravitationalConstant=G,
                   particleMass=particle_mass, haloMass=HALO_MASS, haloRadius=HALO_RADIUS)
    return stars


def compute_acceleration(stars, star_mass, probes):
    """
    Acceleration due to the stars and the halo, on the stars and on the probes. Used to build the initial state.

    The forces are evaluated by a time step of a temporary simulation. The probes are additional particles,
    too light to attract the stars.
    """
    masses = np.full(len(stars) + len(probes), star_mass)
    masses[len(stars):] *= 1e-9

    root = Sofa.Core.Node("root")
    root.gravity = [0, 0, 0]
    root.addObject("RequiredPlugin", pluginName=SIMULATION_PLUGINS)
    root.addObject("DefaultAnimationLoop")
    root.addObject("CentralDifferenceIntegrationScheme")
    state = add_stars(root, star_mass, masses, position=np.concatenate([stars, probes]))
    Sofa.Simulation.initRoot(root)
    Sofa.Simulation.animate(root, DT)
    acceleration = state.force.array().astype(np.float64) / masses[:, None]
    Sofa.Simulation.unload(root)
    return acceleration[:len(stars)], acceleration[len(stars):]


def random_directions(rng, n):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def create_galaxy(n_bulge, n_disc, star_mass, rng):
    """
    Positions, velocities and accelerations of stars close to equilibrium: bulge first, then disc.

    The disc lies in the xy plane.
    """
    # Bulge: Plummer sphere, without the few most distant stars
    r_bulge = BULGE_RADIUS / np.sqrt(rng.uniform(0, 0.97, n_bulge)**(-2 / 3) - 1)
    x_bulge = r_bulge[:, None] * random_directions(rng, n_bulge)

    # Disc: density proportional to exp(-R / DISC_RADIUS) / cosh^2(z / DISC_HEIGHT)
    R = np.empty(0)
    while len(R) < n_disc:
        samples = rng.gamma(2.0, DISC_RADIUS, n_disc)
        R = np.concatenate([R, samples[samples < DISC_CUTOFF]])
    R = R[:n_disc]
    phi = rng.uniform(0, 2 * np.pi, n_disc)
    z = DISC_HEIGHT * np.arctanh(rng.uniform(-0.99, 0.99, n_disc))
    x_disc = np.column_stack([R * np.cos(phi), R * np.sin(phi), z])

    # The galaxy is in the center of the halo
    positions = np.concatenate([x_bulge, x_disc])
    positions -= positions.mean(axis=0)

    # Rotation curve: speed of circular orbits, from the acceleration averaged over rings
    radii = np.linspace(0.1, DISC_CUTOFF, 150)
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    radial = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
    rings = radii[:, None, None] * radial
    accelerations, ring_accelerations = compute_acceleration(positions, star_mass, probes=rings.reshape(-1, 3))
    pull = -np.mean(np.sum(ring_accelerations.reshape(rings.shape) * radial, axis=2), axis=1)
    pull = np.maximum(pull, 1e-3 * pull.max())
    v_circular2 = radii * pull

    # Random velocities of the bulge balance its own weight (isotropic Jeans equation)
    density = (1 + (radii / BULGE_RADIUS)**2)**-2.5
    weight = density * pull
    slices = 0.5 * (weight[1:] + weight[:-1]) * np.diff(radii)
    pressure = np.append(np.cumsum(slices[::-1])[::-1], 0)
    sigma_bulge = np.interp(r_bulge, radii, np.sqrt(pressure / density))
    v_bulge = sigma_bulge[:, None] * rng.normal(size=(n_bulge, 3))

    # Disc: rotation, plus random velocities defined by Toomre's stability criterion
    omega2 = v_circular2 / radii**2
    kappa2 = np.gradient(radii**2 * v_circular2, radii) / radii**3  # squared epicyclic frequency
    kappa2 = np.clip(kappa2, omega2, 4 * omega2)
    surface_density = DISC_MASS / (2 * np.pi * DISC_RADIUS**2) * np.exp(-radii / DISC_RADIUS)
    sigma_R = TOOMRE_Q * 3.36 * G * surface_density / np.sqrt(kappa2)
    sigma_R = np.minimum(sigma_R, 0.5 * np.sqrt(v_circular2))
    sigma_phi = sigma_R * np.sqrt(kappa2 / (4 * omega2))
    sigma_z = np.sqrt(np.pi * G * surface_density * DISC_HEIGHT)
    # Random motions support a part of the weight, so the disc rotates slower than circular orbits
    v_rotation2 = v_circular2 + sigma_R**2 * (1 - kappa2 / (4 * omega2) - 2 * radii / DISC_RADIUS)
    v_rotation = np.sqrt(np.maximum(v_rotation2, 0))

    v_R = np.interp(R, radii, sigma_R) * rng.normal(size=n_disc)
    v_phi = np.interp(R, radii, v_rotation) + np.interp(R, radii, sigma_phi) * rng.normal(size=n_disc)
    v_z = np.interp(R, radii, sigma_z) * rng.normal(size=n_disc)
    v_disc = np.column_stack([v_R * np.cos(phi) - v_phi * np.sin(phi),
                              v_R * np.sin(phi) + v_phi * np.cos(phi),
                              v_z])

    velocities = np.concatenate([v_bulge, v_disc])

    velocities -= velocities.mean(axis=0)  # the galaxy is at rest
    return positions, velocities, accelerations


def createScene(root, n_particles=150_000, seed=1):
    root.dt = DT
    root.gravity = [0, 0, 0]
    root.bbox = [[-DISC_CUTOFF] * 3, [DISC_CUTOFF] * 3]

    root.addObject("RequiredPlugin", pluginName=SIMULATION_PLUGINS + [
        "Sofa.Component.Mapping.Linear",  # SubsetMapping
        "Sofa.Component.Setting",  # BackgroundSetting
        "Sofa.Component.StateContainer",  # MechanicalObject
        "Sofa.Component.Visual",  # InteractiveCamera, VisualPointCloud, VisualStyle
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("DefaultVisualManagerLoop")
    root.addObject("VisualStyle", displayFlags="showVisual hideBehavior")
    root.addObject("BackgroundSetting", color=[0, 0, 0.02, 1])
    root.addObject("InteractiveCamera", position=scene_unit([0, 25, 30], kpc), lookAt=[0, 0, 0])

    # All the stars have the same mass
    star_mass = (DISC_MASS + BULGE_MASS) / n_particles
    n_bulge = round(BULGE_MASS / star_mass)
    n_disc = n_particles - n_bulge
    positions, velocities, accelerations = create_galaxy(n_bulge, n_disc, star_mass, np.random.default_rng(seed))

    # In the leapfrog scheme, velocities are staggered: the scheme expects v(-dt/2) with x(0).
    velocities -= 0.5 * DT * accelerations

    # From the xy plane to the horizontal plane xz (y is up)
    positions, velocities = (a[:, [0, 2, 1]] * [1, 1, -1] for a in (positions, velocities))

    galaxy = root.addChild("Galaxy")
    galaxy.addObject("CentralDifferenceIntegrationScheme", name="leapfrog", rayleighMass=0)
    add_stars(galaxy, star_mass, star_mass, position=positions, velocity=velocities)

    # Copy of the positions on the CPU, for the rendering
    no_feedback = dict(mapForces=False, mapMasses=False, mapConstraints=False)
    visual = galaxy.addChild("Visual")
    visual.addObject("MechanicalObject", name="stars", template="Vec3")
    visual.addObject("IdentityMapping", template="CudaVec3f,Vec3", **no_feedback)

    # A VisualPointCloud has a single color: one is created for each population of stars.
    # Bright stars are ordinary stars of the disc, they only differ by their appearance.
    n_bright = n_disc // 20
    populations = [
        ("Disc", n_bulge, n_particles - n_bright, 1, [0.55, 0.68, 1.0, 1]),
        ("Bulge", 0, n_bulge, 1, [1.0, 0.8, 0.5, 1]),
        ("BrightStars", n_particles - n_bright, n_particles, 2, [0.85, 0.92, 1.0, 1]),
    ]
    for name, begin, end, point_size, color in populations:
        population = visual.addChild(name)
        population.addObject("MechanicalObject", name="stars", template="Vec3")
        population.addObject("SubsetMapping", indices=np.arange(begin, end), handleTopologyChange=False,
                             **no_feedback)
        population.addObject("VisualPointCloud", position="@stars.position", drawMode="Point",
                             pointSize=point_size, color=color)


def main():
    import argparse
    import SofaImGui
    import Sofa.Gui

    parser = argparse.ArgumentParser(description="N-body simulation of a galaxy on the GPU")
    parser.add_argument("--particles", type=int, default=60_000, help="number of stars (default %(default)s)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random initial state (default %(default)s)")
    args = parser.parse_args()

    root = Sofa.Core.Node("root")
    createScene(root, n_particles=args.particles, seed=args.seed)
    Sofa.Simulation.initRoot(root)

    Sofa.Gui.GUIManager.Init("galaxy", "imgui")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1600, 900)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()


if __name__ == "__main__":
    main()
