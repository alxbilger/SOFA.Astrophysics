# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
Collision of two spiral galaxies, with gravity computed on the GPU.

Two galaxies fall towards each other on a parabolic orbit. At their first encounter, the tides pull long tails of
stars out of the discs, as in the Antennae galaxies. The galaxies then lose their orbital energy to their halos
(dynamical friction), fall back, and merge.

The discs and the bulges are those of the example galaxy.py. The difference is the dark matter halo: a
HernquistHaloForceField is static, so it can neither follow a moving galaxy nor slow it down. Here, the halos are made
of particles, like the stars. They are not rendered. There are fewer of them than their mass would require, so they are
heavier than the stars: the masses are not uniform, hence DiagonalMass instead of UniformMass.

See galaxy.py for the time integration and the units.

Usage: `runSofa galaxy_collision.py` or `python galaxy_collision.py [--particles N]`
"""
import numpy as np

import Sofa
import Sofa.Simulation

from galaxy import (BULGE_MASS, BULGE_RADIUS, DISC_MASS, DISC_RADIUS, DT, G, HALO_MASS, HALO_RADIUS, OPENING_ANGLE,
                    SIMULATION_PLUGINS, SOFTENING, create_galaxy, kpc, random_directions, scene_unit)

# The density of the halos is tapered by exp(-(r / HALO_CUTOFF)^2), as a Hernquist halo has no limit. This barely
# changes the mass inside the radius of the discs, so create_galaxy, which assumes a complete halo, remains valid.
HALO_CUTOFF = scene_unit(60.0, kpc)

# Orbit, in the horizontal plane
INITIAL_DISTANCE = scene_unit(80.0, kpc)
PERICENTER = scene_unit(8.0, kpc)  # closest approach, if the galaxies were point masses

# Orientation of the discs: inclination from the orbital plane, then rotation around its normal, in degrees.
# Discs rotating in the same direction as the orbit (inclination < 90) develop the longest tails.
ORIENTATIONS = [(15, 0), (60, -30)]

# Colors of the disc and the bulge of each galaxy
COLORS = [
    ([0.45, 0.65, 1.0, 1], [0.85, 0.92, 1.0, 1]),
    ([1.0, 0.55, 0.35, 1], [1.0, 0.88, 0.6, 1]),
]

PLUGINS = SIMULATION_PLUGINS + [
    "Sofa.Component.Topology.Container.Dynamic",  # EdgeSetTopologyContainer
]


def add_particles(node, masses, **state):
    """Add to the node the mechanical state of the particles, their mass, and their mutual gravity"""
    particles = node.addObject("MechanicalObject", name="particles", template="CudaVec3f", **state)
    # DiagonalMass requires a topology with at least one element. This edge is a placeholder: it has no effect, as the
    # masses are given explicitly.
    node.addObject("EdgeSetTopologyContainer", name="topology", nbPoints=len(masses), edges=[[0, 1]])
    node.addObject("DiagonalMass", name="mass", template="CudaVec3f,CudaVec3f", vertexMass=masses)
    node.addObject("BarnesHutGravityForceField", name="gravity", template="CudaVec3f", gravitationalConstant=G,
                   particleMass=masses, softening=SOFTENING, openingAngle=OPENING_ANGLE)
    return particles


def compute_acceleration(positions, masses):
    """Acceleration of the particles, evaluated by a time step of a temporary simulation"""
    root = Sofa.Core.Node("root")
    root.gravity = [0, 0, 0]
    root.addObject("RequiredPlugin", pluginName=PLUGINS)
    root.addObject("DefaultAnimationLoop")
    root.addObject("CentralDifferenceIntegrationScheme")
    particles = add_particles(root, masses, position=positions)
    Sofa.Simulation.initRoot(root)
    Sofa.Simulation.animate(root, DT)
    acceleration = particles.force.array().astype(np.float64) / masses[:, None]
    Sofa.Simulation.unload(root)
    return acceleration


def cumulative_integral(y, x):
    """Integral of y from x[0] to each x (trapezoidal rule)"""
    return np.append(0, np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def halo_profile():
    """Density and enclosed mass of a halo, sampled at increasing radii"""
    radii = np.geomspace(1e-3 * HALO_RADIUS, 3 * HALO_CUTOFF, 2000)
    density = HALO_MASS * HALO_RADIUS / (2 * np.pi * radii * (radii + HALO_RADIUS)**3)
    density *= np.exp(-(radii / HALO_CUTOFF)**2)
    return radii, density, cumulative_integral(4 * np.pi * radii**2 * density, radii)


def create_halo(n, rng):
    """Positions and velocities of the particles of a halo close to equilibrium with the disc and the bulge"""
    radii, density, halo_mass = halo_profile()
    r = np.interp(rng.uniform(0, halo_mass[-1], n), halo_mass, radii)
    positions = r[:, None] * random_directions(rng, n)

    # Random velocities balance the weight (isotropic Jeans equation). The disc is considered as spherical.
    mass = (halo_mass
            + BULGE_MASS * (1 + (BULGE_RADIUS / radii)**2)**-1.5
            + DISC_MASS * (1 - (1 + radii / DISC_RADIUS) * np.exp(-radii / DISC_RADIUS)))
    pull = G * mass / radii**2
    pressure = cumulative_integral(density * pull, radii)
    pressure = pressure[-1] - pressure
    sigma = np.interp(r, radii, np.sqrt(pressure / density))
    velocities = sigma[:, None] * rng.normal(size=(n, 3))

    # Slow down the few particles which would escape
    potential = cumulative_integral(pull, radii)
    potential -= potential[-1] + G * mass[-1] / radii[-1]
    max_speed = 0.95 * np.sqrt(-2 * np.interp(r, radii, potential))
    speed = np.linalg.norm(velocities, axis=1)
    velocities *= np.minimum(1, max_speed / speed)[:, None]

    return positions - positions.mean(axis=0), velocities - velocities.mean(axis=0)


def rotation(inclination, node_angle):
    """Rotation around x by the inclination, then around z. Angles in degrees"""
    i, a = np.radians([inclination, node_angle])
    around_x = np.array([[1, 0, 0], [0, np.cos(i), -np.sin(i)], [0, np.sin(i), np.cos(i)]])
    around_z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return around_z @ around_x


def parabolic_orbit(distance, pericenter, total_mass):
    """Relative position and velocity of two point masses on a parabolic orbit in the xy plane, before the encounter"""
    speed = np.sqrt(2 * G * total_mass / distance)
    tangential = np.sqrt(2 * G * total_mass * pericenter) / distance  # conservation of the angular momentum
    return np.array([distance, 0, 0]), np.array([-np.sqrt(speed**2 - tangential**2), tangential, 0])


def create_collision(n_bulge, n_disc, n_halo, rng):
    """
    Positions, velocities and masses of the particles. For each galaxy: bulge, disc, then halo.

    The orbit lies in the xy plane, and the center of mass is at rest at the origin.
    """
    star_mass = (DISC_MASS + BULGE_MASS) / (n_bulge + n_disc)
    halo_mass = halo_profile()[2][-1]
    galaxy_masses = np.repeat([star_mass, halo_mass / n_halo], [n_bulge + n_disc, n_halo])
    offset, relative_velocity = parabolic_orbit(INITIAL_DISTANCE, PERICENTER, 2 * galaxy_masses.sum())

    positions, velocities = [], []
    for side, orientation in zip((-0.5, 0.5), ORIENTATIONS):
        x_stars, v_stars, _ = create_galaxy(n_bulge, n_disc, star_mass, rng)
        x_halo, v_halo = create_halo(n_halo, rng)
        R = rotation(*orientation)
        positions.append(np.concatenate([x_stars, x_halo]) @ R.T + side * offset)
        velocities.append(np.concatenate([v_stars, v_halo]) @ R.T + side * relative_velocity)
    return np.concatenate(positions), np.concatenate(velocities), np.tile(galaxy_masses, 2)


def createScene(root, n_particles=100_000, seed=1):
    """n_particles is the total number of particles: half of them are stars, the others are dark matter"""
    root.dt = DT
    root.gravity = [0, 0, 0]
    root.bbox = [[-INITIAL_DISTANCE] * 3, [INITIAL_DISTANCE] * 3]

    root.addObject("RequiredPlugin", pluginName=PLUGINS + [
        "Sofa.Component.Mapping.Linear",  # SubsetMapping
        "Sofa.Component.Setting",  # BackgroundSetting
        "Sofa.Component.StateContainer",  # MechanicalObject
        "Sofa.Component.Visual",  # InteractiveCamera, VisualPointCloud, VisualStyle
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("DefaultVisualManagerLoop")
    root.addObject("VisualStyle", displayFlags="showVisual hideBehavior")
    root.addObject("BackgroundSetting", color=[0, 0, 0.02, 1])
    root.addObject("InteractiveCamera", position=scene_unit([0, 110, 70], kpc), lookAt=[0, 0, 0])

    n_halo = n_particles // 4
    n_stars = n_particles // 2 - n_halo
    n_bulge = round(n_stars * BULGE_MASS / (DISC_MASS + BULGE_MASS))
    positions, velocities, masses = create_collision(n_bulge, n_stars - n_bulge, n_halo, np.random.default_rng(seed))

    # In the leapfrog scheme, velocities are staggered: the scheme expects v(-dt/2) with x(0).
    velocities -= 0.5 * DT * compute_acceleration(positions, masses)

    # From the xy plane to the horizontal plane xz (y is up)
    positions, velocities = (a[:, [0, 2, 1]] * [1, 1, -1] for a in (positions, velocities))

    galaxies = root.addChild("Galaxies")
    galaxies.addObject("CentralDifferenceIntegrationScheme", name="leapfrog", rayleighMass=0)
    add_particles(galaxies, masses, position=positions, velocity=velocities)

    # Copy of the positions on the CPU, for the rendering
    no_feedback = dict(mapForces=False, mapMasses=False, mapConstraints=False)
    visual = galaxies.addChild("Visual")
    visual.addObject("MechanicalObject", name="particles", template="Vec3")
    visual.addObject("IdentityMapping", template="CudaVec3f,Vec3", **no_feedback)

    # A VisualPointCloud has a single color: one is created for each population of stars
    for i, (disc_color, bulge_color) in enumerate(COLORS):
        first = i * (n_stars + n_halo)
        for name, begin, end, color in [("Bulge", first, first + n_bulge, bulge_color),
                                        ("Disc", first + n_bulge, first + n_stars, disc_color)]:
            population = visual.addChild(f"{name}{i + 1}")
            population.addObject("MechanicalObject", name="stars", template="Vec3")
            population.addObject("SubsetMapping", indices=np.arange(begin, end), handleTopologyChange=False,
                                 **no_feedback)
            population.addObject("VisualPointCloud", position="@stars.position", drawMode="Point",
                                 pointSize=1, color=color)


def main():
    import argparse
    import SofaImGui
    import Sofa.Gui

    parser = argparse.ArgumentParser(description="Collision of two galaxies on the GPU")
    parser.add_argument("--particles", type=int, default=100_000,
                        help="number of particles, half of them being stars (default %(default)s)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random initial state (default %(default)s)")
    args = parser.parse_args()

    root = Sofa.Core.Node("root")
    createScene(root, n_particles=args.particles, seed=args.seed)
    Sofa.Simulation.initRoot(root)

    Sofa.Gui.GUIManager.Init("galaxy_collision", "imgui")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1600, 900)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()


if __name__ == "__main__":
    main()
