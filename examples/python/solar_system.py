# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
N-body simulation of the solar system, with gravity computed on the GPU.

The Sun, the eight planets and the main asteroid belt start from their configuration on January 1st, 2000 (epoch
J2000). The orbits are not prescribed: they result from the mutual attraction of all the bodies, computed by
NBodyGravityForceField (CUDA device required). The sum is exact, without softening: contrary to the particles of a
galaxy, each body is a real, compact object.

The positions of the planets are realistic, from their orbital elements. The asteroids are random: they only follow the
overall distribution of the main belt, and share its total mass.

The distances are to scale, but not the sizes: at this scale, even the Sun would be invisible. The trail of a planet
covers one revolution, or less for the planets beyond Jupiter.

See galaxy.py for the time integration.

Units: astronomical unit, day and solar mass. A time step is one day, so the simulation time is the number of days
since J2000. Mercury, the fastest planet, makes a revolution in 88 steps, and Neptune in 60 000 steps.

Usage: `runSofa solar_system.py` or `python solar_system.py [--asteroids N]`
"""
import numpy as np

import Sofa
import Sofa.Simulation
from Sofa.Units.Core import ScaledUnit
from Sofa.Units.Definitions import kg, m, s
from Sofa.Units.UnitSystem import MechanicalUnitSystem

# Astronomical units, not provided by Sofa.Units
au = ScaledUnit(m, 1.495978707e11)  # astronomical unit
day = ScaledUnit(s, 24 * 3600)
Msun = ScaledUnit(kg, 1.98841e30)  # solar mass

scene_unit = MechanicalUnitSystem(time=day, length=au, mass=Msun)

# All the constants below are converted: they are plain numbers expressed in the units of the scene
G = scene_unit(6.6743e-11, m**3 / (kg * s**2))  # gravitational constant
DT = scene_unit(1.0, day)

SUN_MASS = scene_unit(1.0, Msun)
SUN_RADIUS = scene_unit(0.2, au)  # displayed radius, ~40 times the real one
SUN_COLOR = "#ffd24d"

# Mass, as the ratio between the mass of the Sun and the mass of the planet, then orbital elements at J2000, relative to
# the ecliptic: semi-major axis (au), eccentricity, inclination, mean longitude, longitude of the perihelion and
# longitude of the ascending node (degrees). Source: E. M. Standish, "Keplerian Elements for Approximate Positions of the
# Major Planets", JPL. The Earth stands for the Earth and the Moon, located at their center of mass.
# The last columns are the displayed radius (au), exaggerated and not to scale, and the color.
PLANETS = {
    "Mercury": (6023600.0, 0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593, 0.03, "#b5a79a"),
    "Venus": (408523.71, 0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255, 0.05, "#f0d9a0"),
    "Earth": (328900.56, 1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0, 0.05, "#4d94ff"),
    "Mars": (3098708.0, 1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891, 0.04, "#ff6640"),
    "Jupiter": (1047.3486, 5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909, 0.16, "#e0b088"),
    "Saturn": (3497.898, 9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448, 0.14, "#f0dc9c"),
    "Uranus": (22902.98, 19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503, 0.12, "#99e6e6"),
    "Neptune": (19412.24, 30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574, 0.12, "#5078ff"),
}

BELT_MASS = scene_unit(2.39e21, kg)
BELT_INNER = scene_unit(2.1, au)  # range of the semi-major axes
BELT_OUTER = scene_unit(3.3, au)
BELT_ECCENTRICITY = 0.1  # modes of the Rayleigh distributions
BELT_INCLINATION = 6.0  # degrees
ASTEROID_COLOR = "#8c857a"

VIEW_RADIUS = scene_unit(5.5, au)
MAX_TRAIL = 4500  # in time steps. A bit more than one revolution of Jupiter

PLUGINS = [
    "SOFA.Astrophysics",  # NBodyGravityForceField
    "Sofa.Component.IntegrationScheme.Forward",  # CentralDifferenceIntegrationScheme
    "Sofa.Component.Mapping.Linear",  # SubsetMapping
    "Sofa.Component.Setting",  # BackgroundSetting
    "Sofa.Component.StateContainer",  # MechanicalObject
    "Sofa.Component.Topology.Container.Dynamic",  # EdgeSetTopologyContainer
    "Sofa.Component.Visual",  # InteractiveCamera, TrailRenderer, VisualPointCloud, VisualStyle
    "SofaCUDA.Component",  # GPU versions of DiagonalMass, IdentityMapping, MechanicalObject
]


def orbital_period(semi_major_axis, mass):
    """Period of a body of the given mass around the Sun (Kepler's third law)"""
    return 2 * np.pi * np.sqrt(semi_major_axis**3 / (G * (SUN_MASS + mass)))


def orbit_to_cartesian(masses, a, e, inclination, mean_longitude, perihelion, node):
    """
    Positions and velocities relative to the Sun, from arrays of orbital elements. Angles in degrees.

    The ecliptic is the xy plane.
    """
    inclination, mean_longitude, perihelion, node = np.radians([inclination, mean_longitude, perihelion, node])

    # Kepler's equation, by Newton's method: E - e sin(E) = M
    M = np.remainder(mean_longitude - perihelion + np.pi, 2 * np.pi) - np.pi
    E = M + e * np.sin(M)
    for _ in range(10):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))

    # In the plane of the orbit: p points towards the perihelion, q is 90 degrees ahead
    b = a * np.sqrt(1 - e**2)
    E_rate = np.sqrt(G * (SUN_MASS + masses) / a**3) / (1 - e * np.cos(E))
    x_p, x_q = a * (np.cos(E) - e), b * np.sin(E)
    v_p, v_q = -a * np.sin(E) * E_rate, b * np.cos(E) * E_rate

    w = perihelion - node  # argument of the perihelion
    cos_w, sin_w, cos_n, sin_n = np.cos(w), np.sin(w), np.cos(node), np.sin(node)
    cos_i, sin_i = np.cos(inclination), np.sin(inclination)
    p = np.array([cos_w * cos_n - sin_w * sin_n * cos_i, cos_w * sin_n + sin_w * cos_n * cos_i, sin_w * sin_i])
    q = np.array([-sin_w * cos_n - cos_w * sin_n * cos_i, -sin_w * sin_n + cos_w * cos_n * cos_i, cos_w * sin_i])
    return (x_p * p + x_q * q).T, (v_p * p + v_q * q).T


def compute_acceleration(positions, masses, n_attractors):
    """Acceleration of all the bodies, due to the first ones only"""
    acceleration = np.zeros_like(positions)
    for j in range(n_attractors):
        d = positions[j] - positions
        r2 = np.sum(d**2, axis=1)
        r2[j] = np.inf  # no action on itself
        acceleration += G * masses[j] * d / r2[:, None]**1.5
    return acceleration


def create_solar_system(n_asteroids, rng):
    """
    Positions, velocities and masses of the bodies: the Sun, the planets, then the asteroids.

    The ecliptic is the xy plane, and the center of mass is at rest at the origin.
    """
    planets = np.array([planet[:7] for planet in PLANETS.values()])
    planet_masses = SUN_MASS / planets[:, 0]
    x_planets, v_planets = orbit_to_cartesian(planet_masses, *planets[:, 1:].T)

    asteroid_masses = np.full(n_asteroids, BELT_MASS / max(n_asteroids, 1))
    x_asteroids, v_asteroids = orbit_to_cartesian(
        asteroid_masses,
        rng.uniform(BELT_INNER, BELT_OUTER, n_asteroids),
        np.minimum(rng.rayleigh(BELT_ECCENTRICITY, n_asteroids), 0.35),  # do not cross the orbit of Jupiter
        rng.rayleigh(BELT_INCLINATION, n_asteroids),
        *rng.uniform(0, 360, (3, n_asteroids)))

    masses = np.concatenate([[SUN_MASS], planet_masses, asteroid_masses])
    positions = np.concatenate([np.zeros((1, 3)), x_planets, x_asteroids])
    velocities = np.concatenate([np.zeros((1, 3)), v_planets, v_asteroids])
    positions -= np.average(positions, axis=0, weights=masses)
    velocities -= np.average(velocities, axis=0, weights=masses)
    return positions, velocities, masses


def createScene(root, n_asteroids=5_000, seed=1):
    root.dt = DT
    root.gravity = [0, 0, 0]
    # The GUI fits the initial view to this box: it is limited to the orbit of Jupiter. Zoom out to see the other planets
    root.bbox = [[-VIEW_RADIUS] * 3, [VIEW_RADIUS] * 3]

    root.addObject("RequiredPlugin", pluginName=PLUGINS)
    root.addObject("DefaultAnimationLoop")
    root.addObject("DefaultVisualManagerLoop")
    root.addObject("VisualStyle", displayFlags="showVisual hideBehavior")
    root.addObject("BackgroundSetting", color=[0, 0, 0.02, 1])
    # By default, the clipping planes depend on the box: the outer planets would be clipped
    root.addObject("InteractiveCamera", position=scene_unit([0, 9, 11], au), lookAt=[0, 0, 0],
                   computeZClip=False, zNear=scene_unit(0.05, au), zFar=scene_unit(500.0, au))

    positions, velocities, masses = create_solar_system(n_asteroids, np.random.default_rng(seed))

    # In the leapfrog scheme, velocities are staggered: the scheme expects v(-dt/2) with x(0). The attraction of the
    # asteroids is negligible here.
    velocities -= 0.5 * DT * compute_acceleration(positions, masses, n_attractors=1 + len(PLANETS))

    # From the xy plane to the horizontal plane xz (y is up)
    positions, velocities = (a[:, [0, 2, 1]] * [1, 1, -1] for a in (positions, velocities))

    system = root.addChild("SolarSystem")
    system.addObject("CentralDifferenceIntegrationScheme", name="leapfrog", rayleighMass=0)
    system.addObject("MechanicalObject", name="bodies", template="CudaVec3f", position=positions, velocity=velocities)
    # DiagonalMass requires a topology with at least one element. This edge is a placeholder: it has no effect, as the
    # masses are given explicitly.
    system.addObject("EdgeSetTopologyContainer", name="topology", nbPoints=len(masses), edges=[[0, 1]])
    system.addObject("DiagonalMass", name="mass", template="CudaVec3f,CudaVec3f", vertexMass=masses)
    system.addObject("NBodyGravityForceField", name="gravity", template="CudaVec3f", gravitationalConstant=G,
                     particleMass=masses)

    # Copy of the positions on the CPU, for the rendering
    no_feedback = dict(mapForces=False, mapMasses=False, mapConstraints=False)
    visual = system.addChild("Visual")
    visual.addObject("MechanicalObject", name="bodies", template="Vec3")
    visual.addObject("IdentityMapping", template="CudaVec3f,Vec3", **no_feedback)

    def add_visual(name, indices, **appearance):
        """A VisualPointCloud has a single color: one is created for each planet"""
        node = visual.addChild(name)
        node.addObject("MechanicalObject", name="bodies", template="Vec3")
        node.addObject("SubsetMapping", indices=indices, handleTopologyChange=False, **no_feedback)
        node.addObject("VisualPointCloud", position="@bodies.position", **appearance)
        return node

    add_visual("Sun", [0], drawMode="Sphere", sphereRadius=[SUN_RADIUS], color=SUN_COLOR)
    for i, (name, (mass_ratio, semi_major_axis, *_, radius, color)) in enumerate(PLANETS.items(), start=1):
        planet = add_visual(name, [i], drawMode="Sphere", sphereRadius=[radius], color=color)
        revolution = orbital_period(semi_major_axis, SUN_MASS / mass_ratio) / DT
        planet.addObject("TrailRenderer", template="Vec3", position="@bodies.position", thickness=1.5,
                         nbSteps=min(round(revolution), MAX_TRAIL), color=f"{color}50 {color}ff")
    if n_asteroids > 0:
        add_visual("Asteroids", np.arange(1 + len(PLANETS), len(masses)), drawMode="Point", pointSize=1,
                   color=ASTEROID_COLOR)


def main():
    import argparse
    import SofaImGui
    import Sofa.Gui

    parser = argparse.ArgumentParser(description="N-body simulation of the solar system on the GPU")
    parser.add_argument("--asteroids", type=int, default=5_000, help="number of asteroids (default %(default)s)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the random asteroids (default %(default)s)")
    args = parser.parse_args()

    root = Sofa.Core.Node("root")
    createScene(root, n_asteroids=args.asteroids, seed=args.seed)
    Sofa.Simulation.initRoot(root)

    Sofa.Gui.GUIManager.Init("solar_system", "imgui")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1600, 900)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()


if __name__ == "__main__":
    main()
