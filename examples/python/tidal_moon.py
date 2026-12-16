# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
An elastic moon deformed by the tides of its planet, with gravity and elasticity computed on the GPU.

The moon follows an eccentric orbit. The planet attracts the near side of the moon more than its far side: at each
close passage, the moon is stretched towards the planet. Then, it moves away and keeps vibrating. The color is the
elevation of the surface, compared to the moon at rest. The camera follows the moon.

Nothing is prescribed. The moon is a finite element mesh, and two force fields are applied to its nodes:

 * NBodyGravityForceField: attraction between all the particles, i.e. the nodes of the moon and the planet. It results
   in the orbit, the tides, and the weight of the moon.
 * CudaCorotationalFEMForceField: elasticity of the moon. The corotational formulation supports the large rotations.

The planet is a single particle. It is free to move: it revolves around the common center of mass.

A real moon is much stiffer, and the deformation would be invisible: here, the material is about six times softer than
ice. The moon shrinks under its own weight, so the mesh is first relaxed in a temporary simulation.

See galaxy.py for the time integration. The scheme is explicit: the time step is limited by the time needed by an
elastic wave to cross the smallest element.

Units: megameter (1000 km), hour and 1e21 kg.

Usage: `runSofa tidal_moon.py` or `python tidal_moon.py [--resolution N]`
"""
import itertools

import numpy as np

import Sofa
import Sofa.Simulation
from Sofa.Units.Core import ScaledUnit
from Sofa.Units.Definitions import kg, m, s
from Sofa.Units.UnitSystem import MechanicalUnitSystem

Mm = ScaledUnit(m, 1e6)  # megameter
hour = ScaledUnit(s, 3600)

scene_unit = MechanicalUnitSystem(time=hour, length=Mm, mass=ScaledUnit(kg, 1e21))

# All the constants below are converted: they are plain numbers expressed in the units of the scene
G = scene_unit(6.6743e-11, m**3 / (kg * s**2))  # gravitational constant

MOON_RADIUS = scene_unit(1.0, Mm)  # before it shrinks under its own weight
MOON_DENSITY = scene_unit(2000.0, kg / m**3)
MOON_YOUNG_MODULUS = scene_unit(1.5e9, kg / (m * s**2))
MOON_POISSON_RATIO = 0.4

PLANET_MASS = scene_unit(2.5e23, kg)  # 30 times the moon
PLANET_RADIUS = scene_unit(2.5, Mm)  # only for the rendering
PLANET_COLOR = "#c9a06c"
VIEW_RADIUS = scene_unit(5.0, Mm)

# Orbit. If the closest approach is reduced, the tides get too strong for linear elasticity
PERICENTER = scene_unit(6.3, Mm)
ECCENTRICITY = 0.4

KM = 1000.0  # kilometers in a megameter
MAX_ELEVATION = 100.0  # km. Range of the colors

PLANET = 0  # index of the planet in the mechanical state. The nodes of the moon follow, starting by its center
MOON_CENTER = 1

PLUGINS = [
    "SOFA.Astrophysics",  # NBodyGravityForceField
    "Sofa.Component.IntegrationScheme.Forward",  # CentralDifferenceIntegrationScheme
    "Sofa.Component.Topology.Container.Dynamic",  # TetrahedronSetTopologyContainer
    "SofaCUDA.Component",  # CudaCorotationalFEMForceField, and GPU versions of DiagonalMass, MechanicalObject
]


def create_ball(n):
    """
    Mesh of the unit ball: nodes, tetrahedra and triangles of the surface. The first node is the center.

    An icosahedron is divided into 20 n^3 tetrahedra, and then inflated. The elements have similar sizes: a few small
    ones would reduce the time step.
    """
    golden = (1 + np.sqrt(5)) / 2
    corners = np.array([p for a, b in itertools.product([-1, 1], [-golden, golden])
                        for p in ([0, a, b], [a, b, 0], [b, 0, a])])
    distances = np.linalg.norm(corners[:, None] - corners, axis=2)
    faces = [f for f in itertools.combinations(range(12), 3)
             if all(distances[i, j] < 2.1 for i, j in itertools.combinations(f, 2))]

    # Subdivision of the tetrahedron n >= x >= y >= z >= 0. Each unit cube is made of 6 tetrahedra, which are the paths
    # from a corner to the opposite one along the edges. They are either inside, or outside.
    cubes = np.array(list(itertools.product(range(n), repeat=3)))
    paths = np.array([np.cumsum([np.zeros(3, int), *np.eye(3, dtype=int)[list(order)]], axis=0)
                      for order in itertools.permutations(range(3))])
    lattice = (cubes[:, None, None] + paths).reshape(-1, 4, 3)
    x, y, z = np.moveaxis(lattice, 2, 0)
    lattice = lattice[np.all((x >= y) & (y >= z), axis=1)]

    # Each face of the icosahedron, with the center, is a tetrahedron. x is constant on the planes parallel to the face.
    layers = np.tile(lattice[..., 0], (len(faces), 1))
    points = np.concatenate([lattice @ np.array([a, b - a, c - b]) for a, b, c in corners[faces]]) / n

    # Inflate: a layer of the icosahedron becomes a sphere
    norms = np.linalg.norm(points, axis=2, keepdims=True)
    points *= np.divide(layers[..., None] / n, norms, out=np.zeros_like(norms), where=norms > 0)

    # Merge the nodes shared by several elements. The lattice is much coarser than the rounding.
    _, first, tetrahedra = np.unique(np.round(points.reshape(-1, 3), 6) + 0.0, axis=0, return_index=True,
                                     return_inverse=True)
    nodes, layers, tetrahedra = points.reshape(-1, 3)[first], layers.reshape(-1)[first], tetrahedra.reshape(-1, 4)
    order = np.argsort(layers, kind="stable")  # from the center to the surface
    nodes, layers, tetrahedra = nodes[order], layers[order], np.argsort(order)[tetrahedra]

    # Orientation: positive volumes, and normals of the triangles towards the outside
    flipped = signed_volumes(nodes, tetrahedra) < 0
    tetrahedra[flipped] = tetrahedra[flipped][:, [0, 1, 3, 2]]
    triangles = np.concatenate([tetrahedra[:, f] for f in ([1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1])])
    triangles = triangles[np.all(layers[triangles] == n, axis=1)]
    return nodes, tetrahedra, triangles


def signed_volumes(nodes, tetrahedra):
    a, b, c, d = np.moveaxis(nodes[tetrahedra], 1, 0)
    return np.sum(np.cross(b - a, c - a) * (d - a), axis=1) / 6


def create_moon(resolution):
    """Nodes, mass of the nodes, tetrahedra and triangles of the moon, without any load"""
    nodes, tetrahedra, triangles = create_ball(resolution)
    nodes *= MOON_RADIUS
    element_masses = MOON_DENSITY * signed_volumes(nodes, tetrahedra)
    masses = np.bincount(tetrahedra.ravel(), np.repeat(element_masses / 4, 4))
    return nodes, masses, tetrahedra, triangles


def time_step(resolution):
    """A fraction of the time needed by a compression wave to cross an element"""
    nu = MOON_POISSON_RATIO
    wave_speed = np.sqrt(MOON_YOUNG_MODULUS * (1 - nu) / ((1 + nu) * (1 - 2 * nu) * MOON_DENSITY))
    return 0.25 * MOON_RADIUS / resolution / wave_speed


def add_bodies(node, masses, tetrahedra, resolution, **state):
    """Add to the node the mechanical state of the planet and the moon, their mass, the gravity and the elasticity"""
    bodies = node.addObject("MechanicalObject", name="bodies", template="CudaVec3f", **state)
    node.addObject("TetrahedronSetTopologyContainer", name="topology", nbPoints=len(masses), tetrahedra=tetrahedra)
    node.addObject("DiagonalMass", name="mass", template="CudaVec3f,CudaVec3f", vertexMass=masses)
    # The softening is half the distance between two nodes: a node represents the matter around it
    node.addObject("NBodyGravityForceField", name="gravity", template="CudaVec3f", gravitationalConstant=G,
                   particleMass=masses, softening=0.5 * MOON_RADIUS / resolution)
    # With this rotation method, the elastic forces preserve the energy and the angular momentum. The default one,
    # "triangle", is faster but does not: the moon starts to spin, and is eventually destroyed after a few revolutions.
    node.addObject("CudaCorotationalFEMForceField", name="elasticity", template="CudaVec3f,Tetrahedron",
                   topology="@topology", youngModulus=MOON_YOUNG_MODULUS, poissonRatio=MOON_POISSON_RATIO,
                   rotationMethod="polar_affine")
    return bodies


def relax(rest_positions, masses, tetrahedra, resolution):
    """
    Positions of the moon in equilibrium under its own weight.

    This is the result of a temporary simulation, with damping, and with a planet too light to attract the moon.
    """
    far_planet = masses.copy()
    far_planet[PLANET] *= 1e-9
    frequency = np.sqrt(4 / 3 * np.pi * G * MOON_DENSITY)  # order of magnitude of the vibrations of the moon

    root = Sofa.Core.Node("root")
    root.gravity = [0, 0, 0]
    root.addObject("RequiredPlugin", pluginName=PLUGINS)
    root.addObject("DefaultAnimationLoop")
    root.addObject("CentralDifferenceIntegrationScheme", rayleighMass=2 * frequency)
    bodies = add_bodies(root, far_planet, tetrahedra, resolution, position=rest_positions,
                        rest_position=rest_positions)
    Sofa.Simulation.initRoot(root)
    dt = time_step(resolution)
    for _ in range(round(15 / (frequency * dt))):
        Sofa.Simulation.animate(root, dt)
    positions = bodies.position.array().astype(np.float64)
    Sofa.Simulation.unload(root)
    return positions


def place_on_orbit(positions, masses, dt):
    """
    Move the moon to the most distant point of its orbit. Return the positions and the velocities.

    The orbit is in the horizontal plane xz. The moon does not spin. The center of mass of the system is at rest at the
    origin.
    """
    moon_mass = masses[MOON_CENTER:].sum()
    total_mass = moon_mass + masses[PLANET]
    distance = PERICENTER * (1 + ECCENTRICITY) / (1 - ECCENTRICITY)
    speed = np.sqrt(G * total_mass * (1 - ECCENTRICITY) / distance)

    shares = np.where(np.arange(len(masses)) == PLANET, -moon_mass, masses[PLANET]) / total_mass
    positions = positions.copy()
    positions[PLANET] = 0
    positions[MOON_CENTER:] -= np.average(positions[MOON_CENTER:], axis=0, weights=masses[MOON_CENTER:])
    positions += np.outer(shares, [distance, 0, 0])

    # In the leapfrog scheme, velocities are staggered: the scheme expects v(-dt/2) with x(0). The moon is in
    # equilibrium, so only the acceleration along the orbit matters. The tides are negligible at this distance.
    pull = G * total_mass / distance**2
    velocities = np.outer(shares, [0.5 * dt * pull, 0, -speed])
    return positions, velocities


def orbital_period(masses):
    semi_major_axis = PERICENTER / (1 - ECCENTRICITY)
    return 2 * np.pi * np.sqrt(semi_major_axis**3 / (G * masses.sum()))


class MoonController(Sofa.Core.Controller):
    """
    Update the rendering: the camera follows the moon, and the color of the surface is its elevation, i.e. the distance
    to the center of the moon, compared to the moon at rest.
    """

    def __init__(self, bodies, display, camera, surface, masses, radii, center, **kwargs):
        super().__init__(**kwargs)
        self.bodies = bodies
        self.display = display
        self.camera = camera
        self.surface = surface
        self.weights = masses[MOON_CENTER:] / masses[MOON_CENTER:].sum()
        self.radii = radii
        self.center = center

    def onAnimateEndEvent(self, _):
        positions = self.bodies.position.array()
        center = self.weights @ positions[MOON_CENTER:]
        elevation = np.linalg.norm(positions[self.surface] - center, axis=1) - self.radii
        self.display.pointData = elevation * KM

        # The camera is translated, so it can still be moved with the mouse
        translation = center - self.center
        self.camera.position = self.camera.position.array() + translation
        self.camera.lookAt = self.camera.lookAt.array() + translation
        self.center = center


def createScene(root, resolution=10):
    dt = time_step(resolution)
    apocenter = PERICENTER * (1 + ECCENTRICITY) / (1 - ECCENTRICITY)

    root.dt = dt
    root.gravity = [0, 0, 0]

    root.addObject("RequiredPlugin", pluginName=PLUGINS + [
        "Sofa.Component.Mapping.Linear",  # SubsetMapping
        "Sofa.Component.Setting",  # BackgroundSetting
        "Sofa.Component.StateContainer",  # MechanicalObject
        "Sofa.Component.Topology.Container.Constant",  # MeshTopology
        "Sofa.Component.Visual",  # InteractiveCamera, TrailRenderer, VisualPointCloud, VisualStyle
        "Sofa.GL.Component.Rendering2D",  # OglColorMap
        "Sofa.GL.Component.Rendering3D",  # DataDisplay
    ])
    root.addObject("DefaultAnimationLoop")
    root.addObject("DefaultVisualManagerLoop")
    root.addObject("VisualStyle", displayFlags="showVisual hideBehavior")
    root.addObject("BackgroundSetting", color=[0, 0, 0.02, 1])

    nodes, node_masses, tetrahedra, triangles = create_moon(resolution)
    tetrahedra, triangles = tetrahedra + MOON_CENTER, triangles + MOON_CENTER
    masses = np.concatenate([[PLANET_MASS], node_masses])
    rest_positions = np.concatenate([[[-apocenter, 0, 0]], nodes])

    relaxed = relax(rest_positions, masses, tetrahedra, resolution)
    positions, velocities = place_on_orbit(relaxed, masses, dt)

    # The GUI fits the initial view to this box
    center = np.average(positions[MOON_CENTER:], axis=0, weights=node_masses)
    root.bbox = [list(center - VIEW_RADIUS), list(center + VIEW_RADIUS)]
    # By default, the clipping planes depend on the box: the planet would be clipped
    camera = root.addObject("InteractiveCamera", position=center + scene_unit([0, 10, 10], Mm), lookAt=center,
                            computeZClip=False, zNear=scene_unit(0.1, Mm), zFar=scene_unit(200.0, Mm))

    surface, surface_triangles = np.unique(triangles, return_inverse=True)
    surface_triangles = surface_triangles.reshape(-1, 3)
    radii = np.linalg.norm(relaxed[surface] - relaxed[MOON_CENTER], axis=1)

    no_feedback = dict(mapForces=False, mapMasses=False, mapConstraints=False)
    with root.addChild("System") as system:
        system.addObject("CentralDifferenceIntegrationScheme", name="leapfrog", rayleighMass=0)
        add_bodies(system, masses, tetrahedra, resolution, position=positions, velocity=velocities,
                   rest_position=rest_positions)

        # Copy of the positions on the CPU, for the rendering
        with system.addChild("Visual") as visual:
            bodies = visual.addObject("MechanicalObject", name="bodies", template="Vec3")
            visual.addObject("IdentityMapping", template="CudaVec3f,Vec3", **no_feedback)

            with visual.addChild("Planet") as planet:
                planet.addObject("MechanicalObject", name="center", template="Vec3")
                planet.addObject("SubsetMapping", indices=[PLANET], handleTopologyChange=False, **no_feedback)
                planet.addObject("VisualPointCloud", position="@center.position", drawMode="Sphere",
                                 sphereRadius=[PLANET_RADIUS], color=PLANET_COLOR)

            with visual.addChild("Trail") as trail:
                trail.addObject("MechanicalObject", name="center", template="Vec3")
                trail.addObject("SubsetMapping", indices=[MOON_CENTER], handleTopologyChange=False, **no_feedback)
                trail.addObject("TrailRenderer", template="Vec3", position="@center.position", thickness=1.5,
                                nbSteps=round(orbital_period(masses) / dt), color="#8090b020 #8090b0ff")

            with visual.addChild("MoonSurface") as moon_surface:
                moon_surface.addObject("MeshTopology", name="topology", triangles=surface_triangles)
                moon_surface.addObject("OglColorMap", name="colorMap", colorScheme="Blue to Red", showLegend=True,
                                       legendTitle="Elevation (km)", min=-MAX_ELEVATION, max=MAX_ELEVATION)
                display = moon_surface.addObject("DataDisplay", name="surface", topology="@topology",
                                                 colorMap="@colorMap", pointData=np.zeros(len(surface)),
                                                 userRange=[-MAX_ELEVATION, MAX_ELEVATION], maximalRange=False)
                moon_surface.addObject("SubsetMapping", indices=surface, handleTopologyChange=False, **no_feedback)

    root.addObject(MoonController(bodies, display, camera, surface, masses, radii, center, name="moonController"))


def main():
    import argparse
    import SofaImGui
    import Sofa.Gui

    parser = argparse.ArgumentParser(description="Simulation of a moon deformed by tides on the GPU")
    parser.add_argument("--resolution", type=int, default=10,
                        help="number of elements along the radius of the moon (default %(default)s)")
    args = parser.parse_args()

    root = Sofa.Core.Node("root")
    createScene(root, resolution=args.resolution)
    Sofa.Simulation.initRoot(root)

    Sofa.Gui.GUIManager.Init("tidal_moon", "imgui")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1600, 900)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()


if __name__ == "__main__":
    main()
