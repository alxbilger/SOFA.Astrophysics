# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
"""
Three bodies chasing each other along a figure-eight, with gravity computed on the GPU.

In general, the motion of three bodies is chaotic. This is a remarkable exception: three equal masses follow the same
closed curve, separated by a third of the period. The curve is not prescribed: it results from the mutual attraction of
the bodies, computed by NBodyGravityForceField (CUDA device required), and from their initial state.

This orbit is stable: small numerical errors do not destroy it. Change an initial velocity by a few percent to see the
figure-eight drift.

The trail of each body covers a third of the period, so the three trails complete the curve.

See galaxy.py for the time integration.

Units: the problem is dimensionless. The gravitational constant and the masses are equal to 1.

References:
 * C. Moore, "Braids in classical dynamics", 1993 (discovery)
 * A. Chenciner and R. Montgomery, "A remarkable periodic solution of the three-body problem in the case of equal
   masses", 2000 (proof of existence, and initial state computed by C. Simo)

Usage: `runSofa figure_eight.py` or `python figure_eight.py`
"""
import numpy as np

import Sofa
import Sofa.Simulation

G = 1.0
MASS = 1.0  # of each body

# Initial state: the third body is in the middle of the two others. The orbit is in the plane xy.
POSITIONS = np.array([[0.97000436, -0.24308753, 0], [-0.97000436, 0.24308753, 0], [0, 0, 0]])
VELOCITIES = np.array([[0.46620368, 0.43236573, 0], [0.46620368, 0.43236573, 0], [-0.93240737, -0.86473146, 0]])
PERIOD = 6.32591398

STEPS_PER_PERIOD = 1200  # a multiple of 3, as the bodies are separated by a third of the period
DT = PERIOD / STEPS_PER_PERIOD

BODY_RADIUS = 0.05  # only for the rendering
COLORS = {"Red": "#ff6655", "Green": "#66dd88", "Blue": "#5599ff"}

PLUGINS = [
    "SOFA.Astrophysics",  # NBodyGravityForceField
    "Sofa.Component.IntegrationScheme.Forward",  # CentralDifferenceIntegrationScheme
    "Sofa.Component.Mapping.Linear",  # SubsetMapping
    "Sofa.Component.Setting",  # BackgroundSetting
    "Sofa.Component.StateContainer",  # MechanicalObject
    "Sofa.Component.Visual",  # InteractiveCamera, TrailRenderer, VisualPointCloud, VisualStyle
    "SofaCUDA.Component",  # GPU versions of IdentityMapping, MechanicalObject, UniformMass
]


def compute_acceleration(positions):
    """Acceleration of each body, due to the two others"""
    d = positions[None] - positions[:, None]
    r = np.linalg.norm(d, axis=2)
    np.fill_diagonal(r, np.inf)  # no action on itself
    return G * MASS * np.sum(d / r[..., None]**3, axis=1)


def createScene(root):
    root.dt = DT
    root.gravity = [0, 0, 0]
    root.bbox = [[-1.2, -0.5, -0.1], [1.2, 0.5, 0.1]]

    root.addObject("RequiredPlugin", pluginName=PLUGINS)
    root.addObject("DefaultAnimationLoop")
    root.addObject("DefaultVisualManagerLoop")
    root.addObject("VisualStyle", displayFlags="showVisual hideBehavior")
    root.addObject("BackgroundSetting", color=[0, 0, 0.02, 1])
    root.addObject("InteractiveCamera", position=[0, 0, 3], lookAt=[0, 0, 0])

    # In the leapfrog scheme, velocities are staggered: the scheme expects v(-dt/2) with x(0)
    velocities = VELOCITIES - 0.5 * DT * compute_acceleration(POSITIONS)

    with root.addChild("System") as system:
        system.addObject("CentralDifferenceIntegrationScheme", name="leapfrog", rayleighMass=0)
        system.addObject("MechanicalObject", name="bodies", template="CudaVec3f", position=POSITIONS,
                         velocity=velocities)
        system.addObject("UniformMass", name="mass", template="CudaVec3f", vertexMass=MASS)
        system.addObject("NBodyGravityForceField", name="gravity", template="CudaVec3f", gravitationalConstant=G,
                         particleMass=MASS)

        # Copy of the positions on the CPU, for the rendering
        no_feedback = dict(mapForces=False, mapMasses=False, mapConstraints=False)
        with system.addChild("Visual") as visual:
            visual.addObject("MechanicalObject", name="bodies", template="Vec3")
            visual.addObject("IdentityMapping", template="CudaVec3f,Vec3", **no_feedback)

            for i, (name, color) in enumerate(COLORS.items()):
                with visual.addChild(name) as body:
                    body.addObject("MechanicalObject", name="center", template="Vec3")
                    body.addObject("SubsetMapping", indices=[i], handleTopologyChange=False, **no_feedback)
                    body.addObject("VisualPointCloud", position="@center.position", drawMode="Sphere",
                                   sphereRadius=[BODY_RADIUS], color=color)
                    body.addObject("TrailRenderer", template="Vec3", position="@center.position", thickness=2,
                                   nbSteps=STEPS_PER_PERIOD // 3, color=f"{color}50 {color}ff")


def main():
    import SofaImGui
    import Sofa.Gui

    root = Sofa.Core.Node("root")
    createScene(root)
    Sofa.Simulation.initRoot(root)

    Sofa.Gui.GUIManager.Init("figure_eight", "imgui")
    Sofa.Gui.GUIManager.createGUI(root, __file__)
    Sofa.Gui.GUIManager.SetDimension(1600, 900)
    Sofa.Gui.GUIManager.MainLoop(root)
    Sofa.Gui.GUIManager.closeGUI()


if __name__ == "__main__":
    main()
