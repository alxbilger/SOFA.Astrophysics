# SOFA.Astrophysics

## Description

A SOFA plugin to simulate gravitational systems on the GPU. It depends on `SofaCUDA.Component`: CUDA is required.

| Component | Description |
|---|---|
| `NBodyGravityForceField` | Mutual gravitational attraction of all the particles (N-body problem), by direct summation, with Plummer softening |
| `BarnesHutGravityForceField` | Approximation of `NBodyGravityForceField` by the Barnes-Hut algorithm, in O(N log N) |
| `HernquistHaloForceField` | Gravitational attraction of a static Hernquist halo |

All are available with the templates `CudaVec3f` and `CudaVec3d` (if `SOFACUDA_DOUBLE` is enabled).

- `gravitationalConstant` is in SI units by default. It must be set consistently with the units of the scene.
- `particleMass` is either a single value, or one value per particle. It must be consistent with the mass component.
- `openingAngle` (`BarnesHutGravityForceField` only) is the trade-off between speed and accuracy, from 0 (exact, slow) to 1.
- Implicit integration schemes are supported with matrix-free linear solvers only: the stiffness matrix is not assembled.

## Examples

- `examples/python/galaxy.py`: evolution of a spiral galaxy. Run it with `runSofa galaxy.py` or `python galaxy.py [--particles N]`.
- `examples/python/galaxy_collision.py`: collision of two spiral galaxies, with dark matter halos made of particles. Run it the same way.

  ![Two spiral galaxies collide, grow tidal tails, and start to merge](doc/galaxy_collision.png)
- `examples/python/solar_system.py`: the Sun, the planets and the asteroid belt, from their configuration on January 1st, 2000. Run it with `runSofa solar_system.py` or `python solar_system.py [--asteroids N]`.

  ![The Sun, the inner planets with their trails, the asteroid belt, Jupiter, and a part of the orbit of Saturn](doc/solar_system.png)
- `examples/python/figure_eight.py`: three bodies chase each other along a figure-eight, a periodic solution of the three-body problem. Run it with `runSofa figure_eight.py` or `python figure_eight.py`.

  ![Three bodies and their trails, which complete a figure-eight](doc/figure_eight.png)
- `examples/python/tidal_moon.py`: an elastic moon, made of finite elements, is deformed by the tides of its planet. Run it with `runSofa tidal_moon.py` or `python tidal_moon.py [--resolution N]`.

  ![A moon stretched towards its planet, colored by the elevation of its surface](doc/tidal_moon.png)

## License

SOFA.Astrophysics is distributed under the GNU Lesser General Public License, version 2.1 or (at your option) any later version (`LGPL-2.1-or-later`), like SOFA. See [LICENSE](LICENSE).
