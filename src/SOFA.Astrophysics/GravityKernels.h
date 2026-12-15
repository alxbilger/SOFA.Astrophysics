// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once

/**
 * Interface between the components (compiled by the C++ compiler) and the kernels (compiled by nvcc).
 *
 * All the pointers are device pointers. Positions, displacements and forces are arrays of 3 scalars.
 *
 * Masses are given either by a device array of one mass per particle, or, if this array is null, by a
 * single value shared by all the particles.
 */
namespace sofaastrophysics::gpu
{

template<class Real>
struct ParticleMasses
{
    const Real* perParticle;
    Real uniform;
};

template<class Real>
struct NBodyKernels
{
    /// Interleave the positions and the masses in an array of 4 scalars per particle
    static void packBodies(unsigned int size, ParticleMasses<Real> masses, const void* x, void* bodies);

    /// f += forces
    static void addForce(unsigned int size, Real gravitationalConstant, Real softening, const void* bodies, void* f);

    /// df += factor * K * dx
    static void addDForce(unsigned int size, Real factor, Real softening, const void* bodies, const void* dx, void* df);

    /// Potential energy of each particle in the field of all the others. The sum counts each pair twice.
    static void computePotential(unsigned int size, Real gravitationalConstant, Real softening, const void* bodies, void* potential);
};

/// Number of particles in a leaf of the tree. Equal to the number of threads in a warp.
enum : unsigned int { BARNES_HUT_LEAF_SIZE = 32 };

/// Device arrays storing the tree. See BarnesHutGravityForceField.cu for its structure.
template<class Real>
struct BarnesHutTree
{
    unsigned int size;        ///< number of particles
    unsigned int nbLeaves;    ///< power of two

    // One value per particle, sorted
    unsigned long long* keys; ///< position along a space-filling curve
    unsigned int* order;      ///< index of the particle before sorting
    void* bodies;             ///< position and mass

    // One value per node. There are 2 * nbLeaves nodes, the first one being unused.
    void* nodes;              ///< center of mass and mass
    Real* openingDistance2;   ///< squared distance beyond which the node is approximated by its center of mass
    void* boxes;              ///< bounding box: minimum and maximum
};

template<class Real>
struct BarnesHutKernels
{
    /// Fill the arrays of the tree from the result of NBodyKernels::packBodies
    static void build(BarnesHutTree<Real> tree, Real openingAngle, const void* bodies);

    /// f += forces
    static void addForce(BarnesHutTree<Real> tree, Real gravitationalConstant, Real softening, void* f);

    /// df += factor * K * dx. Intermediate results are stored in sortedDx (one per particle) and nodesDx (one per node).
    static void addDForce(BarnesHutTree<Real> tree, Real factor, Real softening, const void* dx,
                          void* sortedDx, void* nodesDx, void* df);

    /// Potential energy of each particle in the field of all the others. The sum counts each pair twice.
    static void computePotential(BarnesHutTree<Real> tree, Real gravitationalConstant, Real softening, void* potential);
};

template<class Real>
struct HernquistHalo
{
    Real center[3];
    Real gm;     ///< gravitational constant times the mass of the halo
    Real radius;
};

template<class Real>
struct HernquistHaloKernels
{
    /// f += forces
    static void addForce(unsigned int size, HernquistHalo<Real> halo, ParticleMasses<Real> masses, const void* x, void* f);

    /// df += factor * K * dx
    static void addDForce(unsigned int size, Real factor, HernquistHalo<Real> halo, ParticleMasses<Real> masses,
                          const void* x, const void* dx, void* df);
};

} // namespace sofaastrophysics::gpu
