// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#include <SOFA.Astrophysics/GravityInteraction.cuh>
#include <SOFA.Astrophysics/GravityKernels.h>
#include <sofa/gpu/cuda/CudaCommon.h>
#include <sofa/gpu/cuda/CudaMath.h>

#include <cuda/std/limits>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <algorithm>

/**
 * The tree is a complete binary tree, stored as a heap: the root is the node 1, and the children of the node
 * n are 2n and 2n+1. The leaves are the last nbLeaves nodes. They contain LEAF_SIZE consecutive particles,
 * sorted along a Hilbert curve so that consecutive particles are close to each other. When nbLeaves exceeds
 * what is required by the number of particles, the last leaves are empty.
 *
 * The particles of a leaf traverse the tree together: they are processed by the threads of a single warp,
 * which all take the same decisions.
 */
namespace sofaastrophysics::gpu
{

namespace barneshut
{

enum { LEAF_SIZE = BARNES_HUT_LEAF_SIZE };
enum { BLOCK_SIZE = 256 };
static_assert(BLOCK_SIZE % LEAF_SIZE == 0);

/// The traversals are split in launches of at most this number of particles, not to freeze the display
enum { MAX_PARTICLES_PER_LAUNCH = 1 << 17 };

template<class real>
struct Box
{
    CudaVec3<real> min, max;

    static __device__ __host__ Box empty()
    {
        constexpr real inf = cuda::std::numeric_limits<real>::infinity();
        return { CudaVec3<real>::make(inf, inf, inf), CudaVec3<real>::make(-inf, -inf, -inf) };
    }
};

template<class real>
struct Merge
{
    __device__ __host__ Box<real> operator()(const Box<real>& a, const Box<real>& b) const
    {
        return {
            CudaVec3<real>::make(fmin(a.min.x, b.min.x), fmin(a.min.y, b.min.y), fmin(a.min.z, b.min.z)),
            CudaVec3<real>::make(fmax(a.max.x, b.max.x), fmax(a.max.y, b.max.y), fmax(a.max.z, b.max.z))
        };
    }
};

template<class real>
struct ToBox
{
    __device__ __host__ Box<real> operator()(const CudaVec4<real>& body) const
    {
        const CudaVec3<real> x = CudaVec3<real>::make(body.x, body.y, body.z);
        return { x, x };
    }
};

/// BarnesHutTree, with the actual types of the arrays
template<class real>
struct Tree
{
    unsigned int size, nbLeaves;
    unsigned long long* keys;
    unsigned int* order;
    CudaVec4<real>* bodies;
    CudaVec4<real>* nodes;
    real* openingDistance2;
    Box<real>* boxes;

    explicit Tree(const BarnesHutTree<real>& t)
        : size(t.size), nbLeaves(t.nbLeaves), keys(t.keys), order(t.order)
        , bodies(static_cast<CudaVec4<real>*>(t.bodies)), nodes(static_cast<CudaVec4<real>*>(t.nodes))
        , openingDistance2(t.openingDistance2), boxes(static_cast<Box<real>*>(t.boxes))
    {}
};

dim3 gridSize(const unsigned int count)
{
    return dim3((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

/// Position along a Hilbert curve of a cell in a grid of 2^21 cells in each direction
/// J. Skilling, "Programming the Hilbert curve", 2004
__device__ inline unsigned long long hilbertKey(unsigned int x, unsigned int y, unsigned int z)
{
    constexpr int nbBits = 21;
    unsigned int X[3] = { x, y, z };

    for (unsigned int q = 1u << (nbBits - 1); q > 1; q >>= 1)
    {
        const unsigned int p = q - 1;
        for (unsigned int& Xi : X)
        {
            if (Xi & q)
            {
                X[0] ^= p;
            }
            else
            {
                const unsigned int t = (X[0] ^ Xi) & p;
                X[0] ^= t;
                Xi ^= t;
            }
        }
    }

    X[1] ^= X[0];
    X[2] ^= X[1];
    unsigned int t = 0;
    for (unsigned int q = 1u << (nbBits - 1); q > 1; q >>= 1)
    {
        if (X[2] & q) t ^= q - 1;
    }

    unsigned long long key = 0;
    for (int b = nbBits - 1; b >= 0; --b)
    {
        for (const unsigned int Xi : X)
        {
            key = (key << 1) | (((Xi ^ t) >> b) & 1u);
        }
    }
    return key;
}

template<class real>
__global__ void computeKeys_kernel(Tree<real> tree, const CudaVec4<real>* bodies, CudaVec3<real> origin, real scale)
{
    const unsigned int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= tree.size) return;

    constexpr unsigned int maxCell = (1u << 21) - 1;
    const CudaVec3<real> cell = (CudaVec3<real>::make(bodies[i]) - origin) * scale;
    tree.keys[i] = hilbertKey(
        min(static_cast<unsigned int>(cell.x), maxCell),
        min(static_cast<unsigned int>(cell.y), maxCell),
        min(static_cast<unsigned int>(cell.z), maxCell));
    tree.order[i] = i;
}

template<class real>
__global__ void sortBodies_kernel(Tree<real> tree, const CudaVec4<real>* bodies)
{
    const unsigned int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= tree.size) return;
    tree.bodies[i] = bodies[tree.order[i]];
}

/// moment is the sum of the positions weighted by the masses
template<class real>
__device__ void writeNode(const Tree<real>& tree, unsigned int n, const Box<real>& box, const CudaVec3<real>& moment, real mass, real openingAngle)
{
    tree.boxes[n] = box;

    // A node without mass has no action: it is skipped by the traversal
    CudaVec4<real> node = CudaVec4<real>::make(0, 0, 0, 0);
    real openingDistance = 0;
    if (mass > 0)
    {
        // The center of mass must not leave the box because of the rounding errors
        node = CudaVec4<real>::make(
            fmin(fmax(moment.x / mass, box.min.x), box.max.x),
            fmin(fmax(moment.y / mass, box.min.y), box.max.y),
            fmin(fmax(moment.z / mass, box.min.z), box.max.z), mass);

        const CudaVec3<real> extent = box.max - box.min;
        const real size = fmax(extent.x, fmax(extent.y, extent.z));
        const real offset = norm(CudaVec3<real>::make(node) - (box.min + box.max) * real(0.5));
        openingDistance = openingAngle > 0 ? size / openingAngle + offset : cuda::std::numeric_limits<real>::infinity();
    }
    tree.nodes[n] = node;
    tree.openingDistance2[n] = openingDistance * openingDistance;
}

template<class real>
__global__ void buildLeaves_kernel(Tree<real> tree, real openingAngle)
{
    const unsigned int leaf = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (leaf >= tree.nbLeaves) return;

    Box<real> box = Box<real>::empty();
    CudaVec3<real> moment = CudaVec3<real>::make(0, 0, 0);
    real mass = 0;
    const unsigned int end = min((leaf + 1) * LEAF_SIZE, tree.size);
    for (unsigned int i = leaf * LEAF_SIZE; i < end; ++i)
    {
        const CudaVec4<real> body = tree.bodies[i];
        box = Merge<real>()(box, ToBox<real>()(body));
        moment += CudaVec3<real>::make(body) * body.w;
        mass += body.w;
    }
    writeNode(tree, tree.nbLeaves + leaf, box, moment, mass, openingAngle);
}

/// The nodes of a level are in [count, 2 count[
template<class real>
__global__ void buildLevel_kernel(Tree<real> tree, unsigned int count, real openingAngle)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int n = count + index;
    const CudaVec4<real> a = tree.nodes[2 * n];
    const CudaVec4<real> b = tree.nodes[2 * n + 1];
    writeNode(tree, n, Merge<real>()(tree.boxes[2 * n], tree.boxes[2 * n + 1]),
              CudaVec3<real>::make(a) * a.w + CudaVec3<real>::make(b) * b.w, a.w + b.w, openingAngle);
}

template<class real>
__global__ void sortDisplacements_kernel(Tree<real> tree, const CudaVec3<real>* dx, CudaVec3<real>* sortedDx)
{
    const unsigned int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= tree.size) return;
    sortedDx[i] = dx[tree.order[i]];
}

/// Displacement of the center of mass of the leaves
template<class real>
__global__ void displaceLeaves_kernel(Tree<real> tree, const CudaVec3<real>* sortedDx, CudaVec3<real>* nodesDx)
{
    const unsigned int leaf = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (leaf >= tree.nbLeaves) return;

    CudaVec3<real> moment = CudaVec3<real>::make(0, 0, 0);
    const unsigned int end = min((leaf + 1) * LEAF_SIZE, tree.size);
    for (unsigned int i = leaf * LEAF_SIZE; i < end; ++i)
    {
        moment += sortedDx[i] * tree.bodies[i].w;
    }
    const unsigned int n = tree.nbLeaves + leaf;
    const real mass = tree.nodes[n].w;
    nodesDx[n] = mass > 0 ? moment / mass : moment;
}

template<class real>
__global__ void displaceLevel_kernel(Tree<real> tree, unsigned int count, CudaVec3<real>* nodesDx)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int n = count + index;
    const CudaVec3<real> moment = nodesDx[2 * n] * tree.nodes[2 * n].w + nodesDx[2 * n + 1] * tree.nodes[2 * n + 1].w;
    const real mass = tree.nodes[n].w;
    nodesDx[n] = mass > 0 ? moment / mass : moment;
}

/**
 * Traversal of the tree by the particles of a leaf. Each particle of the system is taken into account exactly
 * once: either by a call to onParticle (index in the sorted particles), or by a call to onNode for one of the
 * nodes containing it, if the node is far enough.
 */
template<class real, class OnNode, class OnParticle>
__device__ __forceinline__ void traverse(const Tree<real>& tree, unsigned int targetLeaf, const OnNode& onNode, const OnParticle& onParticle)
{
    const Box<real> targets = tree.boxes[tree.nbLeaves + targetLeaf];
    const CudaVec3<real> center = (targets.min + targets.max) * real(0.5);
    const CudaVec3<real> halfExtent = (targets.max - targets.min) * real(0.5);

    unsigned int n = 1;
    do
    {
        const CudaVec4<real> node = tree.nodes[n];

        // Distance to the box containing all the targets: the criterion is fulfilled for each of them
        const CudaVec3<real> d = CudaVec3<real>::make(
            fmax(fabs(node.x - center.x) - halfExtent.x, real(0)),
            fmax(fabs(node.y - center.y) - halfExtent.y, real(0)),
            fmax(fabs(node.z - center.z) - halfExtent.z, real(0)));
        const bool isFar = norm2(d) > tree.openingDistance2[n];

        if (node.w > 0 && !isFar && n < tree.nbLeaves)
        {
            n = 2 * n; // visit the children
            continue;
        }

        if (node.w > 0)
        {
            if (isFar)
            {
                onNode(n, node);
            }
            else
            {
                const unsigned int begin = (n - tree.nbLeaves) * LEAF_SIZE;
                const unsigned int end = min(begin + LEAF_SIZE, tree.size);
                for (unsigned int j = begin; j < end; ++j)
                {
                    onParticle(j, tree.bodies[j]);
                }
            }
        }

        // Skip the descendants: go up while n is the second child, then to the sibling.
        // After the last node, this leads to the root.
        ++n;
        n >>= __ffs(n) - 1;
    }
    while (n != 1);
}

template<class real>
__global__ void addForce_kernel(Tree<real> tree, unsigned int first, unsigned int count, real G, real softening2, CudaVec3<real>* f)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int i = first + index;
    const CudaVec4<real> body = tree.bodies[i];
    const CudaVec3<real> x = CudaVec3<real>::make(body);

    CudaVec3<real> field = CudaVec3<real>::make(0, 0, 0);
    traverse(tree, i / LEAF_SIZE,
        [&](unsigned int, const CudaVec4<real>& node) { field += gravityField(node, x, softening2); },
        [&](unsigned int, const CudaVec4<real>& other) { field += gravityField(other, x, softening2); });

    f[tree.order[i]] += field * (G * body.w);
}

template<class real>
__global__ void addDForce_kernel(Tree<real> tree, unsigned int first, unsigned int count, real factor, real softening2,
                                 const CudaVec3<real>* sortedDx, const CudaVec3<real>* nodesDx, CudaVec3<real>* df)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int i = first + index;
    const CudaVec4<real> body = tree.bodies[i];
    const CudaVec3<real> x = CudaVec3<real>::make(body);
    const CudaVec3<real> dx = sortedDx[i];

    CudaVec3<real> dfield = CudaVec3<real>::make(0, 0, 0);
    traverse(tree, i / LEAF_SIZE,
        [&](unsigned int n, const CudaVec4<real>& node) { dfield += gravityFieldVariation(node, nodesDx[n], x, dx, softening2); },
        [&](unsigned int j, const CudaVec4<real>& other) { dfield += gravityFieldVariation(other, sortedDx[j], x, dx, softening2); });

    df[tree.order[i]] += dfield * (factor * body.w);
}

template<class real>
__global__ void computePotential_kernel(Tree<real> tree, unsigned int first, unsigned int count, real G, real softening2, real* potential)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int i = first + index;
    const CudaVec4<real> body = tree.bodies[i];
    const CudaVec3<real> x = CudaVec3<real>::make(body);

    real sum = 0;
    traverse(tree, i / LEAF_SIZE,
        [&](unsigned int, const CudaVec4<real>& node) { sum += gravityPotential(node, x, softening2); },
        [&](unsigned int j, const CudaVec4<real>& other)
        {
            if (j != i) // the softened potential of a particle on itself is not null
            {
                sum += gravityPotential(other, x, softening2);
            }
        });

    potential[tree.order[i]] = -G * body.w * sum;
}

/// Call launch(first, count) on consecutive ranges covering all the particles
template<class Launch>
void forEachBatch(const unsigned int size, const Launch& launch)
{
    for (unsigned int first = 0; first < size; first += MAX_PARTICLES_PER_LAUNCH)
    {
        launch(first, std::min<unsigned int>(MAX_PARTICLES_PER_LAUNCH, size - first));
        if (size > MAX_PARTICLES_PER_LAUNCH)
        {
            // prevents the driver from grouping the launches
            sofa::gpu::cuda::mycudaDeviceSynchronize();
        }
    }
}

} // namespace barneshut

using namespace barneshut;

template<class Real>
void BarnesHutKernels<Real>::build(BarnesHutTree<Real> t, Real openingAngle, const void* bodies)
{
    if (t.size == 0) return;
    const Tree<Real> tree(t);
    const auto* unsortedBodies = static_cast<const CudaVec4<Real>*>(bodies);

    // Sort the particles along a Hilbert curve
    const auto first = thrust::device_pointer_cast(unsortedBodies);
    const Box<Real> box = thrust::transform_reduce(first, first + tree.size, ToBox<Real>(), Box<Real>::empty(), Merge<Real>());
    const Real extent = std::max({ box.max.x - box.min.x, box.max.y - box.min.y, box.max.z - box.min.z });
    const Real scale = extent > 0 ? static_cast<Real>(1 << 21) / extent : Real(0);
    computeKeys_kernel<Real><<<gridSize(tree.size), BLOCK_SIZE>>>(tree, unsortedBodies, box.min, scale);

    const auto keys = thrust::device_pointer_cast(tree.keys);
    thrust::stable_sort_by_key(keys, keys + tree.size, thrust::device_pointer_cast(tree.order));
    sortBodies_kernel<Real><<<gridSize(tree.size), BLOCK_SIZE>>>(tree, unsortedBodies);

    // Build the tree from the leaves to the root
    buildLeaves_kernel<Real><<<gridSize(tree.nbLeaves), BLOCK_SIZE>>>(tree, openingAngle);
    for (unsigned int count = tree.nbLeaves / 2; count > 0; count /= 2)
    {
        buildLevel_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(tree, count, openingAngle);
    }
    mycudaDebugError("BarnesHutGravityForceField::build");
}

template<class Real>
void BarnesHutKernels<Real>::addForce(BarnesHutTree<Real> tree, Real gravitationalConstant, Real softening, void* f)
{
    forEachBatch(tree.size, [&](unsigned int first, unsigned int count)
    {
        addForce_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(
            Tree<Real>(tree), first, count, gravitationalConstant, softening * softening, static_cast<CudaVec3<Real>*>(f));
        mycudaDebugError("BarnesHutGravityForceField::addForce");
    });
}

template<class Real>
void BarnesHutKernels<Real>::addDForce(BarnesHutTree<Real> t, Real factor, Real softening, const void* dx,
                                       void* sortedDx, void* nodesDx, void* df)
{
    if (t.size == 0) return;
    const Tree<Real> tree(t);
    auto* sorted = static_cast<CudaVec3<Real>*>(sortedDx);
    auto* nodes = static_cast<CudaVec3<Real>*>(nodesDx);

    sortDisplacements_kernel<Real><<<gridSize(tree.size), BLOCK_SIZE>>>(tree, static_cast<const CudaVec3<Real>*>(dx), sorted);
    displaceLeaves_kernel<Real><<<gridSize(tree.nbLeaves), BLOCK_SIZE>>>(tree, sorted, nodes);
    for (unsigned int count = tree.nbLeaves / 2; count > 0; count /= 2)
    {
        displaceLevel_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(tree, count, nodes);
    }

    forEachBatch(tree.size, [&](unsigned int first, unsigned int count)
    {
        addDForce_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(
            tree, first, count, factor, softening * softening, sorted, nodes, static_cast<CudaVec3<Real>*>(df));
        mycudaDebugError("BarnesHutGravityForceField::addDForce");
    });
}

template<class Real>
void BarnesHutKernels<Real>::computePotential(BarnesHutTree<Real> tree, Real gravitationalConstant, Real softening, void* potential)
{
    forEachBatch(tree.size, [&](unsigned int first, unsigned int count)
    {
        computePotential_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(
            Tree<Real>(tree), first, count, gravitationalConstant, softening * softening, static_cast<Real*>(potential));
        mycudaDebugError("BarnesHutGravityForceField::computePotential");
    });
}

template struct BarnesHutKernels<float>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template struct BarnesHutKernels<double>;
#endif

} // namespace sofaastrophysics::gpu
