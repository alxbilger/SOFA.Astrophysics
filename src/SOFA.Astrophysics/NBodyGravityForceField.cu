// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#include <SOFA.Astrophysics/GravityInteraction.cuh>
#include <SOFA.Astrophysics/GravityKernels.h>
#include <sofa/gpu/cuda/CudaCommon.h>
#include <sofa/gpu/cuda/CudaMath.h>

#include <algorithm>

namespace sofaastrophysics::gpu
{

namespace
{

enum { BLOCK_SIZE = 256 };

/// Direct summation is quadratic: with many particles, a single launch could last several seconds. This
/// would freeze the display, or even be interrupted by the watchdog of the operating system (2 seconds on
/// Windows). The work is split in launches of about this number of interactions.
constexpr unsigned long long MAX_INTERACTIONS_PER_LAUNCH = 1ull << 34;

/// Call launch(first, count) on consecutive ranges covering all the particles
template<class Launch>
void forEachBatch(const unsigned int size, const Launch& launch)
{
    if (size == 0) return;

    const unsigned long long nbBlocks = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const unsigned long long maxBlocks = std::max(1ull, MAX_INTERACTIONS_PER_LAUNCH / size / BLOCK_SIZE);
    const unsigned int batchSize = static_cast<unsigned int>(std::min(nbBlocks, maxBlocks)) * BLOCK_SIZE;

    for (unsigned int first = 0; first < size; first += batchSize)
    {
        launch(first, std::min(batchSize, size - first));
        if (batchSize < size)
        {
            // prevents the driver from grouping the launches
            sofa::gpu::cuda::mycudaDeviceSynchronize();
        }
    }
}

dim3 gridSize(const unsigned int count)
{
    return dim3((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

template<class real>
__global__ void packBodies_kernel(unsigned int size, ParticleMasses<real> masses, const CudaVec3<real>* x, CudaVec4<real>* bodies)
{
    const unsigned int i = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (i >= size) return;

    bodies[i] = CudaVec4<real>::make(x[i], masses.perParticle ? masses.perParticle[i] : masses.uniform);
}

template<class real>
__global__ void addForce_kernel(unsigned int size, unsigned int first, unsigned int count, real G, real softening2,
                                const CudaVec4<real>* bodies, CudaVec3<real>* f)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int i = first + index;
    const CudaVec4<real> bi = bodies[i];
    const CudaVec3<real> xi = CudaVec3<real>::make(bi);

    CudaVec3<real> field = CudaVec3<real>::make(0, 0, 0);
    for (unsigned int j = 0; j < size; ++j)
    {
        field += gravityField(bodies[j], xi, softening2);
    }

    f[i] += field * (G * bi.w);
}

template<class real>
__global__ void addDForce_kernel(unsigned int size, unsigned int first, unsigned int count, real factor, real softening2,
                                 const CudaVec4<real>* bodies, const CudaVec3<real>* dx, CudaVec3<real>* df)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int i = first + index;
    const CudaVec4<real> bi = bodies[i];
    const CudaVec3<real> xi = CudaVec3<real>::make(bi);
    const CudaVec3<real> dxi = dx[i];

    CudaVec3<real> dfield = CudaVec3<real>::make(0, 0, 0);
    for (unsigned int j = 0; j < size; ++j)
    {
        dfield += gravityFieldVariation(bodies[j], dx[j], xi, dxi, softening2);
    }

    df[i] += dfield * (factor * bi.w);
}

template<class real>
__global__ void computePotential_kernel(unsigned int size, unsigned int first, unsigned int count, real G, real softening2,
                                        const CudaVec4<real>* bodies, real* potential)
{
    const unsigned int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (index >= count) return;

    const unsigned int i = first + index;
    const CudaVec4<real> bi = bodies[i];
    const CudaVec3<real> xi = CudaVec3<real>::make(bi);

    real sum = 0;
    for (unsigned int j = 0; j < size; ++j)
    {
        if (j != i) // the softened potential of a particle on itself is not null
        {
            sum += gravityPotential(bodies[j], xi, softening2);
        }
    }

    potential[i] = -G * bi.w * sum;
}

} // namespace

template<class Real>
void NBodyKernels<Real>::packBodies(unsigned int size, ParticleMasses<Real> masses, const void* x, void* bodies)
{
    if (size == 0) return;
    packBodies_kernel<Real><<<gridSize(size), BLOCK_SIZE>>>(
        size, masses, static_cast<const CudaVec3<Real>*>(x), static_cast<CudaVec4<Real>*>(bodies));
    mycudaDebugError("NBodyGravityForceField::packBodies");
}

template<class Real>
void NBodyKernels<Real>::addForce(unsigned int size, Real gravitationalConstant, Real softening, const void* bodies, void* f)
{
    forEachBatch(size, [&](unsigned int first, unsigned int count)
    {
        addForce_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(
            size, first, count, gravitationalConstant, softening * softening,
            static_cast<const CudaVec4<Real>*>(bodies), static_cast<CudaVec3<Real>*>(f));
        mycudaDebugError("NBodyGravityForceField::addForce");
    });
}

template<class Real>
void NBodyKernels<Real>::addDForce(unsigned int size, Real factor, Real softening, const void* bodies, const void* dx, void* df)
{
    forEachBatch(size, [&](unsigned int first, unsigned int count)
    {
        addDForce_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(
            size, first, count, factor, softening * softening,
            static_cast<const CudaVec4<Real>*>(bodies), static_cast<const CudaVec3<Real>*>(dx),
            static_cast<CudaVec3<Real>*>(df));
        mycudaDebugError("NBodyGravityForceField::addDForce");
    });
}

template<class Real>
void NBodyKernels<Real>::computePotential(unsigned int size, Real gravitationalConstant, Real softening, const void* bodies, void* potential)
{
    forEachBatch(size, [&](unsigned int first, unsigned int count)
    {
        computePotential_kernel<Real><<<gridSize(count), BLOCK_SIZE>>>(
            size, first, count, gravitationalConstant, softening * softening,
            static_cast<const CudaVec4<Real>*>(bodies), static_cast<Real*>(potential));
        mycudaDebugError("NBodyGravityForceField::computePotential");
    });
}

template struct NBodyKernels<float>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template struct NBodyKernels<double>;
#endif

} // namespace sofaastrophysics::gpu
