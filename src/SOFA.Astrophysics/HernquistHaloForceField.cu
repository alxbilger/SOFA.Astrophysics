// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#include <SOFA.Astrophysics/GravityKernels.h>
#include <sofa/gpu/cuda/CudaCommon.h>
#include <sofa/gpu/cuda/CudaMath.h>

namespace sofaastrophysics::gpu
{

namespace
{

template<class real>
__device__ __forceinline__ real particleMass(const ParticleMasses<real>& masses, unsigned int i)
{
    return masses.perParticle ? masses.perParticle[i] : masses.uniform;
}

template<class real>
__device__ __forceinline__ CudaVec3<real> fromCenter(const HernquistHalo<real>& halo, const CudaVec3<real>& x)
{
    return x - CudaVec3<real>::make(halo.center[0], halo.center[1], halo.center[2]);
}

template<class real>
__global__ void addForce_kernel(unsigned int size, HernquistHalo<real> halo, ParticleMasses<real> masses,
                                const CudaVec3<real>* x, CudaVec3<real>* f)
{
    const unsigned int i = blockIdx.x * BSIZE + threadIdx.x;
    if (i >= size) return;

    const CudaVec3<real> d = fromCenter(halo, x[i]);
    const real r = sqrt(norm2(d));
    if (r > 0) // the direction of the force is undefined in the center
    {
        const real s = r + halo.radius;
        f[i] += d * (-halo.gm * particleMass(masses, i) / (r * s * s));
    }
}

template<class real>
__global__ void addDForce_kernel(unsigned int size, real factor, HernquistHalo<real> halo, ParticleMasses<real> masses,
                                 const CudaVec3<real>* x, const CudaVec3<real>* dx, CudaVec3<real>* df)
{
    const unsigned int i = blockIdx.x * BSIZE + threadIdx.x;
    if (i >= size) return;

    const CudaVec3<real> d = fromCenter(halo, x[i]);
    const real r = sqrt(norm2(d));
    if (r > 0)
    {
        // f = -k g(r) d, with g(r) = 1 / (r (r + a)^2), and g'(r) = -g(r) (1 / r + 2 / (r + a))
        const real s = r + halo.radius;
        const real k = factor * halo.gm * particleMass(masses, i) / (r * s * s);
        const CudaVec3<real> u = d / r;
        const CudaVec3<real> dxi = dx[i];
        df[i] += (u * (dot(u, dxi) * (real(1) + real(2) * r / s)) - dxi) * k;
    }
}

dim3 gridSize(const unsigned int size)
{
    return dim3((size + BSIZE - 1) / BSIZE);
}

} // namespace

template<class Real>
void HernquistHaloKernels<Real>::addForce(unsigned int size, HernquistHalo<Real> halo, ParticleMasses<Real> masses,
                                          const void* x, void* f)
{
    if (size == 0) return;
    addForce_kernel<Real><<<gridSize(size), BSIZE>>>(
        size, halo, masses, static_cast<const CudaVec3<Real>*>(x), static_cast<CudaVec3<Real>*>(f));
    mycudaDebugError("HernquistHaloForceField::addForce");
}

template<class Real>
void HernquistHaloKernels<Real>::addDForce(unsigned int size, Real factor, HernquistHalo<Real> halo, ParticleMasses<Real> masses,
                                           const void* x, const void* dx, void* df)
{
    if (size == 0) return;
    addDForce_kernel<Real><<<gridSize(size), BSIZE>>>(
        size, factor, halo, masses, static_cast<const CudaVec3<Real>*>(x), static_cast<const CudaVec3<Real>*>(dx),
        static_cast<CudaVec3<Real>*>(df));
    mycudaDebugError("HernquistHaloForceField::addDForce");
}

template struct HernquistHaloKernels<float>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template struct HernquistHaloKernels<double>;
#endif

} // namespace sofaastrophysics::gpu
