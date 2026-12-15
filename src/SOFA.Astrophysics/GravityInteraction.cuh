// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <sofa/gpu/cuda/CudaCommon.h> // defines SOFA_GPU_CUDA_DOUBLE, required by CudaMath.h
#include <sofa/gpu/cuda/CudaMath.h>

/// Interactions between two bodies, shared by the direct and the hierarchical summations.
/// The mass of a body is stored in the component w.
namespace sofaastrophysics::gpu
{

/// 1/r, or 0 if r is null: a particle has no action on itself, even without softening
template<class real>
__device__ __forceinline__ real inverseDistance(const real r2)
{
    return r2 > 0 ? rsqrt(r2) : real(0);
}

/// Gravitational field of a body at the position x, divided by the gravitational constant
template<class real>
__device__ __forceinline__ CudaVec3<real> gravityField(const CudaVec4<real>& body, const CudaVec3<real>& x, const real softening2)
{
    const CudaVec3<real> d = CudaVec3<real>::make(body) - x;
    const real invR = inverseDistance(norm2(d) + softening2);
    return d * (body.w * invR * invR * invR);
}

/// Variation of the field when the body moves by dBody, and x by dx
template<class real>
__device__ __forceinline__ CudaVec3<real> gravityFieldVariation(const CudaVec4<real>& body, const CudaVec3<real>& dBody,
                                                              const CudaVec3<real>& x, const CudaVec3<real>& dx, const real softening2)
{
    const CudaVec3<real> d = CudaVec3<real>::make(body) - x;
    const CudaVec3<real> dd = dBody - dx;
    const real invR = inverseDistance(norm2(d) + softening2);
    const real invR2 = invR * invR;
    return (dd - d * (real(3) * invR2 * dot(d, dd))) * (body.w * invR * invR2);
}

/// Potential of a body at the position x, divided by the gravitational constant, with a positive sign
template<class real>
__device__ __forceinline__ real gravityPotential(const CudaVec4<real>& body, const CudaVec3<real>& x, const real softening2)
{
    const CudaVec3<real> d = CudaVec3<real>::make(body) - x;
    return body.w * inverseDistance(norm2(d) + softening2);
}

} // namespace sofaastrophysics::gpu
