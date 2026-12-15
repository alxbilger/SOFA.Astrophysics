// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/GravityKernels.h>
#include <sofa/core/objectmodel/BaseComponent.h>
#include <sofa/gpu/cuda/CudaTypes.h>

namespace sofaastrophysics
{

/// Check that there is either a single mass, or one mass per particle
template<class Real>
bool checkParticleMass(const sofa::core::objectmodel::BaseComponent* component,
                       const sofa::gpu::cuda::CudaVector<Real>& masses, const std::size_t nbParticles)
{
    if (masses.size() == 1 || masses.size() == nbParticles)
    {
        return true;
    }
    msg_error(component) << "The size of 'particleMass' (" << masses.size()
        << ") must be either 1, or the number of particles (" << nbParticles << ")";
    return false;
}

template<class Real>
gpu::ParticleMasses<Real> toDevice(const sofa::gpu::cuda::CudaVector<Real>& masses)
{
    if (masses.size() == 1)
    {
        return { nullptr, masses[0] };
    }
    return { static_cast<const Real*>(masses.deviceRead()), Real(0) };
}

} // namespace sofaastrophysics
