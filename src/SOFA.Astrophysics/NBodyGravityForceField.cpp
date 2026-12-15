// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#define SOFA_ASTROPHYSICS_NBODYGRAVITYFORCEFIELD_CPP
#include <SOFA.Astrophysics/NBodyGravityForceField.inl>
#include <sofa/core/ObjectFactory.h>

namespace sofaastrophysics
{

using namespace sofa::gpu::cuda;

template class SOFA_ASTROPHYSICS_API NBodyGravityForceField<CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template class SOFA_ASTROPHYSICS_API NBodyGravityForceField<CudaVec3dTypes>;
#endif

void registerNBodyGravityForceField(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData(
        "Mutual gravitational attraction of all the particles (N-body problem), computed on the GPU by direct summation.")
        .add<NBodyGravityForceField<CudaVec3fTypes>>(true)
#ifdef SOFA_GPU_CUDA_DOUBLE
        .add<NBodyGravityForceField<CudaVec3dTypes>>()
#endif
    );
}

} // namespace sofaastrophysics
