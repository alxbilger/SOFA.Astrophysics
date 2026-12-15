// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#define SOFA_ASTROPHYSICS_BARNESHUTGRAVITYFORCEFIELD_CPP
#include <SOFA.Astrophysics/BarnesHutGravityForceField.inl>
#include <sofa/core/ObjectFactory.h>

namespace sofaastrophysics
{

using namespace sofa::gpu::cuda;

template class SOFA_ASTROPHYSICS_API BarnesHutGravityForceField<CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template class SOFA_ASTROPHYSICS_API BarnesHutGravityForceField<CudaVec3dTypes>;
#endif

void registerBarnesHutGravityForceField(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData(
        "Mutual gravitational attraction of all the particles (N-body problem), approximated on the GPU by the Barnes-Hut algorithm.")
        .add<BarnesHutGravityForceField<CudaVec3fTypes>>(true)
#ifdef SOFA_GPU_CUDA_DOUBLE
        .add<BarnesHutGravityForceField<CudaVec3dTypes>>()
#endif
    );
}

} // namespace sofaastrophysics
