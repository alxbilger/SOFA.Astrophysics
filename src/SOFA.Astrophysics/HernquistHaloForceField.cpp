// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#define SOFA_ASTROPHYSICS_HERNQUISTHALOFORCEFIELD_CPP
#include <SOFA.Astrophysics/HernquistHaloForceField.inl>
#include <sofa/core/ObjectFactory.h>

namespace sofaastrophysics
{

using namespace sofa::gpu::cuda;

template class SOFA_ASTROPHYSICS_API HernquistHaloForceField<CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template class SOFA_ASTROPHYSICS_API HernquistHaloForceField<CudaVec3dTypes>;
#endif

void registerHernquistHaloForceField(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData(
        "Gravitational attraction of a static Hernquist halo, computed on the GPU.")
        .add<HernquistHaloForceField<CudaVec3fTypes>>(true)
#ifdef SOFA_GPU_CUDA_DOUBLE
        .add<HernquistHaloForceField<CudaVec3dTypes>>()
#endif
    );
}

} // namespace sofaastrophysics
