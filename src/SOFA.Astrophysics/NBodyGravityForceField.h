// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/config.h>
#include <sofa/core/behavior/ForceField.h>
#include <sofa/gpu/cuda/CudaTypes.h>

namespace sofaastrophysics
{

/**
 * Mutual gravitational attraction of all the particles, computed on the GPU.
 *
 * The force on the particle i is the sum over all the other particles:
 *
 *   f_i = G m_i sum_j m_j (x_j - x_i) / (|x_j - x_i|^2 + softening^2)^(3/2)
 *
 * The sum is computed directly, without approximation: the complexity is quadratic.
 */
template<class DataTypes>
class NBodyGravityForceField : public sofa::core::behavior::ForceField<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(NBodyGravityForceField, DataTypes), SOFA_TEMPLATE(sofa::core::behavior::ForceField, DataTypes));

    using Real = typename DataTypes::Real;
    using VecReal = typename DataTypes::VecReal;
    using DataVecCoord = typename Inherit1::DataVecCoord;
    using DataVecDeriv = typename Inherit1::DataVecDeriv;

    sofa::Data<Real> d_gravitationalConstant;
    sofa::Data<VecReal> d_particleMass;
    sofa::Data<Real> d_softening;

    void init() override;

    using Inherit1::addForce;
    void addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv& d_v) override;

    using Inherit1::getPotentialEnergy;
    SReal getPotentialEnergy(const sofa::core::MechanicalParams* mparams, const DataVecCoord& d_x) const override;

protected:
    NBodyGravityForceField();

    void doAddDForce(const sofa::core::MechanicalParams* mparams, const typename Inherit1::AddDForceVectors& vectors) override;

    using VecBody = sofa::gpu::cuda::CudaVector<sofa::type::Vec<4, Real>>;

    /// Gather the positions and the masses in m_bodies. Return false if they are inconsistent.
    bool packBodies(const DataVecCoord& d_x) const;

    /// Position and mass of each particle. Kept from one call to the next to avoid allocations.
    mutable VecBody m_bodies;
};

#if !defined(SOFA_ASTROPHYSICS_NBODYGRAVITYFORCEFIELD_CPP)
extern template class SOFA_ASTROPHYSICS_API NBodyGravityForceField<sofa::gpu::cuda::CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
extern template class SOFA_ASTROPHYSICS_API NBodyGravityForceField<sofa::gpu::cuda::CudaVec3dTypes>;
#endif
#endif

} // namespace sofaastrophysics
