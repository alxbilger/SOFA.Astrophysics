// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/config.h>
#include <SOFA.Astrophysics/GravityKernels.h>
#include <sofa/core/behavior/ForceField.h>
#include <sofa/gpu/cuda/CudaTypes.h>

namespace sofaastrophysics
{

/**
 * Gravitational attraction of a static Hernquist halo, computed on the GPU.
 *
 * At a distance r from the center of a halo of mass M and scale radius a, a particle of mass m has the
 * potential energy -G M m / (r + a). It is attracted to the center by a force G M m / (r + a)^2.
 *
 * Reference: L. Hernquist, "An analytical model for spherical galaxies and bulges", 1990
 */
template<class DataTypes>
class HernquistHaloForceField : public sofa::core::behavior::ForceField<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(HernquistHaloForceField, DataTypes), SOFA_TEMPLATE(sofa::core::behavior::ForceField, DataTypes));

    using Real = typename DataTypes::Real;
    using Coord = typename DataTypes::Coord;
    using VecReal = typename DataTypes::VecReal;
    using DataVecCoord = typename Inherit1::DataVecCoord;
    using DataVecDeriv = typename Inherit1::DataVecDeriv;

    sofa::Data<Real> d_gravitationalConstant;
    sofa::Data<VecReal> d_particleMass;
    sofa::Data<Real> d_haloMass;
    sofa::Data<Real> d_haloRadius;
    sofa::Data<Coord> d_center;

    void init() override;

    using Inherit1::addForce;
    void addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv& d_v) override;

    using Inherit1::getPotentialEnergy;
    SReal getPotentialEnergy(const sofa::core::MechanicalParams* mparams, const DataVecCoord& d_x) const override;

protected:
    HernquistHaloForceField();

    void doAddDForce(const sofa::core::MechanicalParams* mparams, const typename Inherit1::AddDForceVectors& vectors) override;

private:
    gpu::HernquistHalo<Real> getHalo() const;
};

#if !defined(SOFA_ASTROPHYSICS_HERNQUISTHALOFORCEFIELD_CPP)
extern template class SOFA_ASTROPHYSICS_API HernquistHaloForceField<sofa::gpu::cuda::CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
extern template class SOFA_ASTROPHYSICS_API HernquistHaloForceField<sofa::gpu::cuda::CudaVec3dTypes>;
#endif
#endif

} // namespace sofaastrophysics
