// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/GravityKernels.h>
#include <SOFA.Astrophysics/NBodyGravityForceField.h>

namespace sofaastrophysics
{

/**
 * Approximation of NBodyGravityForceField with a complexity O(N log N), using the Barnes-Hut algorithm on the GPU.
 *
 * The particles are organized in a tree. The attraction of a group of particles seen under an angle smaller than
 * openingAngle is approximated by the attraction of its center of mass. If openingAngle is null, all the
 * interactions are computed.
 *
 * The approximation does not strictly satisfy the action-reaction law: the total momentum is slightly perturbed.
 *
 * Reference: J. Barnes and P. Hut, "A hierarchical O(N log N) force-calculation algorithm", 1986
 */
template<class DataTypes>
class BarnesHutGravityForceField : public NBodyGravityForceField<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(BarnesHutGravityForceField, DataTypes), SOFA_TEMPLATE(NBodyGravityForceField, DataTypes));

    using Real = typename Inherit1::Real;
    using VecReal = typename Inherit1::VecReal;
    using VecDeriv = typename DataTypes::VecDeriv;
    using DataVecCoord = typename Inherit1::DataVecCoord;
    using DataVecDeriv = typename Inherit1::DataVecDeriv;

    sofa::Data<Real> d_openingAngle;

    void init() override;

    using Inherit1::addForce;
    void addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv& d_v) override;

    using Inherit1::getPotentialEnergy;
    SReal getPotentialEnergy(const sofa::core::MechanicalParams* mparams, const DataVecCoord& d_x) const override;

protected:
    BarnesHutGravityForceField();

    void doAddDForce(const sofa::core::MechanicalParams* mparams, const typename Inherit1::AddDForceVectors& vectors) override;

private:
    template<class T>
    using DeviceVector = sofa::gpu::cuda::CudaVector<T>;

    /// Device memory of the tree. Kept from one call to the next to avoid allocations.
    struct TreeBuffers
    {
        DeviceVector<unsigned long long> keys;
        DeviceVector<unsigned int> order;
        DeviceVector<sofa::type::Vec<4, Real>> bodies;
        DeviceVector<sofa::type::Vec<4, Real>> nodes;
        DeviceVector<Real> openingDistance2;
        DeviceVector<sofa::type::Vec<6, Real>> boxes;
    };

    /// Build the tree from the bodies gathered by packBodies
    gpu::BarnesHutTree<Real> buildTree() const;

    mutable TreeBuffers m_tree;
    VecDeriv m_sortedDx, m_nodesDx;
};

#if !defined(SOFA_ASTROPHYSICS_BARNESHUTGRAVITYFORCEFIELD_CPP)
extern template class SOFA_ASTROPHYSICS_API BarnesHutGravityForceField<sofa::gpu::cuda::CudaVec3fTypes>;
#ifdef SOFA_GPU_CUDA_DOUBLE
extern template class SOFA_ASTROPHYSICS_API BarnesHutGravityForceField<sofa::gpu::cuda::CudaVec3dTypes>;
#endif
#endif

} // namespace sofaastrophysics
