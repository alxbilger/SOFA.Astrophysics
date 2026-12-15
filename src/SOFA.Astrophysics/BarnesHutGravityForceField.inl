// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/BarnesHutGravityForceField.h>
#include <SOFA.Astrophysics/NBodyGravityForceField.inl>

#include <bit>
#include <numeric>

namespace sofaastrophysics
{

template<class DataTypes>
BarnesHutGravityForceField<DataTypes>::BarnesHutGravityForceField()
    : d_openingAngle(initData(&d_openingAngle, static_cast<Real>(0.5), "openingAngle",
        "Accuracy of the approximation, between 0 and 1: a group of particles is approximated by its center of mass if "
        "the ratio between its size and its distance is lower than this value. If null, the computation is exact, but slow"))
{
}

template<class DataTypes>
void BarnesHutGravityForceField<DataTypes>::init()
{
    Inherit1::init();
    if (this->isComponentStateInvalid()) return;

    // Above 1, a particle could be attracted by a group which contains it
    const Real openingAngle = d_openingAngle.getValue();
    if (!(openingAngle >= 0 && openingAngle <= 1))
    {
        msg_error() << "'openingAngle' must be between 0 and 1, but it is " << openingAngle;
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    }
}

template<class DataTypes>
auto BarnesHutGravityForceField<DataTypes>::buildTree() const -> gpu::BarnesHutTree<Real>
{
    const auto size = static_cast<unsigned int>(this->m_bodies.size());
    const unsigned int nbLeaves = std::bit_ceil((size + gpu::BARNES_HUT_LEAF_SIZE - 1) / gpu::BARNES_HUT_LEAF_SIZE);
    const unsigned int nbNodes = 2 * nbLeaves; // the node 0 is not used

    m_tree.keys.fastResize(size);
    m_tree.order.fastResize(size);
    m_tree.bodies.fastResize(size);
    m_tree.nodes.fastResize(nbNodes);
    m_tree.openingDistance2.fastResize(nbNodes);
    m_tree.boxes.fastResize(nbNodes);

    const gpu::BarnesHutTree<Real> tree {
        .size = size,
        .nbLeaves = nbLeaves,
        .keys = static_cast<unsigned long long*>(m_tree.keys.deviceWrite()),
        .order = static_cast<unsigned int*>(m_tree.order.deviceWrite()),
        .bodies = m_tree.bodies.deviceWrite(),
        .nodes = m_tree.nodes.deviceWrite(),
        .openingDistance2 = static_cast<Real*>(m_tree.openingDistance2.deviceWrite()),
        .boxes = m_tree.boxes.deviceWrite()
    };
    gpu::BarnesHutKernels<Real>::build(tree, d_openingAngle.getValue(), this->m_bodies.deviceRead());
    return tree;
}

template<class DataTypes>
void BarnesHutGravityForceField<DataTypes>::addForce(const sofa::core::MechanicalParams*, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv&)
{
    if (this->isComponentStateInvalid() || !this->packBodies(d_x)) return;

    auto& f = *d_f.beginEdit();
    f.resize(this->m_bodies.size());
    gpu::BarnesHutKernels<Real>::addForce(buildTree(), this->d_gravitationalConstant.getValue(), this->d_softening.getValue(),
                                          f.deviceWrite());
    d_f.endEdit();
}

template<class DataTypes>
void BarnesHutGravityForceField<DataTypes>::doAddDForce(const sofa::core::MechanicalParams* mparams, const typename Inherit1::AddDForceVectors& vectors)
{
    const Real kFactor = static_cast<Real>(
        sofa::core::mechanicalparams::kFactorIncludingRayleighDamping(mparams, this->rayleighStiffness.getValue()));

    if (this->isComponentStateInvalid() || !this->packBodies(vectors.x)) return;

    const auto tree = buildTree();
    m_sortedDx.fastResize(tree.size);
    m_nodesDx.fastResize(2 * tree.nbLeaves);

    const auto& dx = vectors.dx.getValue();
    auto& df = *vectors.df.beginEdit();
    df.resize(dx.size());
    gpu::BarnesHutKernels<Real>::addDForce(tree, kFactor * this->d_gravitationalConstant.getValue(), this->d_softening.getValue(),
                                           dx.deviceRead(), m_sortedDx.deviceWrite(), m_nodesDx.deviceWrite(), df.deviceWrite());
    vectors.df.endEdit();
}

template<class DataTypes>
SReal BarnesHutGravityForceField<DataTypes>::getPotentialEnergy(const sofa::core::MechanicalParams*, const DataVecCoord& d_x) const
{
    if (this->isComponentStateInvalid() || !this->packBodies(d_x)) return 0;

    VecReal potential;
    potential.fastResize(this->m_bodies.size());
    gpu::BarnesHutKernels<Real>::computePotential(buildTree(), this->d_gravitationalConstant.getValue(), this->d_softening.getValue(),
                                                  potential.deviceWrite());

    const Real* values = potential.hostRead();
    return SReal(0.5) * std::accumulate(values, values + potential.size(), SReal(0)); // each pair is counted twice
}

} // namespace sofaastrophysics
