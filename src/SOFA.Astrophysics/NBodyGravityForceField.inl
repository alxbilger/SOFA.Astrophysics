// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/NBodyGravityForceField.h>
#include <SOFA.Astrophysics/ParticleMass.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/ForceField.inl>

#include <numeric>

namespace sofaastrophysics
{

template<class DataTypes>
NBodyGravityForceField<DataTypes>::NBodyGravityForceField()
    : d_gravitationalConstant(initData(&d_gravitationalConstant, static_cast<Real>(6.6743e-11), "gravitationalConstant",
        "Gravitational constant, in the units of the scene. The default value is in SI units"))
    , d_particleMass(initData(&d_particleMass, VecReal{Real(1)}, "particleMass",
        "Mass of the particles: either a single value for all, or one value per particle. Must be consistent with the mass component"))
    , d_softening(initData(&d_softening, Real(0), "softening",
        "Distance under which the attraction is smoothed (Plummer softening)"))
{
}

template<class DataTypes>
void NBodyGravityForceField<DataTypes>::init()
{
    Inherit1::init();
    if (this->isComponentStateInvalid()) return;

    if (!this->mstate || !checkParticleMass(this, d_particleMass.getValue(), this->mstate->getSize()))
    {
        this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }
    this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
}

template<class DataTypes>
bool NBodyGravityForceField<DataTypes>::packBodies(const DataVecCoord& d_x) const
{
    const auto& x = d_x.getValue();
    const VecReal& masses = d_particleMass.getValue();
    if (!checkParticleMass(this, masses, x.size())) return false;

    m_bodies.fastResize(x.size());
    gpu::NBodyKernels<Real>::packBodies(static_cast<unsigned int>(x.size()), toDevice(masses), x.deviceRead(), m_bodies.deviceWrite());
    return true;
}

template<class DataTypes>
void NBodyGravityForceField<DataTypes>::addForce(const sofa::core::MechanicalParams*, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv&)
{
    if (this->isComponentStateInvalid() || !packBodies(d_x)) return;

    auto& f = *d_f.beginEdit();
    f.resize(m_bodies.size());
    gpu::NBodyKernels<Real>::addForce(static_cast<unsigned int>(m_bodies.size()), d_gravitationalConstant.getValue(), d_softening.getValue(),
                                      m_bodies.deviceRead(), f.deviceWrite());
    d_f.endEdit();
}

template<class DataTypes>
void NBodyGravityForceField<DataTypes>::doAddDForce(const sofa::core::MechanicalParams* mparams, const typename Inherit1::AddDForceVectors& vectors)
{
    const Real kFactor = static_cast<Real>(
        sofa::core::mechanicalparams::kFactorIncludingRayleighDamping(mparams, this->rayleighStiffness.getValue()));

    if (this->isComponentStateInvalid() || !packBodies(vectors.x)) return;

    const auto& dx = vectors.dx.getValue();
    auto& df = *vectors.df.beginEdit();
    df.resize(dx.size());
    gpu::NBodyKernels<Real>::addDForce(static_cast<unsigned int>(m_bodies.size()), kFactor * d_gravitationalConstant.getValue(), d_softening.getValue(),
                                       m_bodies.deviceRead(), dx.deviceRead(), df.deviceWrite());
    vectors.df.endEdit();
}

template<class DataTypes>
SReal NBodyGravityForceField<DataTypes>::getPotentialEnergy(const sofa::core::MechanicalParams*, const DataVecCoord& d_x) const
{
    if (this->isComponentStateInvalid() || !packBodies(d_x)) return 0;

    VecReal potential;
    potential.fastResize(m_bodies.size());
    gpu::NBodyKernels<Real>::computePotential(static_cast<unsigned int>(m_bodies.size()), d_gravitationalConstant.getValue(), d_softening.getValue(),
                                              m_bodies.deviceRead(), potential.deviceWrite());

    const Real* values = potential.hostRead();
    return SReal(0.5) * std::accumulate(values, values + potential.size(), SReal(0)); // each pair is counted twice
}

} // namespace sofaastrophysics
