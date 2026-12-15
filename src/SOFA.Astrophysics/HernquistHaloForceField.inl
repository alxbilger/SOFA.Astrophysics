// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once
#include <SOFA.Astrophysics/HernquistHaloForceField.h>
#include <SOFA.Astrophysics/ParticleMass.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/ForceField.inl>

namespace sofaastrophysics
{

template<class DataTypes>
HernquistHaloForceField<DataTypes>::HernquistHaloForceField()
    : d_gravitationalConstant(initData(&d_gravitationalConstant, static_cast<Real>(6.6743e-11), "gravitationalConstant",
        "Gravitational constant, in the units of the scene. The default value is in SI units"))
    , d_particleMass(initData(&d_particleMass, VecReal{Real(1)}, "particleMass",
        "Mass of the particles: either a single value for all, or one value per particle. Must be consistent with the mass component"))
    , d_haloMass(initData(&d_haloMass, Real(1), "haloMass", "Total mass of the halo"))
    , d_haloRadius(initData(&d_haloRadius, Real(1), "haloRadius", "Scale radius of the halo: it contains a quarter of the mass"))
    , d_center(initData(&d_center, Coord(), "center", "Position of the center of the halo"))
{
}

template<class DataTypes>
void HernquistHaloForceField<DataTypes>::init()
{
    Inherit1::init();
    if (this->isComponentStateInvalid()) return;

    this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
    if (!this->mstate || !checkParticleMass(this, d_particleMass.getValue(), this->mstate->getSize()))
    {
        return;
    }
    if (d_haloRadius.getValue() < 0)
    {
        msg_error() << "'haloRadius' must be positive";
        return;
    }
    this->d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);
}

template<class DataTypes>
auto HernquistHaloForceField<DataTypes>::getHalo() const -> gpu::HernquistHalo<Real>
{
    const Coord& center = d_center.getValue();
    return {
        .center = { center[0], center[1], center[2] },
        .gm = d_gravitationalConstant.getValue() * d_haloMass.getValue(),
        .radius = d_haloRadius.getValue()
    };
}

template<class DataTypes>
void HernquistHaloForceField<DataTypes>::addForce(const sofa::core::MechanicalParams*, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv&)
{
    const auto& x = d_x.getValue();
    const VecReal& masses = d_particleMass.getValue();
    if (this->isComponentStateInvalid() || !checkParticleMass(this, masses, x.size())) return;

    auto& f = *d_f.beginEdit();
    f.resize(x.size());
    gpu::HernquistHaloKernels<Real>::addForce(static_cast<unsigned int>(x.size()), getHalo(), toDevice(masses), x.deviceRead(), f.deviceWrite());
    d_f.endEdit();
}

template<class DataTypes>
void HernquistHaloForceField<DataTypes>::doAddDForce(const sofa::core::MechanicalParams* mparams, const typename Inherit1::AddDForceVectors& vectors)
{
    const Real kFactor = static_cast<Real>(
        sofa::core::mechanicalparams::kFactorIncludingRayleighDamping(mparams, this->rayleighStiffness.getValue()));

    const auto& x = vectors.x.getValue();
    const VecReal& masses = d_particleMass.getValue();
    if (this->isComponentStateInvalid() || !checkParticleMass(this, masses, x.size())) return;

    const auto& dx = vectors.dx.getValue();
    auto& df = *vectors.df.beginEdit();
    df.resize(dx.size());
    gpu::HernquistHaloKernels<Real>::addDForce(static_cast<unsigned int>(x.size()), kFactor, getHalo(), toDevice(masses),
                                               x.deviceRead(), dx.deviceRead(), df.deviceWrite());
    vectors.df.endEdit();
}

template<class DataTypes>
SReal HernquistHaloForceField<DataTypes>::getPotentialEnergy(const sofa::core::MechanicalParams*, const DataVecCoord& d_x) const
{
    const auto x = sofa::helper::getReadAccessor(d_x);
    const auto masses = sofa::helper::getReadAccessor(d_particleMass);
    if (this->isComponentStateInvalid() || !checkParticleMass(this, masses.ref(), x.size())) return 0;

    const Coord& center = d_center.getValue();
    const SReal radius = d_haloRadius.getValue();

    SReal sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        const SReal s = (x[i] - center).norm() + radius;
        if (s > 0)
        {
            sum += masses[masses.size() == 1 ? 0 : i] / s;
        }
    }
    return -static_cast<SReal>(d_gravitationalConstant.getValue()) * d_haloMass.getValue() * sum;
}

} // namespace sofaastrophysics
