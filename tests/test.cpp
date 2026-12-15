// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#include <SOFA.Astrophysics/BarnesHutGravityForceField.h>
#include <SOFA.Astrophysics/HernquistHaloForceField.h>
#include <SOFA.Astrophysics/NBodyGravityForceField.h>
#include <SOFA.Astrophysics/init.h>

#include <SofaCUDA/component/statecontainer/CudaMechanicalObject.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/simulation/Node.h>
#include <sofa/simulation/Simulation.h>
#include <sofa/testing/BaseTest.h>

#include <random>

namespace
{

using sofa::type::Vec3d;
using Vectors = std::vector<Vec3d>;

/// The results computed on the GPU are compared to a straightforward implementation in double precision
template<class DataTypes>
struct Gravity_test : public sofa::testing::BaseTest
{
    using Real = typename DataTypes::Real;
    using Coord = typename DataTypes::Coord;
    using VecReal = typename DataTypes::VecReal;
    using VecCoord = typename DataTypes::VecCoord;
    using DataVecCoord = sofa::Data<VecCoord>;
    using NBody = sofaastrophysics::NBodyGravityForceField<DataTypes>;
    using BarnesHut = sofaastrophysics::BarnesHutGravityForceField<DataTypes>;
    using Halo = sofaastrophysics::HernquistHaloForceField<DataTypes>;
    using ForceField = sofa::core::behavior::ForceField<DataTypes>;
    using MechanicalObject = sofa::component::statecontainer::MechanicalObject<DataTypes>;

    static constexpr bool isDouble = std::is_same_v<Real, double>;
    static constexpr double tolerance = isDouble ? 1e-12 : 2e-5;
    static constexpr double G = 2.5;

    std::mt19937 rng { 1234 };

    void doSetUp() override
    {
        sofaastrophysics::initializePlugin();
    }

    Vectors randomVectors(std::size_t size)
    {
        std::uniform_real_distribution<double> distribution(-1, 1);
        Vectors v(size);
        for (auto& vi : v)
            for (auto& c : vi)
                c = static_cast<Real>(distribution(rng)); // representable in both precisions
        return v;
    }

    std::vector<double> randomMasses(std::size_t size)
    {
        std::uniform_real_distribution<double> distribution(0.5, 2);
        std::vector<double> m(size);
        for (auto& mi : m) mi = static_cast<Real>(distribution(rng));
        return m;
    }

    static Coord toCoord(const Vec3d& v)
    {
        return Coord(static_cast<Real>(v[0]), static_cast<Real>(v[1]), static_cast<Real>(v[2]));
    }

    static void fill(DataVecCoord& data, const Vectors& values)
    {
        auto accessor = sofa::helper::getWriteAccessor(data);
        accessor.resize(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) accessor[i] = toCoord(values[i]);
    }

    static void setMasses(sofa::Data<VecReal>& data, const std::vector<double>& masses)
    {
        auto accessor = sofa::helper::getWriteAccessor(data);
        accessor.resize(masses.size());
        for (std::size_t i = 0; i < masses.size(); ++i) accessor[i] = static_cast<Real>(masses[i]);
    }

    static Vectors toVectors(const DataVecCoord& data)
    {
        Vectors v;
        for (const auto& x : sofa::helper::getReadAccessor(data)) v.emplace_back(x[0], x[1], x[2]);
        return v;
    }

    static Vectors computeForce(ForceField& ff, const Vectors& x)
    {
        // forces must be accumulated: start from a non-null vector, subtracted at the end
        const Vec3d offset(1, 2, 3);
        DataVecCoord d_x, d_v, d_f;
        fill(d_x, x);
        fill(d_f, Vectors(x.size(), offset));
        ff.addForce(sofa::core::MechanicalParams::defaultInstance(), d_f, d_x, d_v);
        Vectors f = toVectors(d_f);
        for (auto& fi : f) fi -= offset;
        return f;
    }

    /// Call the public API of the force field, which reads the vectors in a mechanical state
    static Vectors computeDForce(ForceField& ff, const Vectors& x, const Vectors& dx, double kFactor)
    {
        const auto state = sofa::core::objectmodel::New<MechanicalObject>();
        state->resize(static_cast<sofa::Size>(x.size()));

        const auto node = sofa::simulation::MainSimulation::getSimulation()->createNewNode("root");
        node->addObject(state);
        node->addObject(&ff);
        ff.init(); // finds the mechanical state in the node

        sofa::core::MechanicalParams mparams;
        mparams.setKFactor(kFactor);
        mparams.setX(sofa::core::vec_id::read_access::position);
        mparams.setV(sofa::core::vec_id::read_access::velocity);

        state->vAlloc(&mparams, sofa::core::vec_id::write_access::dx);
        state->vAlloc(&mparams, sofa::core::vec_id::write_access::force);
        fill(*state->write(sofa::core::vec_id::write_access::position), x);
        fill(*state->write(sofa::core::vec_id::write_access::dx), dx);
        fill(*state->write(sofa::core::vec_id::write_access::force), Vectors(x.size()));

        ff.addDForce(&mparams, sofa::core::vec_id::write_access::force, sofa::core::vec_id::read_access::dx,
                     sofa::core::vec_id::read_access::position, sofa::core::vec_id::read_access::velocity);
        return toVectors(*state->read(sofa::core::vec_id::read_access::force));
    }

    static double computeEnergy(const ForceField& ff, const Vectors& x)
    {
        DataVecCoord d_x;
        fill(d_x, x);
        return ff.getPotentialEnergy(sofa::core::MechanicalParams::defaultInstance(), d_x);
    }

    static void expectNear(const Vectors& actual, const Vectors& expected, double relativeTolerance)
    {
        ASSERT_EQ(actual.size(), expected.size());
        double scale = 0;
        for (const auto& v : expected) scale = std::max(scale, v.norm());
        ASSERT_GT(scale, 0);
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            // negated to fail on NaN
            ASSERT_TRUE((actual[i] - expected[i]).norm() <= relativeTolerance * scale)
                << "particle " << i << ": " << actual[i] << " instead of " << expected[i];
        }
    }

    static Vectors referenceNBody(const Vectors& x, const std::vector<double>& m, double softening)
    {
        Vectors f(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            for (std::size_t j = 0; j < x.size(); ++j)
                if (i != j)
                {
                    const Vec3d d = x[j] - x[i];
                    f[i] += d * (G * m[i] * m[j] / std::pow(d.norm2() + softening * softening, 1.5));
                }
        return f;
    }

    /// Centered finite differences of a reference force, in double precision
    template<class Force>
    static Vectors differentiate(const Force& force, const Vectors& x, const Vectors& dx, double factor)
    {
        constexpr double h = 1e-5;
        Vectors before = x, after = x;
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            before[i] -= dx[i] * h;
            after[i] += dx[i] * h;
        }
        Vectors df = force(after);
        const Vectors f0 = force(before);
        for (std::size_t i = 0; i < x.size(); ++i) df[i] = (df[i] - f0[i]) * (factor / (2 * h));
        return df;
    }

    typename NBody::SPtr createNBody(const std::vector<double>& masses, double softening)
    {
        auto ff = sofa::core::objectmodel::New<NBody>();
        ff->d_gravitationalConstant.setValue(G);
        ff->d_softening.setValue(static_cast<Real>(softening));
        setMasses(ff->d_particleMass, masses);
        return ff;
    }

    typename BarnesHut::SPtr createBarnesHut(const std::vector<double>& masses, double softening, double openingAngle)
    {
        auto ff = sofa::core::objectmodel::New<BarnesHut>();
        ff->d_gravitationalConstant.setValue(G);
        ff->d_softening.setValue(static_cast<Real>(softening));
        ff->d_openingAngle.setValue(static_cast<Real>(openingAngle));
        setMasses(ff->d_particleMass, masses);
        return ff;
    }

    /// Two distant clusters, denser in their center, so that most of the interactions are approximated
    Vectors randomClusters(std::size_t size)
    {
        Vectors x = randomVectors(size);
        for (std::size_t i = 0; i < size; ++i)
        {
            x[i] *= x[i].norm2();
            x[i][0] += i % 2 ? 4 : -4;
            for (auto& c : x[i]) c = static_cast<Real>(c);
        }
        return x;
    }

    /// Root mean square of the error, relative to the root mean square of the expected vectors
    static double relativeError(const Vectors& actual, const Vectors& expected)
    {
        double error = 0, scale = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            error += (actual[i] - expected[i]).norm2();
            scale += expected[i].norm2();
        }
        return std::sqrt(error / scale);
    }

    static constexpr double haloMass = 3, haloRadius = 0.5;
    const Vec3d center { 0.25, -0.5, 0.125 };

    typename Halo::SPtr createHalo(const std::vector<double>& masses)
    {
        auto ff = sofa::core::objectmodel::New<Halo>();
        ff->d_gravitationalConstant.setValue(G);
        ff->d_haloMass.setValue(haloMass);
        ff->d_haloRadius.setValue(haloRadius);
        ff->d_center.setValue(toCoord(center));
        setMasses(ff->d_particleMass, masses);
        return ff;
    }

    Vectors referenceHalo(const Vectors& x, const std::vector<double>& m) const
    {
        Vectors f(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            const Vec3d d = x[i] - center;
            f[i] = d * (-G * haloMass * m[i] / (d.norm() * std::pow(d.norm() + haloRadius, 2)));
        }
        return f;
    }
};

using DataTypesList = ::testing::Types<
    sofa::gpu::cuda::CudaVec3fTypes
#ifdef SOFA_GPU_CUDA_DOUBLE
    , sofa::gpu::cuda::CudaVec3dTypes
#endif
>;
TYPED_TEST_SUITE(Gravity_test, DataTypesList);

TYPED_TEST(Gravity_test, nbodyTwoParticlesWithoutSoftening)
{
    // also checks that the action of a particle on itself is not NaN
    const auto ff = this->createNBody({2, 3}, 0);
    this->expectNear(this->computeForce(*ff, {{0, 0, 0}, {2, 0, 0}}),
                     {{2.5 * 2 * 3 / 4, 0, 0}, {-2.5 * 2 * 3 / 4, 0, 0}}, this->tolerance);
}

TYPED_TEST(Gravity_test, nbodyForce)
{
    // sizes around the size of the blocks of threads
    for (const std::size_t size : {1, 255, 256, 257, 1000})
    {
        const Vectors x = this->randomVectors(size);
        const auto m = this->randomMasses(size);
        const auto ff = this->createNBody(m, 0.1);
        const Vectors f = this->computeForce(*ff, x);
        if (size == 1)
            EXPECT_EQ(f[0], Vec3d());
        else
            this->expectNear(f, this->referenceNBody(x, m, 0.1), this->tolerance);
    }
}

TYPED_TEST(Gravity_test, nbodyUniformMass)
{
    const Vectors x = this->randomVectors(300);
    this->expectNear(this->computeForce(*this->createNBody({1.5}, 0.1), x),
                     this->referenceNBody(x, std::vector<double>(x.size(), 1.5), 0.1), this->tolerance);
}

TYPED_TEST(Gravity_test, nbodyDForce)
{
    const Vectors x = this->randomVectors(300);
    const Vectors dx = this->randomVectors(300);
    const auto m = this->randomMasses(300);
    const auto expected = this->differentiate(
        [&](const Vectors& p) { return this->referenceNBody(p, m, 0.3); }, x, dx, -0.7);
    this->expectNear(this->computeDForce(*this->createNBody(m, 0.3), x, dx, -0.7), expected, 1e-4);
}

TYPED_TEST(Gravity_test, nbodyPotentialEnergy)
{
    const Vectors x = this->randomVectors(300);
    const auto m = this->randomMasses(300);
    double expected = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            expected -= this->G * m[i] * m[j] / std::sqrt((x[j] - x[i]).norm2() + 0.1 * 0.1);
    EXPECT_NEAR(this->computeEnergy(*this->createNBody(m, 0.1), x), expected, this->tolerance * std::abs(expected));
}

TYPED_TEST(Gravity_test, barnesHutIsExactWithNullOpeningAngle)
{
    // sizes around the size of the leaves, and around the changes of depth of the tree
    for (const std::size_t size : {1, 2, 31, 32, 33, 64, 65, 1000, 1025})
    {
        const Vectors x = this->randomClusters(size);
        const Vectors dx = this->randomVectors(size);
        const auto m = this->randomMasses(size);
        const auto barnesHut = this->createBarnesHut(m, 0.1, 0);
        const auto nbody = this->createNBody(m, 0.1);
        const Vectors f = this->computeForce(*barnesHut, x);
        if (size == 1)
        {
            EXPECT_EQ(f[0], Vec3d());
            continue;
        }
        this->expectNear(f, this->referenceNBody(x, m, 0.1), this->tolerance);
        const double energy = this->computeEnergy(*nbody, x);
        EXPECT_NEAR(this->computeEnergy(*barnesHut, x), energy, this->tolerance * std::abs(energy));
        this->expectNear(this->computeDForce(*barnesHut, x, dx, -0.7), this->computeDForce(*nbody, x, dx, -0.7), 5 * this->tolerance);
    }
}

TYPED_TEST(Gravity_test, barnesHutConverges)
{
    const std::size_t size = 5000;
    const Vectors x = this->randomClusters(size);
    const auto m = this->randomMasses(size);
    const Vectors expected = this->referenceNBody(x, m, 0.1);
    const double energy = this->computeEnergy(*this->createNBody(m, 0.1), x);

    double previous = 0;
    for (const auto& [openingAngle, maxError] : {std::pair{0.25, 1e-3}, {0.5, 5e-3}, {1., 3e-2}})
    {
        const auto ff = this->createBarnesHut(m, 0.1, openingAngle);
        const double error = this->relativeError(this->computeForce(*ff, x), expected);
        EXPECT_LT(error, maxError) << openingAngle;
        EXPECT_GT(error, previous) << openingAngle; // otherwise, nothing is approximated
        EXPECT_NEAR(this->computeEnergy(*ff, x), energy, maxError * std::abs(energy)) << openingAngle;
        previous = error;
    }
}

TYPED_TEST(Gravity_test, barnesHutDForce)
{
    const std::size_t size = 2000;
    const Vectors x = this->randomClusters(size);
    const Vectors dx = this->randomVectors(size);
    const auto m = this->randomMasses(size);
    const Vectors expected = this->computeDForce(*this->createNBody(m, 0.3), x, dx, -0.7);
    const Vectors df = this->computeDForce(*this->createBarnesHut(m, 0.3, 0.5), x, dx, -0.7);
    const double error = this->relativeError(df, expected);
    EXPECT_LT(error, 1e-2);
    EXPECT_GT(error, 0);
}

TYPED_TEST(Gravity_test, barnesHutDegenerateDistributions)
{
    // All the particles at the same location, without softening
    const Vectors f = this->computeForce(*this->createBarnesHut({1}, 0, 1), Vectors(200, Vec3d(0.1, 0.2, 0.3)));
    for (const auto& fi : f) EXPECT_EQ(fi, Vec3d());

    // Aligned particles, some of them without mass
    Vectors x(500);
    std::vector<double> m(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        x[i][0] = static_cast<double>(i);
        m[i] = i < 400 ? 1 : 0;
    }
    EXPECT_LT(this->relativeError(this->computeForce(*this->createBarnesHut(m, 0.1, 0.5), x), this->referenceNBody(x, m, 0.1)), 5e-3);
}

TYPED_TEST(Gravity_test, barnesHutInvalidOpeningAngle)
{
    const auto state = sofa::core::objectmodel::New<typename TestFixture::MechanicalObject>();
    state->resize(1);
    const auto node = sofa::simulation::MainSimulation::getSimulation()->createNewNode("root");
    node->addObject(state);
    const auto ff = this->createBarnesHut({1}, 0, 1.5);
    node->addObject(ff);
    EXPECT_MSG_EMIT(Error);
    ff->init();
    EXPECT_TRUE(ff->isComponentStateInvalid());
}

TYPED_TEST(Gravity_test, haloForce)
{
    const Vectors x = this->randomVectors(300);
    const auto m = this->randomMasses(300);
    this->expectNear(this->computeForce(*this->createHalo(m), x), this->referenceHalo(x, m), this->tolerance);
    this->expectNear(this->computeForce(*this->createHalo({1.5}), x),
                     this->referenceHalo(x, std::vector<double>(x.size(), 1.5)), this->tolerance);
}

TYPED_TEST(Gravity_test, haloForceIsNullInTheCenter)
{
    const Vectors f = this->computeForce(*this->createHalo({1}), {this->center});
    EXPECT_EQ(f[0], Vec3d());
}

TYPED_TEST(Gravity_test, haloDForce)
{
    const Vectors x = this->randomVectors(300);
    const Vectors dx = this->randomVectors(300);
    const auto m = this->randomMasses(300);
    const auto expected = this->differentiate(
        [&](const Vectors& p) { return this->referenceHalo(p, m); }, x, dx, -0.7);
    this->expectNear(this->computeDForce(*this->createHalo(m), x, dx, -0.7), expected, 1e-4);
}

TYPED_TEST(Gravity_test, haloPotentialEnergy)
{
    const Vectors x = this->randomVectors(300);
    const auto m = this->randomMasses(300);
    double expected = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
        expected -= this->G * this->haloMass * m[i] / ((x[i] - this->center).norm() + this->haloRadius);
    EXPECT_NEAR(this->computeEnergy(*this->createHalo(m), x), expected, this->tolerance * std::abs(expected));
}

TYPED_TEST(Gravity_test, inconsistentNumberOfMasses)
{
    const auto ff = this->createNBody({1, 2, 3}, 0);
    EXPECT_MSG_EMIT(Error);
    const Vectors f = this->computeForce(*ff, {{0, 0, 0}, {2, 0, 0}});
    EXPECT_EQ(f[0], Vec3d());
}

} // namespace
