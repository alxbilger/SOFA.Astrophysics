# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
# CMakeLists.txt for SOFA.Astrophysics plugin
cmake_minimum_required(VERSION 3.22)
project(SOFA.Astrophysics VERSION 1.0 LANGUAGES CUDA CXX)

find_package(Sofa.Core REQUIRED)
# Also defines CMAKE_CUDA_ARCHITECTURES, so the kernels target the same GPUs as SofaCUDA
find_package(SofaCUDA.Core REQUIRED)
sofa_find_package(SofaCUDA.Component REQUIRED)

set(HEADER_FILES
    src/SOFA.Astrophysics/config.h.in
    src/SOFA.Astrophysics/init.h
    src/SOFA.Astrophysics/BarnesHutGravityForceField.h
    src/SOFA.Astrophysics/BarnesHutGravityForceField.inl
    src/SOFA.Astrophysics/GravityInteraction.cuh
    src/SOFA.Astrophysics/GravityKernels.h
    src/SOFA.Astrophysics/HernquistHaloForceField.h
    src/SOFA.Astrophysics/HernquistHaloForceField.inl
    src/SOFA.Astrophysics/NBodyGravityForceField.h
    src/SOFA.Astrophysics/NBodyGravityForceField.inl
    src/SOFA.Astrophysics/ParticleMass.h
)

set(SOURCE_FILES
    src/SOFA.Astrophysics/init.cpp
    src/SOFA.Astrophysics/BarnesHutGravityForceField.cpp
    src/SOFA.Astrophysics/HernquistHaloForceField.cpp
    src/SOFA.Astrophysics/NBodyGravityForceField.cpp
)

set(CUDA_SOURCES
    src/SOFA.Astrophysics/BarnesHutGravityForceField.cu
    src/SOFA.Astrophysics/HernquistHaloForceField.cu
    src/SOFA.Astrophysics/NBodyGravityForceField.cu
)

add_library(${PROJECT_NAME} SHARED ${HEADER_FILES} ${SOURCE_FILES} ${CUDA_SOURCES})
target_link_libraries(${PROJECT_NAME} PUBLIC Sofa.Core SofaCUDA.Component)
if(MSVC)
    # Required by Thrust
    target_compile_options(${PROJECT_NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

sofa_create_package_with_targets(
    PACKAGE_NAME ${PROJECT_NAME}
    PACKAGE_VERSION ${PROJECT_VERSION}
    TARGETS ${PROJECT_NAME} AUTO_SET_TARGET_PROPERTIES
    INCLUDE_SOURCE_DIR "src"
    INCLUDE_INSTALL_DIR ${PROJECT_NAME}
    RELOCATABLE "plugins"
    )
    
cmake_dependent_option(SOFA_ASTROPHYSICS_BUILD_TESTS "Compile the automatic tests" ON "SOFA_BUILD_TESTS OR NOT DEFINED SOFA_BUILD_TESTS" OFF)
if(SOFA_ASTROPHYSICS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
