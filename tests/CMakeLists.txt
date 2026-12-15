# SPDX-FileCopyrightText: SOFA.Astrophysics contributors
# SPDX-License-Identifier: LGPL-2.1-or-later
cmake_minimum_required(VERSION 3.12)
project(SOFA.Astrophysics_test VERSION 1.0)
find_package(Sofa.Testing REQUIRED)

set(SOURCE_FILES
    test.cpp
)

add_executable(${PROJECT_NAME} ${SOURCE_FILES})

target_link_libraries(${PROJECT_NAME} Sofa.Testing SOFA.Astrophysics)

add_test(NAME ${PROJECT_NAME} COMMAND ${PROJECT_NAME})
