// SPDX-FileCopyrightText: SOFA.Astrophysics contributors
// SPDX-License-Identifier: LGPL-2.1-or-later
#include <SOFA.Astrophysics/init.h>
#include <SofaCUDA/component/init.h>
#include <sofa/core/ObjectFactory.h>
#include <sofa/helper/system/PluginManager.h>

namespace sofaastrophysics
{

extern void registerBarnesHutGravityForceField(sofa::core::ObjectFactory* factory);
extern void registerHernquistHaloForceField(sofa::core::ObjectFactory* factory);
extern void registerNBodyGravityForceField(sofa::core::ObjectFactory* factory);

void initializePlugin() 
{
    static bool first = true;
    if (first) {
        first = false;
        sofacuda::component::init();

        // make sure that this plugin is registered into the PluginManager
        sofa::helper::system::PluginManager::getInstance().registerPlugin(MODULE_NAME);
    }
}

}

extern "C" 
{
    SOFA_ASTROPHYSICS_API void initExternalModule() 
    {
        sofaastrophysics::initializePlugin();
    }

    SOFA_ASTROPHYSICS_API const char* getModuleName() 
    {
        return sofaastrophysics::MODULE_NAME;
    }

    SOFA_ASTROPHYSICS_API const char* getModuleVersion() 
    {
        return sofaastrophysics::MODULE_VERSION;
    }

    SOFA_ASTROPHYSICS_API const char* getModuleLicense() 
    {
        return "LGPL-2.1-or-later";
    }

    SOFA_ASTROPHYSICS_API const char* getModuleDescription() 
    {
        return "Gravitational forces computed on the GPU using CUDA";
    }

    SOFA_ASTROPHYSICS_API void registerObjects(sofa::core::ObjectFactory* factory)
    {
        sofaastrophysics::registerBarnesHutGravityForceField(factory);
        sofaastrophysics::registerHernquistHaloForceField(factory);
        sofaastrophysics::registerNBodyGravityForceField(factory);
    }
}
