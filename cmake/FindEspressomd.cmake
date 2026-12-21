set(ESPRESSOMD_DIR ESPRESSOMD_DIR-NOTFOUND CACHE PATH "EspressoMD path")

set(Espressomd_FOUND FALSE)

if (ESPRESSOMD_DIR)
    set(Espressomd_FOUND TRUE)
    add_subdirectory( ${ESPRESSOMD_DIR} espresso  )
    message(STATUS "Using EspressoMD from ${ESPRESSOMD_DIR}")
else()
    message(WARNING "EspressoMD not found - Use 'cmake -DESPRESSOMD_DIR=path_to_espressomd' to specify the path.")
endif()