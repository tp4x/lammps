# The bridge uses C++20 and the shared waLBerla libraries.
if(CMAKE_CXX_STANDARD LESS 20 OR NOT BUILD_SHARED_LIBS)
  message(FATAL_ERROR "MDLBM requires -D CMAKE_CXX_STANDARD=20 -D BUILD_SHARED_LIBS=ON")
endif()

include(FetchContent)
find_package(Git REQUIRED)
find_package(Boost 1.74 CONFIG REQUIRED COMPONENTS serialization mpi)

# Use the revision matching the generated kernels. The MPI buffer patch
# avoids zero-length allocations in the send/receive buffer move operations.
FetchContent_Declare(walberla
  GIT_REPOSITORY https://github.com/lssfau/walberla.git
  GIT_TAG f36fa0a68bae59f0b516f6587ea8fa7c24a41141
  GIT_SUBMODULES ""  # The bridge does not use waLBerla Python bindings.
  UPDATE_DISCONNECTED TRUE
  PATCH_COMMAND ${GIT_EXECUTABLE} apply --unidiff-zero -p0 ${CMAKE_CURRENT_SOURCE_DIR}/walberla.patch)

foreach(component TESTS BENCHMARKS TOOLS TUTORIALS SHOWCASES DOC)
  set(WALBERLA_BUILD_${component} OFF CACHE BOOL "Build waLBerla ${component}")
endforeach()
set(WALBERLA_LOGLEVEL WARNING CACHE STRING "waLBerla log level")
set(WALBERLA_BUILD_WITH_MPI ON CACHE BOOL "Build waLBerla with MPI")
set(WALBERLA_BUILD_WITH_FASTMATH OFF CACHE BOOL "Enable fast math")

# Keep waLBerla library names distinct from other LAMMPS dependencies.
set(CMAKE_EXPORT_NO_PACKAGE_REGISTRY ON)
set(saved_library_prefix "${CMAKE_SHARED_LIBRARY_PREFIX}")
set(CMAKE_SHARED_LIBRARY_PREFIX "libwalberla_")
FetchContent_MakeAvailable(walberla)
set(CMAKE_SHARED_LIBRARY_PREFIX "${saved_library_prefix}")

set(WALBERLA_LIBS core domain_decomposition blockforest
    boundary field lbm timeloop vtk)
include(${CMAKE_CURRENT_SOURCE_DIR}/espresso_override_clang_tidy_checks.cmake)
add_library(espresso_cpp_flags INTERFACE)
add_library(espresso::cpp_flags ALIAS espresso_cpp_flags)
add_subdirectory(${LAMMPS_SOURCE_DIR}/utils utils_build)
install(TARGETS espresso_utils EXPORT LAMMPS_Targets)
add_subdirectory(${LAMMPS_SOURCE_DIR}/walberla_bridge walberla_bridge_build)
target_link_libraries(lammps PRIVATE espresso::walberla espresso::walberla_codegen)
target_include_directories(lammps PRIVATE ${walberla_SOURCE_DIR}/src ${walberla_BINARY_DIR}/src)

# Correct source/build include paths before exporting waLBerla targets.
# Preserve unrelated usage requirements supplied by waLBerla.
function(lammps_fix_export_include target build_dir install_dir)
  string(REGEX REPLACE "/+$" "" build_dir "${build_dir}")
  get_target_property(old_dirs ${target} INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT old_dirs)
    return()
  endif()

  set(new_dirs)
  foreach(dir IN LISTS old_dirs)
    string(REGEX REPLACE "/+$" "" normalized "${dir}")
    if("${normalized}" STREQUAL "${build_dir}")
      list(APPEND new_dirs
        "$<BUILD_INTERFACE:${build_dir}>"
        "$<INSTALL_INTERFACE:${install_dir}>"
      )
    elseif("${normalized}" STREQUAL "${build_dir}/SYSTEM")
      # Discard the bogus include directory from misplaced SYSTEM syntax.
    else()
      list(APPEND new_dirs "${dir}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES new_dirs)
  set_property(TARGET ${target}
    PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${new_dirs}"
  )
endfunction()

lammps_fix_export_include(core
  "${walberla_SOURCE_DIR}/src"
  "${CMAKE_INSTALL_INCLUDEDIR}/walberla"
)
lammps_fix_export_include(core
  "${walberla_BINARY_DIR}/src"
  "${CMAKE_INSTALL_INCLUDEDIR}/walberla"
)
foreach(dep IN ITEMS lodepng sqlite3)
  lammps_fix_export_include(${dep}
    "${walberla_SOURCE_DIR}/extern/${dep}"
    "${CMAKE_INSTALL_INCLUDEDIR}/walberla/extern/${dep}"
  )
endforeach()

# Header source entries are for the build tree only. Installed headers
# are supplied by the install(DIRECTORY ...) rules below.
foreach(walberla_header_target IN ITEMS communication stencil)
  get_target_property(walberla_interface_sources
    ${walberla_header_target} INTERFACE_SOURCES)
  if(walberla_interface_sources)
    set(walberla_export_sources)
    foreach(walberla_source IN LISTS walberla_interface_sources)
      if(IS_ABSOLUTE "${walberla_source}" AND
         "${walberla_source}" MATCHES "[.](h|hpp|hxx|inl|inc|cuh)$")
        list(APPEND walberla_export_sources
          "$<BUILD_INTERFACE:${walberla_source}>")
      else()
        list(APPEND walberla_export_sources "${walberla_source}")
      endif()
    endforeach()
    set_property(TARGET ${walberla_header_target}
      PROPERTY INTERFACE_SOURCES "${walberla_export_sources}")
  endif()
endforeach()

install(TARGETS ${WALBERLA_LIBS} lodepng sqlite3 lbm_generated pe pe_coupling
        pde mesa_pd lbm_mesapd_coupling sqlite executiontree geometry postprocessing gather gui
        communication stencil EXPORT LAMMPS_Targets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Preserve relative include paths for source and generated headers.
install(DIRECTORY
  "${walberla_SOURCE_DIR}/src/"
  "${walberla_BINARY_DIR}/src/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/walberla"
  FILES_MATCHING
    PATTERN "*.h"
    PATTERN "*.hpp"
    PATTERN "*.hxx"
    PATTERN "*.inl"
    PATTERN "*.inc"
    PATTERN "*.cuh"
)
foreach(dep IN ITEMS lodepng sqlite3)
  install(DIRECTORY "${walberla_SOURCE_DIR}/extern/${dep}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/walberla/extern/${dep}"
    FILES_MATCHING
      PATTERN "*.h"
      PATTERN "*.hpp"
  )
endforeach()
