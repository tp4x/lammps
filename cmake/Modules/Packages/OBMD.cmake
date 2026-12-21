# OBMD supplies the coupling-aware fix obmd and the same lj/cut/rf pair
# style as SWINGER-OBMD. Keep the latter's independent fix swinger/obmd.
if(PKG_SWINGER-OBMD)
  get_target_property(LAMMPS_SOURCES lammps SOURCES)
  list(REMOVE_ITEM LAMMPS_SOURCES
    ${SWINGER-OBMD_SOURCES_DIR}/fix_obmd_merged.cpp
    ${SWINGER-OBMD_SOURCES_DIR}/pair_lj_cut_rf.cpp)
  set_property(TARGET lammps PROPERTY SOURCES "${LAMMPS_SOURCES}")
endif()

# The package registry also scans headers of disabled packages.
foreach(property FIX PKGFIX PAIR PKGPAIR)
  get_property(headers GLOBAL PROPERTY ${property})
  list(REMOVE_ITEM headers
    ${SWINGER-OBMD_SOURCES_DIR}/fix_obmd_merged.h
    ${SWINGER-OBMD_SOURCES_DIR}/pair_lj_cut_rf.h)
  set_property(GLOBAL PROPERTY ${property} "${headers}")
endforeach()
