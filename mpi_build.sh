#!/usr/bin/env bash
# Build MPI-only LAMMPS with the packages used by the SWINGER-OBMD examples.
set -e

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build="$root/build"

source /cvmfs/software.eessi.io/versions/2025.06/init/bash
module load gompi/2025a CMake/3.31.3-GCCcore-14.2.0 Ninja/1.12.1-GCCcore-14.2.0

cmake -S "$root/cmake" -B "$build" -G Ninja \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_BUILD_RPATH="$EBROOTGCCCORE/lib64" \
    -D CMAKE_CXX_COMPILER=mpicxx \
    -D LAMMPS_MACHINE=mpi \
    -D BUILD_MPI=ON \
    -D BUILD_OMP=OFF \
    -D PKG_SWINGER-OBMD=ON \
    -D PKG_MOLECULE=ON \
    -D PKG_RIGID=ON \
    -D DOWNLOAD_POTENTIALS=OFF

cmake --build "$build" --target lmp --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-${SLURM_CPUS_PER_TASK:-4}}"
echo "Built $build/lmp_mpi"
