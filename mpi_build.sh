#!/usr/bin/env bash
# Build SWINGER-OBMD and the CPU MD-LBM coupling with EESSI and MPI.
set -e
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build="$root/build"

source /cvmfs/software.eessi.io/versions/2025.06/init/bash
module load gompi/2025a Boost.MPI/1.88.0-gompi-2025a \
    CMake/3.31.3-GCCcore-14.2.0 Ninja/1.12.1-GCCcore-14.2.0

# For offline builds, point WALBERLA_SOURCE_DIR at a prepatched checkout.
args=()
if [[ -n ${WALBERLA_SOURCE_DIR:-} ]]; then
    args+=("-DFETCHCONTENT_SOURCE_DIR_WALBERLA=$WALBERLA_SOURCE_DIR")
fi

cmake -S "$root/cmake" -B "$build" -G Ninja \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_BUILD_RPATH="$EBROOTGCCCORE/lib64" \
    -D CMAKE_CXX_COMPILER=mpicxx \
    -D CMAKE_CXX_STANDARD=20 \
    -D LAMMPS_MACHINE=mpi \
    -D BUILD_MPI=ON -D BUILD_OMP=OFF -D BUILD_SHARED_LIBS=ON \
    -D PKG_DPD-BASIC=ON -D PKG_MOLECULE=ON \
    -D PKG_OBMD=ON -D PKG_MDLBM=ON \
    -D PKG_SWINGER-OBMD=ON -D PKG_RIGID=ON \
    -D WALBERLA_BUILD_WITH_CUDA=OFF -D WALBERLA_BUILD_WITH_OPENMP=OFF \
    -D DOWNLOAD_POTENTIALS=OFF "${args[@]}"

cmake --build "$build" --target lmp --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-${SLURM_CPUS_PER_TASK:-4}}"
echo "Built $build/lmp_mpi"
