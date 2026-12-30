#!/usr/bin/env bash
# Run an OBMD example and check or plot its result.
#
#   bash run.sh [equilibrium|ultrasound] [LAMMPS arguments]
#
# All files are written to output/<name>/. The exit status of the equilibrium
# case is nonzero if the density error exceeds the tolerance.
#
# LAMMPS is taken from the first of these that exists:
#   LAMMPS_BIN            executable set by the user
#   EBROOTLAMMPS/bin/lmp  loaded EasyBuild module, used in the CI
#   build/lmp_mpi         made by mpi_build.sh
#   build-obmd/lmp_mpi    small build without waLBerla, made here when needed
# Other settings: NP (MPI ranks, default 4), PYTHON (interpreter with NumPy)
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)

name=equilibrium
if [[ $# -gt 0 && $1 != -* ]]; then
    name=$1
    shift
fi
case $name in
    equilibrium) analysis=check_equilibrium.py ;;
    ultrasound)  analysis=plot.py ;;
    *) echo "Unknown case '$name'. Use equilibrium or ultrasound." >&2; exit 2 ;;
esac

if [[ -n ${LAMMPS_BIN:-} ]]; then
    exe=$LAMMPS_BIN
elif [[ -n ${EBROOTLAMMPS:-} ]]; then
    exe=$EBROOTLAMMPS/bin/lmp
else
    eessi=/cvmfs/software.eessi.io/versions/2025.06/init/bash
    if [[ -r $eessi ]]; then
        source "$eessi"
        module load gompi/2025a CMake/3.31.3-GCCcore-14.2.0 Ninja/1.12.1-GCCcore-14.2.0 \
            SciPy-bundle/2025.06-gfbf-2025a matplotlib/3.10.3-gfbf-2025a
    elif ! command -v mpirun > /dev/null; then
        # compiler and MPI modules of the HPC, normally loaded at login
        module load gnu9 openmpi4
    fi
    exe=$root/build/lmp_mpi
    if [[ ! -x $exe ]]; then
        exe=$root/build-obmd/lmp_mpi
        if [[ ! -x $exe ]]; then
            echo "Building LAMMPS with the OBMD package in $root/build-obmd"
            cmake -S "$root/cmake" -B "$root/build-obmd" \
                -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_COMPILER=mpicxx \
                -D CMAKE_BUILD_RPATH="${EBROOTGCCCORE:+$EBROOTGCCCORE/lib64}" \
                -D LAMMPS_MACHINE=mpi -D BUILD_MPI=ON -D BUILD_OMP=OFF \
                -D BUILD_SHARED_LIBS=ON -D PKG_DPD-BASIC=ON -D PKG_OBMD=ON \
                -D DOWNLOAD_POTENTIALS=OFF
            cmake --build "$root/build-obmd" --target lmp --parallel "${BUILD_JOBS:-4}"
        fi
    fi
fi
if [[ ! -x $exe ]]; then
    echo "LAMMPS not found at $exe" >&2
    exit 1
fi
if [[ -z ${PYTHON:-} ]]; then
    # Python environment for machines without EESSI, see README.md
    PYTHON=$root/build-venv/bin/python
    [[ -x $PYTHON && -z ${EBROOTPYTHON:-} ]] || PYTHON=python3
fi

# CI machines have fewer cores than MPI ranks. Settings for Open MPI 4 and 5.
export OMPI_MCA_rmaps_base_oversubscribe=1
export PRTE_MCA_rmaps_default_mapping_policy=${PRTE_MCA_rmaps_default_mapping_policy:-:oversubscribe}
export OMP_NUM_THREADS=1

out=$here/output/$name
mkdir -p "$out"
cd "$out"
# never analyze profiles of an earlier run
rm -f settings.dat density.dat drive.dat profile.dat
echo "LAMMPS: $exe"
echo "Output: $out"

# Failed insertion attempts are normal. Keep their messages out of the output.
mpirun -np "${NP:-4}" "$exe" -in "$here/in.$name" "$@" 2>&1 |
    grep --line-buffered -v "Can not insert particle/molecule" | tee screen.out
"$PYTHON" "$here/$analysis" | tee result.txt
