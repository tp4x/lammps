#!/usr/bin/env bash
# Run a coupled LBM-DPD-LBM example and compare it with its reference.
#
#   bash run.sh [equilibrium|ultrasound] [LAMMPS arguments]
#
# All files are written to output/<name>/. The exit status is nonzero if the
# run fails or its error exceeds the tolerance.
#
# LAMMPS is taken from the first of these that exists:
#   LAMMPS_BIN            executable set by the user
#   EBROOTLAMMPS/bin/lmp  loaded EasyBuild module, used in the CI
#   build/lmp_mpi         made by mpi_build.sh
#   build-mdlbm/lmp_mpi   build with the modules of an HPC without EESSI
# Other settings: NP (MPI ranks, default 4), PYTHON (interpreter with NumPy),
# OUTPUT (directory to use instead of output/)
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)

name=equilibrium
if [[ $# -gt 0 && $1 != -* ]]; then
    name=$1
    shift
fi
case $name in
    equilibrium|ultrasound) ;;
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
        module load gompi/2025a Boost.MPI/1.88.0-gompi-2025a \
            SciPy-bundle/2025.06-gfbf-2025a matplotlib/3.10.3-gfbf-2025a
    elif ! command -v mpirun > /dev/null; then
        # compiler and MPI modules of the HPC, normally loaded at login
        module load gnu9 openmpi4
    fi
    exe=$root/build/lmp_mpi
    [[ -x $exe ]] || exe=$root/build-mdlbm/lmp_mpi
fi
if [[ ! -x $exe ]]; then
    echo "LAMMPS not found at $exe. Build it with $root/mpi_build.sh or set LAMMPS_BIN." >&2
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

out=${OUTPUT:-$here/output}/$name
mkdir -p "$out"
cd "$out"
# The solver appends to its profiles, so remove those of an earlier run.
rm -f ./*.out ./*.dat ./*.png result.txt
echo "LAMMPS: $exe"
echo "Output: $out"

mpirun -np "${NP:-4}" "$exe" -in "$here/in.$name" "$@" 2>&1 |
    grep --line-buffered -v "Can not insert particle/molecule" | tee screen.log
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$here/check_$name.py" | tee result.txt
