#!/usr/bin/env bash
# Run the two-rank OBMD example. Use --smoke for two short iterations.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
export LAMMPS_BIN="$PWD/../../build/lmp_mpi"
if [[ ! -x "$LAMMPS_BIN" ]]; then
    echo "Build LAMMPS first with ../../mpi_build.sh" >&2
    exit 1
fi

source /cvmfs/software.eessi.io/versions/2025.06/init/bash
module load gompi/2025a SciPy-bundle/2025.06-gfbf-2025a matplotlib/3.10.3-gfbf-2025a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/../../build/.cache"
export MPLCONFIGDIR="$PWD/../../build/matplotlib"
export PYTHONDONTWRITEBYTECODE=1

python3 -u run_spc_swinger_dpd_4_1_obmd.py --plot "$@"
