#!/usr/bin/env bash
# Run from any directory. Each run gets its own output files.
set -e
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exe="$here/../../build/lmp_mpi"
if [[ ! -x "$exe" ]]; then
    echo "Build LAMMPS first with $here/../../mpi_build.sh" >&2
    exit 1
fi

source /cvmfs/software.eessi.io/versions/2025.06/init/bash
module load gompi/2025a Boost.MPI/1.88.0-gompi-2025a
out=$(mktemp -d "$here/../../build/ultrasound.XXXXXXXX")
cd "$out"
echo "Output directory: $PWD"
mpirun -np "${NP:-2}" "$exe" -in "$here/in.ultrasound" "$@"

module load SciPy-bundle/2025.06-gfbf-2025a matplotlib/3.10.3-gfbf-2025a
python3 "$here/plot.py"
echo "Plots in $PWD (ultrasound.png, density.png, velocity.png, phases.png)"
