#!/usr/bin/env bash
# Run from any directory. Pass LAMMPS options such as -var steps 2000.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
exe=${LAMMPS_BIN:-$root/build/lmp_mpi}
if [[ -z ${LAMMPS_BIN:-} && ! -x $exe ]]; then
    exe=$root/build-mdlbm/lmp_mpi
fi
python=${PYTHON:-python3}
if [[ -z ${PYTHON:-} && -x $root/build-venv/bin/python ]]; then
    python=$root/build-venv/bin/python
fi
out=$here/output
case ${1:-} in
    long|lb-pressure|fixed-pressure|no-td)
        mode=$1
        shift
        out=$out/$mode
        if [[ $mode != long ]]; then
            set -- -var pref 13.69 "$@"
        fi
        if [[ $mode == fixed-pressure || $mode == no-td ]]; then
            set -- -var fixed 1 "$@"
        fi
        set -- -var steps 10000 "$@"
        ;;
esac
mkdir -p "$out"
cd "$out"
export OMP_NUM_THREADS=1 MULTIXSCALE_TRACE_HANDOFF=1 LB_COUPLING_DIAGNOSTICS=1
# waLBerla appends its diagnostics across runs.
for file in MD_LB_NormalRelaxation.out LBM_X_Profile.out MDLBM_TractionPublished.out LBM_Mass.out \
            LBM_FaceReconstruction.out LBM_ShearTarget.out LBM_StreamedNormalFlux.out; do
    : > "$file"
done
input=$here/in.triple-scale
if [[ ${mode:-} == no-td ]]; then
    sed '/^[[:space:]]*tdforce /d' "$input" > in.no-td
    input=$out/in.no-td
fi
mpirun -np "${NP:-2}" "$exe" -var water "$here/../SWINGER-OBMD" -in "$input" "$@" 2>&1 | tee screen.out
"$python" "$here/plot.py" | tee summary.txt
