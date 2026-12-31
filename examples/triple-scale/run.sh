#!/usr/bin/env bash
# Run from any directory. Pass LAMMPS options such as -var steps 2000.
#
#   ./run.sh equilibrium   validation: 50 LBM steps with the stored thermodynamic force
#   ./run.sh td-update     validation: the same from zero force, corrected twice
#
# Both compare the result with a stored reference. The exit status is nonzero if
# an error exceeds its tolerance. The other cases are described in README.md.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
exe=${LAMMPS_BIN:-${EBROOTLAMMPS:+$EBROOTLAMMPS/bin/lmp}}   # EasyBuild module in the CI
exe=${exe:-$root/build/lmp_mpi}
if [[ -z ${LAMMPS_BIN:-}${EBROOTLAMMPS:-} && ! -x $exe ]]; then
    exe=$root/build-mdlbm/lmp_mpi
fi
python=${PYTHON:-python3}
if [[ -z ${PYTHON:-}${EBROOTPYTHON:-} && -x $root/build-venv/bin/python ]]; then
    python=$root/build-venv/bin/python
fi
out=$here/output
input=$here/in.triple-scale
check=
case ${1:-} in
    equilibrium|td-update)
        check=$1
        shift
        out=$out/$check
        # LAMMPS uses the first value given for a variable
        set -- "$@" -var steps 1000
        if [[ $check == td-update ]]; then
            input=$here/in.td_update
            set -- "$@" -var n 500 -var strength 20.0
        fi
        ;;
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
# CI machines may have fewer cores than MPI ranks. Settings for Open MPI 4 and 5.
export OMPI_MCA_rmaps_base_oversubscribe=1
export PRTE_MCA_rmaps_default_mapping_policy=${PRTE_MCA_rmaps_default_mapping_policy:-:oversubscribe}
export OMP_NUM_THREADS=1 MULTIXSCALE_TRACE_HANDOFF=1 LB_COUPLING_DIAGNOSTICS=1
rm -f profile.dat td_force_final.dat
# waLBerla appends its diagnostics across runs.
for file in MD_LB_NormalRelaxation.out LBM_X_Profile.out MDLBM_TractionPublished.out LBM_Mass.out \
            LBM_FaceReconstruction.out LBM_ShearTarget.out LBM_StreamedNormalFlux.out; do
    : > "$file"
done
if [[ ${mode:-} == no-td ]]; then
    sed '/^[[:space:]]*tdforce /d' "$input" > in.no-td
    input=$out/in.no-td
fi
mpirun -np "${NP:-2}" "$exe" -var water "$here/../SWINGER-OBMD" -in "$input" "$@" 2>&1 | tee screen.out
"$python" "$here/plot.py" | tee summary.txt
if [[ -n $check ]]; then
    "$python" "$here/check.py" "$check" | tee result.txt
fi
