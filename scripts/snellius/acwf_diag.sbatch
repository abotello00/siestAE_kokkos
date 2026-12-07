#!/bin/bash -l
#SBATCH --job-name=skk-diag
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=16:00:00
#SBATCH --output=slurm-%x-%j.out
# Diagnostic EOS with extra Settings (see acwf_diag.py):
#   sbatch -J d-Au-t2-nr scripts/snellius/acwf_diag.sbatch Au-X/FCC tier2 tight relativity=none
# Result: acwf_runs/diag/<job name>.json
# Optional first argument build=<absolute build dir> runs another build (sbatch does not reliably pass
# SKK_BUILD from the shell), e.g. to test a change beside jobs that use the default build.
set -uo pipefail
if [[ "${1:-}" == build=* ]]; then
    export SKK_BUILD="$(realpath -m "${1#build=}")"
    shift
fi
source scripts/snellius/env_genoa.sh
cd "$SKK_ROOT"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  $*"
"$SKK_PY" -W ignore scripts/snellius/acwf_diag.py "$1" "$2" "$3" "acwf_runs/diag/${SLURM_JOB_NAME}.json" "${@:4}"
