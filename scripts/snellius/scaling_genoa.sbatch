#!/bin/bash -l
#SBATCH --job-name=skk-scaling
#SBATCH --partition=genoa
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
# Strong scaling of SIESTA (MPI) vs siesta_kokkos (OpenMP) on one genoa node
# (docs/design/bench_scaling.py). Allocate at least max(n) tasks, e.g.
#   sbatch scripts/snellius/scaling_genoa.sbatch <abs build> <abs out.json> 12 24 48
#   sbatch --ntasks=192 --exclusive scripts/snellius/scaling_genoa.sbatch <build> <out> 192
# A leading --codes=skk (or --codes=siesta) runs only that code.
set -uo pipefail
build="$(realpath -m "$1")"; out="$(realpath -m "$2")"; shift 2
export SKK_BUILD="$build"
source scripts/snellius/env_genoa.sh
# SIESTA (user build, foss/2025a + netCDF-Fortran; same GCC 14.2 toolchain as the engine)
module load foss/2025a netCDF-Fortran/4.6.2-gompi-2025a >/dev/null 2>&1
export SIESTA="${SIESTA:-$HOME/wdir/siesta_spglib/build-genoa/Src/siesta}"
export PSEUDO_DIR="${PSEUDO_DIR:-$HOME/wdir/pseudos/nc-sr-05_pbe_standard_psml}"
export SIESTA_LAUNCH="srun --cpu-bind=cores --ntasks={n} --cpus-per-task=1"
export FLEXIBLAS=OPENBLAS
cd "$SKK_ROOT"
echo "host $(hostname)  tasks $SLURM_NTASKS  build $SKK_BUILD  siesta $SIESTA"
lscpu | grep -E "Model name|^CPU\(s\)|NUMA node\(s\)"
codes=(siesta skk)
if [[ "${1:-}" == --codes=* ]]; then
    IFS=, read -r -a codes <<< "${1#--codes=}"; shift
fi
for n in "$@"; do
    "$SKK_PY" docs/design/bench_scaling.py "$out" "$n" "${codes[@]}"
done
