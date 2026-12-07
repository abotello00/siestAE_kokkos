#!/bin/bash -l
#SBATCH --job-name=skk-build
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
# Build engine and tests on a genoa node (after scripts/snellius/configure_genoa.sh).
# Optional argument: build directory (sbatch does not reliably pass SKK_BUILD from the shell).
set -uo pipefail
[ $# -ge 1 ] && export SKK_BUILD="$(realpath -m "$1")" # absolute: test_genoa links it
source scripts/snellius/env_genoa.sh
cd "$SKK_ROOT"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  commit $(git log --oneline -1)"
cmake --build "$SKK_BUILD" -j "$SLURM_CPUS_PER_TASK" || exit 1
if [ -d "$SKK_ROOT/build/genoa-serial" ]; then
    cmake --build "$SKK_ROOT/build/genoa-serial" -j "$SLURM_CPUS_PER_TASK" --target siesta_kokkos_run
fi
