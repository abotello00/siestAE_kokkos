#!/bin/bash -l
#SBATCH --job-name=skk-test
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
# Run the C++ and Python test suites on a genoa node (after build_genoa.sbatch).
# Optional argument: build directory (sbatch does not reliably pass SKK_BUILD from the shell).
set -uo pipefail
[ $# -ge 1 ] && export SKK_BUILD="$(realpath -m "$1")" # absolute: test_genoa links it
source scripts/snellius/env_genoa.sh
cd "$SKK_ROOT"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  commit $(git log --oneline -1)"
"$SKK_BUILD/siesta_kokkos_tests" --durations yes > "test-cpp-$SLURM_JOB_ID.log" 2>&1
echo "C++ tests exit $?"; tail -3 "test-cpp-$SLURM_JOB_ID.log"
# The parity tests run build/cpu-openmp and build/cpu-serial (the laptop presets): link the genoa builds.
ln -sfn "$SKK_BUILD" build/cpu-openmp
[ -d build/genoa-serial ] && ln -sfn "$SKK_ROOT/build/genoa-serial" build/cpu-serial
"$SKK_PY" -m pytest -q tests/parity > "test-py-$SLURM_JOB_ID.log" 2>&1
echo "pytest exit $?"; tail -3 "test-py-$SLURM_JOB_ID.log"
