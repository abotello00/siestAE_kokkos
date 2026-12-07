#!/bin/bash -l
#SBATCH --job-name=skk-hartree-gpu
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
# Device Hartree on one GPU: the [hartree] Catch2 tests, then host vs device energies and timings.
#   sbatch [--partition=gpu_h100] scripts/snellius/hartree_gpu.sbatch <abs build dir> <out.json> [case ...]
set -uo pipefail
build="$(realpath -m "$1")"; out="$(realpath -m "$2")"; shift 2
export SKK_GPU_BUILD="$build"
source scripts/snellius/env_gpu.sh
cd "$SKK_ROOT"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  build $SKK_BUILD"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$SKK_BUILD/siesta_kokkos_tests" "[hartree]" > "test-hartree-gpu-$SLURM_JOB_ID.log" 2>&1
echo "hartree tests exit $?"; tail -3 "test-hartree-gpu-$SLURM_JOB_ID.log"
"$SKK_PY" docs/design/bench_hartree_device.py "$out" "$@"
