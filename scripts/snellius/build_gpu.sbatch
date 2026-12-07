#!/bin/bash -l
#SBATCH --job-name=skk-build-gpu
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
# Compile a CUDA build (configured by configure_gpu.sh) on a CPU node: nvcc needs no GPU.
#   sbatch scripts/snellius/build_gpu.sbatch <abs build dir>
set -uo pipefail
[ $# -ge 1 ] && export SKK_GPU_BUILD="$(realpath -m "$1")"
source scripts/snellius/env_gpu.sh
cd "$SKK_ROOT"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  build $SKK_BUILD"
cmake --build "$SKK_BUILD" -j "$SLURM_CPUS_PER_TASK"
