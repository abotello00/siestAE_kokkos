#!/bin/bash -l
#SBATCH --job-name=skk-bench-gpu
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
# GPU tests ([hartree], [device], [ssf]), then several runs of docs/design/bench_hartree_device.py
# into one JSON file; the runs are separated by "--":
#   sbatch [--partition=gpu_a100] scripts/snellius/bench_gpu.sbatch <abs build dir> <out.json> \
#       si8 si64 --backends=device --grid=host -- si64 --backends=device --eta-scale=1,1.5,2
set -uo pipefail
build="$(realpath -m "$1")"; out="$(realpath -m "$2")"; shift 2
export SKK_GPU_BUILD="$build"
source scripts/snellius/env_gpu.sh
cd "$SKK_ROOT"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  build $SKK_BUILD"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$SKK_BUILD/siesta_kokkos_tests" "[hartree],[device],[ssf]" > "test-gpu-$SLURM_JOB_ID.log" 2>&1
echo "gpu tests exit $?"; tail -3 "test-gpu-$SLURM_JOB_ID.log"
run=()
for a in "$@" "--"; do
    if [[ "$a" == "--" ]]; then
        if (( ${#run[@]} )); then
            echo "== bench ${run[*]}"
            "$SKK_PY" docs/design/bench_hartree_device.py "$out" "${run[@]}"
        fi
        run=()
    else
        run+=("$a")
    fi
done
