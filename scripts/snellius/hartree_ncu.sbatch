#!/bin/bash -l
#SBATCH --job-name=skk-hartree-ncu
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=slurm-%x-%j.out
# Nsight Compute profile of one launch of the device Hartree point kernel (Si-8, no symmetry).
#   sbatch [--partition=gpu_a100] scripts/snellius/hartree_ncu.sbatch <abs build dir> <abs out dir> [case]
set -uo pipefail
build="$(realpath -m "$1")"; outdir="$(realpath -m "$2")"; case_name="${3:-si8}"
export SKK_GPU_BUILD="$build"
source scripts/snellius/env_gpu.sh
cd "$SKK_ROOT"
mkdir -p "$outdir"
"$SKK_PY" - "$case_name" "$outdir/case_$case_name.json" <<'PY'
import json, sys
sys.path.insert(0, "docs/design")
from bench_hartree_device import make_case
case = make_case(sys.argv[1])
case["config"]["hartree_backend"] = "device"
open(sys.argv[2], "w").write(json.dumps(case))
PY
nvidia-smi --query-gpu=name --format=csv,noheader
export SIESTA_KOKKOS_HARTREE_ADJ="${SIESTA_KOKKOS_HARTREE_ADJ:-global}"
rep="$outdir/ncu_${case_name}_$SLURM_JOB_ID"
ncu --kernel-name-base demangled --kernel-name regex:DvhPointFunctor --launch-count 1 \
    --set full --import-source yes -f -o "$rep" \
    "$SIESTA_KOKKOS_RUN" --run-scf "$outdir/case_$case_name.json" > "$rep.engine.json" 2> "$rep.engine.err"
echo "ncu exit $?"
ncu --import "$rep.ncu-rep" --page details > "$rep.details.txt"
ncu --import "$rep.ncu-rep" --page source --csv --print-source sass > "$rep.sass.csv" 2>/dev/null
head -c 400 "$rep.engine.err"
grep -E "Duration|Registers Per|Achieved Occupancy|Theoretical Occupancy|Local Memory|Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|L1/TEX Hit|L2 Hit|Warp Cycles Per Issued|Stall|Block Limit|Executed Ipc|FP64" "$rep.details.txt" | head -60
