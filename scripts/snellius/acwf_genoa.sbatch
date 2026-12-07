#!/bin/bash -l
#SBATCH --job-name=skk-acwf
#SBATCH --partition=genoa
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
# One ACWF equation of state (seven volumes) per job, written to its own JSON file:
#   sbatch -J acwf-tier2-Cu scripts/snellius/acwf_genoa.sbatch Cu-X/FCC tier2 tight
# Results: acwf_runs/<basis>_<grid>/<Element>-<structure>.json (merge with merge_acwf.py).
set -uo pipefail
cfg="$1"; basis="${2:-tier2}"; grid="${3:-tight}"
source scripts/snellius/env_genoa.sh
cd "$SKK_ROOT"
out="acwf_runs/${basis}_${grid}/${cfg//\//_}.json"
mkdir -p "$(dirname "$out")"
echo "host $(hostname)  cpus $SLURM_CPUS_PER_TASK  $cfg $basis $grid -> $out"
"$SKK_PY" -W ignore docs/design/bench_acwf.py --basis "$basis" --grid "$grid" --out "$out" "$cfg"
