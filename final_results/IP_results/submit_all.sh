#!/bin/bash
# Submit the SCD run: ks3 (Numerical1).
#   ./submit_all.sh             submit ks3 (also how a run that hit the 24 h limit is continued)
#   LINKS=3 ./submit_all.sh     three 24 h jobs, each starting when the one before it ends; a link that finds
#                               results/ks3.json exits at once
# Cells with results/<cell>.json are skipped.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results state
LINKS="${LINKS:-1}"
[ $# -gt 0 ] && CELLS=("$@") || CELLS=(ks3)
for c in "${CELLS[@]}"; do
    case "$c" in ks3) ;; *) echo "unknown cell $c (only ks3)"; exit 1 ;; esac
    if [ -f "results/$c.json" ]; then echo "$c: results/$c.json exists, skipping"; continue; fi
    dep=""
    for _ in $(seq "$LINKS"); do
        id=$(sbatch --parsable $dep -J "scd_$c" run_cell.sbatch "$c")
        echo "$c: job $id"
        dep="--dependency=afterany:$id"
    done
done
