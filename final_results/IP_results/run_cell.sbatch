#!/bin/bash
# The SCD run (ks3: run_scd_bootstrap.py, the cone distance) on one exclusive node: a dual-socket Intel Xeon Gold node of the day
# partition (Cascade Lake 6240 or Ice Lake 6342; the log and the record name which), limited to 24 cores and 96 GB.
# Usage (submit_all.sh does this):  sbatch -J scd_<cell> run_cell.sbatch <cell> [driver options, e.g. --tag=_x]
# A job that hits the 24 h limit is continued by submitting the same cell again (state/<cell>/ keeps what is done).
#SBATCH --partition=day
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --exclusive
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.log
set -uo pipefail
CELL="${1:?usage: sbatch run_cell.sbatch ks3 [driver options]}"
shift
cd "${SLURM_SUBMIT_DIR:?submit from final_results/IP_results/ (submit_all.sh does)}"

module load Gurobi/12.0.1-GCCcore-13.3.0
source /home/hc654/.venvs/rum_cgip/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK} NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK}
# Slurm variables inherited from an Open OnDemand shell break srun (its steps would start with an empty environment).
unset SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
export SLURM_EXPORT_ENV=ALL

echo "== $(date) host=$(hostname) job=${SLURM_JOB_ID} partition=${SLURM_JOB_PARTITION} cpus=${SLURM_CPUS_PER_TASK} CELL=$CELL $*"
echo "== $(lscpu | grep 'Model name' | sed 's/  */ /g')"
DRIVER=run_scd_bootstrap.py
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
     python -u "$DRIVER" "$CELL" --threads="$SLURM_CPUS_PER_TASK" "$@"
rc=$?
echo "== $(date) exit $rc"
exit $rc
