#!/usr/bin/env bash
# Random-split SD-CNN SHAP + MAP/MAR, one array task per drug (CPU only).
# Submit from the repo root:
#   mkdir -p logs && sbatch --array=0-10%6 dna-tasks/SD-CNN/interpretability/run_random_split_interpretability_array.sbatch
# Outputs: dna-tasks/SD-CNN/interpretability/random_split/output/<DRUG>/
#SBATCH --account=pi_annagreen_umass_edu
#SBATCH --partition=cpu
#SBATCH --job-name=sdcnn_random_shap
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=120G
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

REPO_DIR="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
INTERP_DIR="$REPO_DIR/dna-tasks/SD-CNN/interpretability"
PYTHON="${PYTHON:-/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python}"

PARAM_FILES=(
  AMI_ccp_epoch_80 CAP_ccp_epoch_120 EMB_ccp_epoch_80 ETA_ccp_epoch_100
  INH_ccp_epoch_100 KAN_ccp_epoch_100 LEVO_ccp_epoch_120 MOXI_ccp_epoch_60
  PZA_ccp_epoch_200 RIF_ccp_epoch_60 SM_ccp_epoch_140
)
TASK="${SLURM_ARRAY_TASK_ID:?submit with --array}"
if (( TASK < 0 || TASK >= ${#PARAM_FILES[@]} )); then
  echo "Array index $TASK out of range 0-$(( ${#PARAM_FILES[@]} - 1 ))" >&2; exit 1
fi
PARAM_FILE="$INTERP_DIR/parameter_files/${PARAM_FILES[$TASK]}.txt"
[[ -x "$PYTHON" ]] || { echo "Python not executable: $PYTHON" >&2; exit 1; }
[[ -f "$PARAM_FILE" ]] || { echo "Missing parameter file: $PARAM_FILE" >&2; exit 1; }

export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=1
export TF_ENABLE_ONEDNN_OPTS=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-20}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-20}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-20}"
export TF_NUM_INTEROP_THREADS=2
export PYTHONUNBUFFERED=1

echo "[info] host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-local} task=$TASK"
module list 2>&1 || true
echo "[info] python=$PYTHON ($("$PYTHON" --version 2>&1))"
echo "[info] parameter_file=$PARAM_FILE"

cd "$INTERP_DIR"
"$PYTHON" run_interpret.py "$PARAM_FILE"
