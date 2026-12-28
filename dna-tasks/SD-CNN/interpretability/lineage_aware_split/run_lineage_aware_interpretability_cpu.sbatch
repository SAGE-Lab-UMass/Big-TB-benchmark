#!/usr/bin/env bash
#SBATCH --account=pi_annagreen_umass_edu
#SBATCH --partition=cpu
#SBATCH --job-name=sdcnn_lineage_interp_cpu
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=120G
#SBATCH --output=sdcnn-lineage-shap-%j.out
#SBATCH --error=sdcnn-lineage-shap-%j.err

set -euo pipefail

REPO_DIR="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
SCRIPT_DIR="$REPO_DIR/dna-tasks/SD-CNN/interpretability/lineage_aware_split"
PARAM_FILE="${1:-$SCRIPT_DIR/parameter_files/lineage_aware_interpretability.yaml}"
PYTHON="${PYTHON:-/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python}"

if [[ ! -x "${PYTHON}" ]]; then
    echo "Python executable not found or not executable: ${PYTHON}" >&2
    exit 1
fi
if [[ ! -f "${PARAM_FILE}" ]]; then
    echo "Parameter file not found: ${PARAM_FILE}" >&2
    exit 1
fi

# Keep TensorFlow and BLAS on the allocated CPU cores; do not initialize CUDA.
export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL="1"
export TF_ENABLE_ONEDNN_OPTS="0"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-20}"
export TF_NUM_INTRAOP_THREADS="${SLURM_CPUS_PER_TASK:-20}"
export TF_NUM_INTEROP_THREADS="2"
export PYTHONUNBUFFERED="1"

echo "[info] host=$(hostname)"
echo "[info] job_id=${SLURM_JOB_ID:-local}"
echo "[info] python=${PYTHON}"
echo "[info] parameter_file=${PARAM_FILE}"
echo "[info] cpu_only=1"

if [[ -n "${2:-}" ]]; then
    "$PYTHON" "$SCRIPT_DIR/run_interpret_lineage_aware.py" "$PARAM_FILE" --drug "$2"
else
    "$SCRIPT_DIR/run_all_drugs.sh" "$PARAM_FILE"
fi
