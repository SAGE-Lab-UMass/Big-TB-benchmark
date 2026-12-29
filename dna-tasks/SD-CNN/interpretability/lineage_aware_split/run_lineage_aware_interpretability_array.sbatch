#!/usr/bin/env bash
# Lineage-aware SD-CNN SHAP + MAP/MAR, one array task per eligible drug (CPU only).
# Submit from the repo root:
#   mkdir -p logs && sbatch --array=0-9%6 dna-tasks/SD-CNN/interpretability/lineage_aware_split/run_lineage_aware_interpretability_array.sbatch
# Optional args: $1 = parameter YAML.
# Outputs: dna-tasks/SD-CNN/interpretability/lineage_aware_split/outputs/
#SBATCH --account=pi_annagreen_umass_edu
#SBATCH --partition=cpu
#SBATCH --job-name=sdcnn_lineage_shap
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=120G
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

REPO_DIR="$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)"
SCRIPT_DIR="$REPO_DIR/dna-tasks/SD-CNN/interpretability/lineage_aware_split"
PARAM_FILE="${1:-$SCRIPT_DIR/parameter_files/lineage_aware_interpretability.yaml}"
PYTHON="${PYTHON:-/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python}"

# Drugs with at least one feasible held-out lineage (LEVOFLOXACIN has none).
DRUGS=(AMIKACIN CAPREOMYCIN ETHAMBUTOL ETHIONAMIDE ISONIAZID KANAMYCIN
       MOXIFLOXACIN PYRAZINAMIDE RIFAMPICIN STREPTOMYCIN)
TASK="${SLURM_ARRAY_TASK_ID:?submit with --array}"
if (( TASK < 0 || TASK >= ${#DRUGS[@]} )); then
  echo "Array index $TASK out of range 0-$(( ${#DRUGS[@]} - 1 ))" >&2; exit 1
fi
DRUG="${DRUGS[$TASK]}"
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

echo "[info] host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-local} task=$TASK drug=$DRUG"
module list 2>&1 || true
echo "[info] python=$PYTHON ($("$PYTHON" --version 2>&1))"
echo "[info] parameter_file=$PARAM_FILE"

"$PYTHON" "$SCRIPT_DIR/run_interpret_lineage_aware.py" "$PARAM_FILE" --drug "$DRUG"
