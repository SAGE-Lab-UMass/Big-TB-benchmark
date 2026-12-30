#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MDCNN_SHAP_PYTHON=/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python
export MDCNN_SHAP_RUNNER="$script_dir/run_interpret_lineage_aware.py"
export MDCNN_SHAP_CONFIG
MDCNN_SHAP_CONFIG="$(realpath -- "${1:-$script_dir/parameter_files/lineage_aware_interpretability.yaml}")"

settings="$("$MDCNN_SHAP_PYTHON" - "$MDCNN_SHAP_CONFIG" <<'PY'
from pathlib import Path
import sys
import yaml

path = Path(sys.argv[1])
with path.open() as handle:
    config = yaml.safe_load(handle)
lineages = list(map(str, config["heldout_lineages"]))
if not lineages or any(lineage not in ("1", "2", "3", "4") for lineage in lineages):
    raise ValueError("MD-CNN holdout lineages must be selected from 1, 2, 3, and 4")
if len(lineages) != len(set(lineages)):
    raise ValueError("Each holdout lineage can only be selected once")
print((path.parent / config["output_dir"]).resolve())
print(",".join(lineages))
PY
)"
mapfile -t settings <<< "$settings"
mkdir -p "${settings[0]}"
export MDCNN_SHAP_OUTPUT
MDCNN_SHAP_OUTPUT="$(mktemp -d "${settings[0]}/run_XXXXXXXX")"
chmod g+rx "$MDCNN_SHAP_OUTPUT"

export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export CUDA_VISIBLE_DEVICES="" TF_ENABLE_ONEDNN_OPTS=0 TF_NUM_INTEROP_THREADS=2
slurm_opts=(--parsable --export=ALL --account=pi_annagreen_umass_edu --partition=cpu
            --chdir="$MDCNN_SHAP_OUTPUT")

prepare_job="$(sbatch "${slurm_opts[@]}" --job-name=mdcnn-lineage-prep \
    --cpus-per-task=2 --mem=8G --time=02:00:00 \
    --output="$MDCNN_SHAP_OUTPUT/prep-%j.log" \
    --wrap='exec "$MDCNN_SHAP_PYTHON" -u "$MDCNN_SHAP_RUNNER" "$MDCNN_SHAP_CONFIG" --output-dir "$MDCNN_SHAP_OUTPUT" --prepare')"

shap_job="$(sbatch "${slurm_opts[@]}" --job-name=mdcnn-lineage-shap \
    --dependency="afterok:${prepare_job%%;*}" --array="${settings[1]}%2" \
    --cpus-per-task=16 --mem=40G --time=2-00:00:00 \
    --output="$MDCNN_SHAP_OUTPUT/shap-%A_%a.log" \
    --wrap='export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK"; exec "$MDCNN_SHAP_PYTHON" -u "$MDCNN_SHAP_RUNNER" "$MDCNN_SHAP_CONFIG" --output-dir "$MDCNN_SHAP_OUTPUT" --heldout-lineage "$SLURM_ARRAY_TASK_ID"')"

combine_job="$(sbatch "${slurm_opts[@]}" --job-name=mdcnn-lineage-combine \
    --dependency="afterok:${shap_job%%;*}" --cpus-per-task=1 --mem=4G --time=00:30:00 \
    --output="$MDCNN_SHAP_OUTPUT/combine-%j.log" \
    --wrap='exec "$MDCNN_SHAP_PYTHON" -u "$MDCNN_SHAP_RUNNER" "$MDCNN_SHAP_CONFIG" --output-dir "$MDCNN_SHAP_OUTPUT" --combine')"

printf 'Output directory %s\nPreparation job %s\nSHAP array %s\nCombine job %s\n' \
    "$MDCNN_SHAP_OUTPUT" "$prepare_job" "$shap_job" "$combine_job"
