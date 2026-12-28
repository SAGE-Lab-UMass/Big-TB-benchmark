#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PYTHON="/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python"
if [[ ! -x "$DEFAULT_PYTHON" ]]; then
  DEFAULT_PYTHON="python"
fi
PYTHON="${PYTHON:-$DEFAULT_PYTHON}"
PARAM_FILE="${1:-$SCRIPT_DIR/parameter_files/lineage_aware_interpretability.yaml}"
RUNNER="$SCRIPT_DIR/run_interpret_lineage_aware.py"

if [[ ! -f "$PARAM_FILE" ]]; then
  echo "Missing parameter file: $PARAM_FILE" >&2
  exit 1
fi
if ! drug_list=$("$PYTHON" "$RUNNER" "$PARAM_FILE" --list-drugs); then
  exit 1
fi

mapfile -t DRUGS <<< "$drug_list"

failures=()
for drug in "${DRUGS[@]}"; do
  echo "=== $drug ==="
  if ! "$PYTHON" "$RUNNER" "$PARAM_FILE" --drug "$drug"; then
    failures+=("$drug")
  fi
done

if [[ ${#failures[@]} -gt 0 ]]; then
  echo "Failed drugs: ${failures[*]}" >&2
  exit 1
fi
echo "Completed ${#DRUGS[@]} drugs: ${DRUGS[*]}"
