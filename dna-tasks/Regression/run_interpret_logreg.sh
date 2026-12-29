#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
parameter_file="${1:-$script_dir/interpretability/parameter_files/logreg_iters1000.txt}"
exec "${PYTHON:-python}" "$script_dir/interpretability/run_interpret_logreg.py" "$parameter_file"
