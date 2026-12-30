#!/usr/bin/env bash
set -euo pipefail

MDCNN_INTERP="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MDCNN_INTERP
# New folder so the earlier mean-ranked run in random_split/output is not overwritten.
output_dir="$MDCNN_INTERP/random_split/output_max_shap"
mkdir -p "$output_dir"

sbatch --job-name=mdcnn-random-shap --account=pi_annagreen_umass_edu \
    --partition=cpu --cpus-per-task=20 --mem=96G --time=2-00:00:00 \
    --export=ALL --chdir="$output_dir" --output="$output_dir/slurm-%j.log" <<'SBATCH'
#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="" TF_ENABLE_ONEDNN_OPTS=0 MPLBACKEND=Agg
export TF_NUM_INTRAOP_THREADS="$SLURM_CPUS_PER_TASK" TF_NUM_INTEROP_THREADS=2
export PYTHONDONTWRITEBYTECODE=1

/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python -u - <<'PY'
import os
import sys
from pathlib import Path

import pandas as pd
from tensorflow.keras import backend as K  # Needed by the checkpoint's saved Lambda layer.

interpretability_dir = Path(os.environ["MDCNN_INTERP"])
sys.path.insert(0, str(interpretability_dir))
import run_interpret as mdcnn
from map_mar import compute_map_mar, create_mutations_column, save_map_mar_results

output_dir = Path.cwd()
config = mdcnn.load_config(interpretability_dir / "parameter_files/conv_conv_pool_filter12.txt")
config["output_path"] = str(output_dir)
summary = mdcnn.run_cnn_with_shap(config)

benchmark_dir = Path(config["saved_model_path"]).parents[2]
reference_table = benchmark_dir / "interpretability/output/combined_variants.csv"
variants = create_mutations_column(pd.read_csv(reference_table), config["has_neg_strand"])
columns = {name.lower(): name for name in variants.columns}

for drug, important, below in summary.itertuples(index=False, name=None):
    confidence = columns.get(f"{drug.lower()}_confidence")
    if confidence is None:
        print(f"MAP/MAR skipped for {drug} because the reference table has no column.")
        continue

    mask = variants[confidence].astype("string").str.strip().str.startswith(("1)", "2)"), na=False)
    truth = variants.loc[mask, ["variant", "WHO_mutation_feature"]].drop_duplicates()
    truth.columns = ["variants", "gapped_mutation_feature"]
    truth.to_csv(output_dir / f"true_causal_variants_{drug}.csv", index=False)
    # Rank by max |SHAP| (same as the other models), from the ranked_shap.csv written by the run.
    ranked_table = pd.read_csv(output_dir / "shap_values" / drug / "ranked_shap.csv")
    ranked = (ranked_table["gene"] + "_" + ranked_table["position"].astype(str)).tolist()
    scores = compute_map_mar(truth, str(reference_table.parent), ranked, drug)
    save_map_mar_results(*scores, output_dir / f"causal_variant_map_mar_{drug}.csv")
PY
SBATCH
