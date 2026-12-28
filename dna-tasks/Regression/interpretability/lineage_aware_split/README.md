# Lineage-aware logistic-regression interpretability

Each eligible holdout uses the `LogisticRegressionCV.model` saved by the
lineage-aware training run. The model, `test_predictions.csv`, and
`split_manifest.csv` must be available in the configured model directory.

From the repository root, submit all eligible drugs through Slurm:

```bash
dir=dna-tasks/Regression/interpretability/lineage_aware_split
sbatch --account=pi_annagreen_umass_edu --partition=cpu \
  --cpus-per-task=2 --mem=8G --time=02:00:00 \
  --wrap="bash '$dir/run_all_drugs.sh'"
```

To run one drug within a Slurm allocation:

```bash
/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python \
  "$dir/run_interpret_logreg_lineage_aware.py" \
  "$dir/parameter_files/logreg_iters1000.txt" --drug PYRAZINAMIDE
```

`run_all_drugs.sh` uses the project's `cnn` environment by default. Set
`PYTHON` to use another environment. Relative paths in the config resolve
from the config's directory.

The workflow reserves 10% of the deduplicated, drug-labeled pool using
phenotype stratification and seed 42, capped at 160. The remaining isolates
form a fixed explanation set for all lineages of that drug. Each background
comes from its model's training rows, excludes both matching explanation
IDs and matching genotype–phenotype pairs, and is capped at 160.

For each drug, the requested outputs are written below `outputs/map_mar/`:

- `map_mar_<DRUG>_by_lineage.csv`: one row per eligible lineage and k value.
- `map_mar_<DRUG>_mean.csv`: means across eligible lineages for every k value.

The metrics `P@k`, `R@k`, `MAP@k`, and `Hits@k` use the full ranking at
k = 1, 5, and 10 by default. Under `outputs/shap_values/<DRUG>/heldout_lineage_<N>/`:

- `ranked_shap.csv` stores every model feature ranked by maximum absolute SHAP
  across explained isolates, with columns `gene`, `position`, and `max_abs_shap`.
- `selected_features.csv` lists the top `top_n_positions` features, defaulting to 100.
- `shap_summary.png` plots the top ten maximum absolute scores.

Set `save_shap_values: true` to also save the per-isolate SHAP matrix.
