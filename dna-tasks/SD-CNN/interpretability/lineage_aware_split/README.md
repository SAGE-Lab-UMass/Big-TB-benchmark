# Lineage-aware SD-CNN interpretability

This directory runs lineage-aware SD-CNN SHAP and MAP/MAR evaluation. For
each drug it evaluates every lineage marked `feasible=true` in
`all_drugs_split_counts.csv`, using that lineage's finalized
`saved_model/sd-cnn_model_lineage_holdout.h5` model (the same model used to
create `test_predictions.csv`). Stale models left under ineligible lineage
directories are ignored.

For isoniazid, both `INH` and `ISONIAZID` training-output folders are checked;
the folder with the newest finalized lineage model is selected. With the current
outputs this is `INH`.

From the repository root, check the configured data, model and manifest paths:

```bash
dir=dna-tasks/SD-CNN/interpretability/lineage_aware_split
python_bin=/work/pi_annagreen_umass_edu/saishradha/miniconda3/envs/cnn/bin/python
"$python_bin" "$dir/run_interpret_lineage_aware.py" \
  "$dir/parameter_files/lineage_aware_interpretability.yaml" --check-inputs
```

Use Slurm to run all eligible drugs or specify one drug:

```bash
sbatch "$dir/run_lineage_aware_interpretability_cpu.sbatch"
sbatch "$dir/run_lineage_aware_interpretability_cpu.sbatch" \
  "$dir/parameter_files/lineage_aware_interpretability.yaml" PYRAZINAMIDE
```

Set `PYTHON=/path/to/python` to use a different environment. Relative paths in
the SHAP YAML are resolved from that file's directory. The Unity defaults use
the existing model and benchmark data paths. The input configuration reuses
the checked-in SD-CNN parameter files, with a `RIF_ccp_100` override for
rifampicin to match its original lineage runs.

The runner first checks for the split manifest beside each saved model. When
that file is missing, it looks for the same drug/lineage path under
`split_manifest_dir`. The Unity fallback directory holds the original manifests
recovered from commit `c080e37`. Keep these manifests with the corresponding
saved models if using a different data location.

Run the Python entry point with `--drug DRUG --force` within a Slurm allocation
to recompute a drug's SHAP rankings when its cache already matches.

For each drug the requested files are written below `outputs/map_mar/`:

- `map_mar_<DRUG>_by_lineage.csv`: one row for every eligible lineage and k.
- `map_mar_<DRUG>_mean.csv`: mean recovery metrics across eligible lineages for each k.

The runner evaluates `P@k`, `R@k`, `MAP@k`, and `Hits@k` at k = 1, 5, and 10
using the prefixes of the full maximum-score ranking. Each directory under
`outputs/shap_values/<DRUG>/heldout_lineage_<N>/` contains:

- `ranked_shap.csv`: every unpadded model position ranked by its maximum
  absolute SHAP score across explained isolates, after collapsing the base
  channels. The columns are `gene`, zero-based `position`, and `max_abs_shap`.
- `selected_features.csv`: the top `top_n_positions` positions from that ranking.
- `shap_summary.png`: a plot of the top ten maximum absolute SHAP scores.

The full ranking uses no importance-fraction cutoff. The runner recomputes
older caches that lack `ranked_shap.csv`.

The runner sets aside a phenotype-stratified 10% of the deduplicated labelled
pool per drug, capped at 160. The remaining rows are the fixed explainer cohort
for every eligible lineage. Each lineage background comes from that model's
training rows in `split_manifest.csv`, deduplicated by genotype and phenotype
and disjoint from the explainer by both row ID and genotype/phenotype signature.
The lineage background is also capped at 160.

Drug-level `explainer_samples.csv` and `sample_selection_summary.csv` files,
plus per-lineage `background_samples.csv` files, record the exact selections.
