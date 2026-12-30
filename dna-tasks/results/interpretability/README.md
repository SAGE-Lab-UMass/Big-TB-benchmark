# DNA-task interpretability results

Per-model SHAP rankings, MAP/MAR and WHO-recovery analyses, unified across models and splits.
Models: `logreg`, `sdcnn`, `mdcnn`, `evo2_token`, `evo2_pca` (PCA-10), `evo2_finetuned`.
Splits: `random_split`, `lineage_aware` (one held-out lineage per run).

## This folder: one file per model x split

| Files | Contents |
|---|---|
| `ranked_shap_<model>_<split>.csv` | Every ranked position, best first. Columns: `drug[, heldout_lineage], rank, gene, position, feature, max_abs_shap`. Score = max \|SHAP\| over explained isolates; `rank` is row order (ties get the average rank downstream). |
| `map_mar_<model>_<split>.csv` | P@k, R@k, MAP@k, Hits@k at k = 1, 5, 10 per drug (lineage-aware: per held-out lineage, plus `_mean`). `mdcnn` also has MAR@k. |
| `relevant_features_<model>_<split>.csv` | WHO resistance positions used as ground truth (`drug, WHO_R_gene_positions`, e.g. `rrs_1658`). |

Committed here: `logreg` (both splits), `sdcnn` random split, all `map_mar` and `relevant_features`.
Not in this PR (too large): the Evo2 and `sdcnn` lineage-aware `ranked_shap` files.
`mdcnn` has MAP/MAR and relevant features for the random split only; its ranked files are pending a rerun.

## `cumulative_recovery/`

Cumulative recovery of WHO resistance positions: at rank r, the % of reference WHO positions whose rank is <= r.
Positions are ranked by max \|SHAP\|; ties share the average rank. Lineage-aware values are means over held-out lineages.

| Folder | Contents |
|---|---|
| `random_split/`, `lineage_aware/` | One overlaid-models curve per drug (`cumulative_recovery_<DRUG>.png`), a grid of all drugs, `cumulative_recovery_steps.csv` (curve data) and `coverage.csv` (ranked / WHO / evaluable counts). Denominator = WHO positions the model actually ranks ("evaluable"). |
| `last_reference_rank/` | Rank at which the last reference WHO position is found, per drug, best to worst model (`.md` for reading, `.csv` for data). Plain files use one shared reference (positions every model ranks); `_own_positions` files score each model on the positions it ranks, annotated `(k/N ranked)` when partial. |
| `model_overlap/` | Shared vs model-specific recovery: WHO positions found by all models / 2 to n-1 / exactly 1 / none, within the top K (10, 50, 100, 500). Default reference = positions ranked by at least one model (`_union_`); `_shared_` and `_all_who_` variants too. `who_position_ranks_<split>.csv` has per-position ranks for every model. |

## Reading the results

- **Denominators differ.** `logreg` uses a reduced feature set (e.g. RIFAMPICIN: 12 of 52 WHO positions ranked), so it looks strong on evaluable-denominator curves and weak against all WHO positions. Check `coverage.csv`.
- **`_own_positions` favours models that rank fewer positions**; read it together with `k/N`.
- **KANAMYCIN:** the SD-CNN ranking contains `rrs` but no `eis`, so 5 of 8 WHO positions are unranked by every model. Possibly a locus-config issue; not yet verified.
- **Coverage gaps:** Evo2 token lineage-aware lacks ETHAMBUTOL; Evo2 PCA random split lacks CAPREOMYCIN and ETHAMBUTOL; Evo2 finetuned exists for lineage-aware only.
- **MD-CNN feature names** use operon alignment coordinates (`rpoBC_1477`, `rrs-rrl_1530`), not the `gene_position` names of the other models, so its positions cannot be compared directly yet.
- Curves ending in long tie blocks of zero SHAP show jumps.
