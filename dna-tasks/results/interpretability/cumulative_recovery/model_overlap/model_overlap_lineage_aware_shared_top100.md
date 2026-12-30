Shared vs model-specific recovery of WHO resistance positions (lineage aware; recovered = rank <= 100; lineage rule = mean_rank; reference = WHO positions ranked by every model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 5 | 0 | 4 | 0 | 0 | 4 |
| Capreomycin | 5 | 0 | 3 | 0 | 0 | 3 |
| Ethambutol | 3 | 6 | 3 | 0 | 0 | 9 |
| Ethionamide | 5 | 0 | 0 | 11 | 105 | 116 |
| Isoniazid | 5 | 0 | 3 | 1 | 12 | 16 |
| Kanamycin | 5 | 0 | 3 | 0 | 0 | 3 |
| Moxifloxacin | 5 | 3 | 5 | 0 | 0 | 8 |
| Pyrazinamide | 5 | 0 | 46 | 35 | 93 | 174 |
| Rifampicin | 5 | 0 | 12 | 0 | 0 | 12 |
| Streptomycin | 5 | 0 | 9 | 14 | 15 | 38 |
| **Total** |  | 9 | 88 | 61 | 225 | 383 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | 0 |
| Capreomycin | 0 | 0 | 0 | 0 | 0 |
| Ethambutol | 0 | 0 | - | 0 | - |
| Ethionamide | 6 | 3 | 1 | 1 | 0 |
| Isoniazid | 1 | 0 | 0 | 0 | 0 |
| Kanamycin | 0 | 0 | 0 | 0 | 0 |
| Moxifloxacin | 0 | 0 | 0 | 0 | 0 |
| Pyrazinamide | 12 | 17 | 5 | 1 | 0 |
| Rifampicin | 0 | 0 | 0 | 0 | 0 |
| Streptomycin | 12 | 0 | 0 | 2 | 0 |
