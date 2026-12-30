Shared vs model-specific recovery of WHO resistance positions (lineage aware; recovered = rank <= 500; lineage rule = mean_rank; reference = WHO positions ranked by every model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 5 | 1 | 3 | 0 | 0 | 4 |
| Capreomycin | 5 | 1 | 2 | 0 | 0 | 3 |
| Ethambutol | 3 | 9 | 0 | 0 | 0 | 9 |
| Ethionamide | 5 | 0 | 13 | 43 | 60 | 116 |
| Isoniazid | 5 | 0 | 11 | 5 | 0 | 16 |
| Kanamycin | 5 | 2 | 1 | 0 | 0 | 3 |
| Moxifloxacin | 5 | 4 | 4 | 0 | 0 | 8 |
| Pyrazinamide | 5 | 17 | 156 | 1 | 0 | 174 |
| Rifampicin | 5 | 1 | 11 | 0 | 0 | 12 |
| Streptomycin | 5 | 0 | 35 | 3 | 0 | 38 |
| **Total** |  | 35 | 236 | 52 | 60 | 383 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | 0 |
| Capreomycin | 0 | 0 | 0 | 0 | 0 |
| Ethambutol | 0 | 0 | - | 0 | - |
| Ethionamide | 9 | 19 | 2 | 12 | 1 |
| Isoniazid | 5 | 0 | 0 | 0 | 0 |
| Kanamycin | 0 | 0 | 0 | 0 | 0 |
| Moxifloxacin | 0 | 0 | 0 | 0 | 0 |
| Pyrazinamide | 0 | 0 | 0 | 0 | 1 |
| Rifampicin | 0 | 0 | 0 | 0 | 0 |
| Streptomycin | 3 | 0 | 0 | 0 | 0 |
