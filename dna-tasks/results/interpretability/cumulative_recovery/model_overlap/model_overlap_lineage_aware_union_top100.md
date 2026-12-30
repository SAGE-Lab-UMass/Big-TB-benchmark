Shared vs model-specific recovery of WHO resistance positions (lineage aware; recovered = rank <= 100; lineage rule = mean_rank; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 5 | 0 | 4 | 0 | 0 | 4 |
| Capreomycin | 5 | 0 | 3 | 2 | 24 | 29 |
| Ethambutol | 3 | 6 | 3 | 0 | 0 | 9 |
| Ethionamide | 5 | 0 | 0 | 12 | 181 | 193 |
| Isoniazid | 5 | 0 | 3 | 4 | 56 | 63 |
| Kanamycin | 5 | 0 | 3 | 0 | 0 | 3 |
| Moxifloxacin | 5 | 3 | 8 | 1 | 2 | 14 |
| Pyrazinamide | 5 | 0 | 46 | 41 | 156 | 243 |
| Rifampicin | 5 | 0 | 13 | 34 | 5 | 52 |
| Streptomycin | 5 | 0 | 9 | 20 | 92 | 121 |
| **Total** |  | 9 | 92 | 114 | 516 | 731 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | 0 |
| Capreomycin | 0 | 2 | 0 | 0 | 0 |
| Ethambutol | 0 | 0 | - | 0 | - |
| Ethionamide | 6 | 3 | 1 | 2 | 0 |
| Isoniazid | 1 | 0 | 1 | 2 | 0 |
| Kanamycin | 0 | 0 | 0 | 0 | 0 |
| Moxifloxacin | 0 | 1 | 0 | 0 | 0 |
| Pyrazinamide | 12 | 21 | 7 | 1 | 0 |
| Rifampicin | 0 | 34 | 0 | 0 | 0 |
| Streptomycin | 12 | 5 | 0 | 3 | 0 |
