Shared vs model-specific recovery of WHO resistance positions (lineage aware; recovered = rank <= 500; lineage rule = mean_rank; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 5 | 1 | 3 | 0 | 0 | 4 |
| Capreomycin | 5 | 1 | 5 | 11 | 12 | 29 |
| Ethambutol | 3 | 9 | 0 | 0 | 0 | 9 |
| Ethionamide | 5 | 0 | 15 | 54 | 124 | 193 |
| Isoniazid | 5 | 0 | 14 | 13 | 36 | 63 |
| Kanamycin | 5 | 2 | 1 | 0 | 0 | 3 |
| Moxifloxacin | 5 | 4 | 10 | 0 | 0 | 14 |
| Pyrazinamide | 5 | 17 | 207 | 17 | 2 | 243 |
| Rifampicin | 5 | 1 | 23 | 27 | 1 | 52 |
| Streptomycin | 5 | 0 | 48 | 28 | 45 | 121 |
| **Total** |  | 35 | 326 | 150 | 220 | 731 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | 0 |
| Capreomycin | 1 | 9 | 0 | 1 | 0 |
| Ethambutol | 0 | 0 | - | 0 | - |
| Ethionamide | 9 | 19 | 4 | 16 | 6 |
| Isoniazid | 5 | 1 | 0 | 7 | 0 |
| Kanamycin | 0 | 0 | 0 | 0 | 0 |
| Moxifloxacin | 0 | 0 | 0 | 0 | 0 |
| Pyrazinamide | 0 | 4 | 4 | 4 | 5 |
| Rifampicin | 0 | 25 | 0 | 1 | 1 |
| Streptomycin | 3 | 17 | 1 | 7 | 0 |
