Shared vs model-specific recovery of WHO resistance positions (lineage aware; recovered = rank <= 50; lineage rule = mean_rank; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 5 | 0 | 4 | 0 | 0 | 4 |
| Capreomycin | 5 | 0 | 3 | 1 | 25 | 29 |
| Ethambutol | 3 | 5 | 4 | 0 | 0 | 9 |
| Ethionamide | 5 | 0 | 0 | 6 | 187 | 193 |
| Isoniazid | 5 | 0 | 3 | 2 | 58 | 63 |
| Kanamycin | 5 | 0 | 3 | 0 | 0 | 3 |
| Moxifloxacin | 5 | 1 | 5 | 3 | 5 | 14 |
| Pyrazinamide | 5 | 0 | 5 | 31 | 207 | 243 |
| Rifampicin | 5 | 0 | 12 | 7 | 33 | 52 |
| Streptomycin | 5 | 0 | 6 | 18 | 97 | 121 |
| **Total** |  | 6 | 45 | 68 | 612 | 731 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | 0 |
| Capreomycin | 0 | 1 | 0 | 0 | 0 |
| Ethambutol | 0 | 0 | - | 0 | - |
| Ethionamide | 4 | 1 | 0 | 1 | 0 |
| Isoniazid | 1 | 0 | 1 | 0 | 0 |
| Kanamycin | 0 | 0 | 0 | 0 | 0 |
| Moxifloxacin | 2 | 1 | 0 | 0 | 0 |
| Pyrazinamide | 22 | 7 | 0 | 2 | 0 |
| Rifampicin | 0 | 7 | 0 | 0 | 0 |
| Streptomycin | 9 | 5 | 0 | 4 | 0 |
