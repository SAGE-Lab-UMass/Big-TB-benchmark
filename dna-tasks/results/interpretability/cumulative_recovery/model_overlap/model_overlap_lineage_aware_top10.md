Shared vs model-specific recovery of WHO resistance positions (lineage aware; recovered = rank <= 10; lineage rule = mean_rank; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 5 | 0 | 2 | 2 | 0 | 4 |
| Capreomycin | 5 | 0 | 2 | 1 | 26 | 29 |
| Ethambutol | 3 | 0 | 5 | 4 | 0 | 9 |
| Ethionamide | 5 | 0 | 0 | 0 | 193 | 193 |
| Isoniazid | 5 | 0 | 2 | 2 | 59 | 63 |
| Kanamycin | 5 | 0 | 2 | 1 | 0 | 3 |
| Moxifloxacin | 5 | 0 | 2 | 3 | 9 | 14 |
| Pyrazinamide | 5 | 0 | 0 | 2 | 241 | 243 |
| Rifampicin | 5 | 0 | 5 | 5 | 42 | 52 |
| Streptomycin | 5 | 0 | 4 | 1 | 116 | 121 |
| **Total** |  | 0 | 24 | 21 | 686 | 731 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 2 | 0 | 0 | 0 | 0 |
| Capreomycin | 1 | 0 | 0 | 0 | 0 |
| Ethambutol | 3 | 1 | - | 0 | - |
| Ethionamide | 0 | 0 | 0 | 0 | 0 |
| Isoniazid | 1 | 1 | 0 | 0 | 0 |
| Kanamycin | 1 | 0 | 0 | 0 | 0 |
| Moxifloxacin | 3 | 0 | 0 | 0 | 0 |
| Pyrazinamide | 2 | 0 | 0 | 0 | 0 |
| Rifampicin | 0 | 5 | 0 | 0 | 0 |
| Streptomycin | 1 | 0 | 0 | 0 | 0 |
