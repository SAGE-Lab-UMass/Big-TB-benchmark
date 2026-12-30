Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 10; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 1 | 1 | 2 | 0 | 4 |
| Capreomycin | 3 | 2 | 1 | 0 | 26 | 29 |
| Ethambutol | 3 | 0 | 7 | 2 | 0 | 9 |
| Ethionamide | 4 | 0 | 1 | 5 | 187 | 193 |
| Isoniazid | 4 | 0 | 3 | 3 | 57 | 63 |
| Kanamycin | 4 | 1 | 2 | 0 | 0 | 3 |
| Levofloxacin | 4 | 1 | 2 | 3 | 8 | 14 |
| Moxifloxacin | 4 | 1 | 3 | 3 | 7 | 14 |
| Pyrazinamide | 4 | 0 | 3 | 23 | 217 | 243 |
| Rifampicin | 4 | 0 | 7 | 5 | 40 | 52 |
| Streptomycin | 4 | 1 | 4 | 3 | 113 | 121 |
| **Total** |  | 7 | 34 | 49 | 655 | 745 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 2 | 0 | 0 | 0 | - |
| Capreomycin | 0 | 0 | 0 | - | - |
| Ethambutol | 1 | 1 | 0 | - | - |
| Ethionamide | 3 | 1 | 1 | 0 | - |
| Isoniazid | 1 | 0 | 0 | 2 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 1 | 2 | 0 | 0 | - |
| Moxifloxacin | 1 | 2 | 0 | 0 | - |
| Pyrazinamide | 7 | 7 | 5 | 4 | - |
| Rifampicin | 1 | 1 | 3 | 0 | - |
| Streptomycin | 2 | 1 | 0 | 0 | - |
