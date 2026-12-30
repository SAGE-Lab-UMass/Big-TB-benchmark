Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 50; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 1 | 3 | 0 | 0 | 4 |
| Capreomycin | 3 | 3 | 0 | 1 | 25 | 29 |
| Ethambutol | 3 | 3 | 6 | 0 | 0 | 9 |
| Ethionamide | 4 | 0 | 3 | 21 | 169 | 193 |
| Isoniazid | 4 | 1 | 2 | 4 | 56 | 63 |
| Kanamycin | 4 | 2 | 1 | 0 | 0 | 3 |
| Levofloxacin | 4 | 2 | 5 | 3 | 4 | 14 |
| Moxifloxacin | 4 | 3 | 3 | 4 | 4 | 14 |
| Pyrazinamide | 4 | 0 | 26 | 61 | 156 | 243 |
| Rifampicin | 4 | 0 | 14 | 11 | 27 | 52 |
| Streptomycin | 4 | 2 | 8 | 21 | 90 | 121 |
| **Total** |  | 17 | 71 | 126 | 531 | 745 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | - |
| Capreomycin | 0 | 1 | 0 | - | - |
| Ethambutol | 0 | 0 | 0 | - | - |
| Ethionamide | 11 | 5 | 3 | 2 | - |
| Isoniazid | 1 | 1 | 0 | 2 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 2 | 1 | 0 | 0 | - |
| Moxifloxacin | 2 | 2 | 0 | 0 | - |
| Pyrazinamide | 18 | 13 | 15 | 15 | - |
| Rifampicin | 1 | 4 | 6 | 0 | - |
| Streptomycin | 10 | 3 | 4 | 4 | - |
