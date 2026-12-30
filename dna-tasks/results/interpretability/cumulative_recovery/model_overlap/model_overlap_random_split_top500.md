Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 500; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 2 | 2 | 0 | 0 | 4 |
| Capreomycin | 3 | 3 | 1 | 10 | 15 | 29 |
| Ethambutol | 3 | 8 | 1 | 0 | 0 | 9 |
| Ethionamide | 4 | 0 | 55 | 72 | 66 | 193 |
| Isoniazid | 4 | 2 | 14 | 18 | 29 | 63 |
| Kanamycin | 4 | 3 | 0 | 0 | 0 | 3 |
| Levofloxacin | 4 | 6 | 6 | 0 | 2 | 14 |
| Moxifloxacin | 4 | 5 | 8 | 1 | 0 | 14 |
| Pyrazinamide | 4 | 41 | 161 | 30 | 11 | 243 |
| Rifampicin | 4 | 8 | 19 | 22 | 3 | 52 |
| Streptomycin | 4 | 11 | 54 | 29 | 27 | 121 |
| **Total** |  | 89 | 321 | 182 | 153 | 745 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | - |
| Capreomycin | 1 | 9 | 0 | - | - |
| Ethambutol | 0 | 0 | 0 | - | - |
| Ethionamide | 32 | 14 | 17 | 9 | - |
| Isoniazid | 4 | 1 | 4 | 9 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 0 | 0 | 0 | 0 | - |
| Moxifloxacin | 0 | 0 | 0 | 1 | - |
| Pyrazinamide | 3 | 15 | 8 | 4 | - |
| Rifampicin | 0 | 0 | 21 | 1 | - |
| Streptomycin | 0 | 11 | 10 | 8 | - |
