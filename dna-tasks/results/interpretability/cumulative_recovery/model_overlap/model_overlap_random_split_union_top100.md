Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 100; reference = WHO positions ranked by at least one model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 2 | 2 | 0 | 0 | 4 |
| Capreomycin | 3 | 3 | 0 | 2 | 24 | 29 |
| Ethambutol | 3 | 5 | 4 | 0 | 0 | 9 |
| Ethionamide | 4 | 0 | 8 | 38 | 147 | 193 |
| Isoniazid | 4 | 1 | 5 | 7 | 50 | 63 |
| Kanamycin | 4 | 3 | 0 | 0 | 0 | 3 |
| Levofloxacin | 4 | 3 | 6 | 1 | 4 | 14 |
| Moxifloxacin | 4 | 4 | 6 | 2 | 2 | 14 |
| Pyrazinamide | 4 | 2 | 62 | 71 | 108 | 243 |
| Rifampicin | 4 | 3 | 16 | 13 | 20 | 52 |
| Streptomycin | 4 | 2 | 18 | 25 | 76 | 121 |
| **Total** |  | 28 | 127 | 159 | 431 | 745 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | - |
| Capreomycin | 0 | 2 | 0 | - | - |
| Ethambutol | 0 | 0 | 0 | - | - |
| Ethionamide | 17 | 9 | 7 | 5 | - |
| Isoniazid | 2 | 1 | 1 | 3 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 1 | 0 | 0 | 0 | - |
| Moxifloxacin | 0 | 2 | 0 | 0 | - |
| Pyrazinamide | 17 | 17 | 19 | 18 | - |
| Rifampicin | 0 | 2 | 10 | 1 | - |
| Streptomycin | 8 | 5 | 3 | 9 | - |
