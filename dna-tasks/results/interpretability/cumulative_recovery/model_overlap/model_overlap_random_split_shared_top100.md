Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 100; reference = WHO positions ranked by every model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 2 | 2 | 0 | 0 | 4 |
| Capreomycin | 3 | 3 | 0 | 1 | 1 | 5 |
| Ethambutol | 3 | 5 | 4 | 0 | 0 | 9 |
| Ethionamide | 4 | 0 | 7 | 33 | 76 | 116 |
| Isoniazid | 4 | 1 | 5 | 3 | 7 | 16 |
| Kanamycin | 4 | 3 | 0 | 0 | 0 | 3 |
| Levofloxacin | 4 | 3 | 4 | 1 | 0 | 8 |
| Moxifloxacin | 4 | 4 | 4 | 0 | 0 | 8 |
| Pyrazinamide | 4 | 2 | 59 | 54 | 59 | 174 |
| Rifampicin | 4 | 3 | 9 | 0 | 0 | 12 |
| Streptomycin | 4 | 2 | 13 | 16 | 7 | 38 |
| **Total** |  | 28 | 107 | 108 | 150 | 393 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | - |
| Capreomycin | 0 | 1 | 0 | - | - |
| Ethambutol | 0 | 0 | 0 | - | - |
| Ethionamide | 17 | 8 | 5 | 3 | - |
| Isoniazid | 2 | 1 | 0 | 0 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 1 | 0 | 0 | 0 | - |
| Moxifloxacin | 0 | 0 | 0 | 0 | - |
| Pyrazinamide | 17 | 13 | 11 | 13 | - |
| Rifampicin | 0 | 0 | 0 | 0 | - |
| Streptomycin | 8 | 3 | 1 | 4 | - |
