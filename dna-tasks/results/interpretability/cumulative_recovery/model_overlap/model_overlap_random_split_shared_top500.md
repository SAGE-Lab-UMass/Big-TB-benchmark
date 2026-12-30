Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 500; reference = WHO positions ranked by every model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 2 | 2 | 0 | 0 | 4 |
| Capreomycin | 3 | 3 | 1 | 1 | 0 | 5 |
| Ethambutol | 3 | 8 | 1 | 0 | 0 | 9 |
| Ethionamide | 4 | 0 | 46 | 52 | 18 | 116 |
| Isoniazid | 4 | 2 | 10 | 4 | 0 | 16 |
| Kanamycin | 4 | 3 | 0 | 0 | 0 | 3 |
| Levofloxacin | 4 | 6 | 2 | 0 | 0 | 8 |
| Moxifloxacin | 4 | 5 | 3 | 0 | 0 | 8 |
| Pyrazinamide | 4 | 41 | 121 | 11 | 1 | 174 |
| Rifampicin | 4 | 8 | 4 | 0 | 0 | 12 |
| Streptomycin | 4 | 11 | 27 | 0 | 0 | 38 |
| **Total** |  | 89 | 217 | 68 | 19 | 393 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | - |
| Capreomycin | 1 | 0 | 0 | - | - |
| Ethambutol | 0 | 0 | 0 | - | - |
| Ethionamide | 32 | 10 | 6 | 4 | - |
| Isoniazid | 4 | 0 | 0 | 0 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 0 | 0 | 0 | 0 | - |
| Moxifloxacin | 0 | 0 | 0 | 0 | - |
| Pyrazinamide | 3 | 8 | 0 | 0 | - |
| Rifampicin | 0 | 0 | 0 | 0 | - |
| Streptomycin | 0 | 0 | 0 | 0 | - |
