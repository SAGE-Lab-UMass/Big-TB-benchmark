Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 50; reference = WHO positions ranked by every model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 1 | 3 | 0 | 0 | 4 |
| Capreomycin | 3 | 3 | 0 | 1 | 1 | 5 |
| Ethambutol | 3 | 3 | 6 | 0 | 0 | 9 |
| Ethionamide | 4 | 0 | 3 | 18 | 95 | 116 |
| Isoniazid | 4 | 1 | 2 | 2 | 11 | 16 |
| Kanamycin | 4 | 2 | 1 | 0 | 0 | 3 |
| Levofloxacin | 4 | 2 | 4 | 2 | 0 | 8 |
| Moxifloxacin | 4 | 3 | 3 | 2 | 0 | 8 |
| Pyrazinamide | 4 | 0 | 26 | 53 | 95 | 174 |
| Rifampicin | 4 | 0 | 11 | 1 | 0 | 12 |
| Streptomycin | 4 | 2 | 7 | 15 | 14 | 38 |
| **Total** |  | 17 | 66 | 94 | 216 | 393 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 0 | 0 | 0 | 0 | - |
| Capreomycin | 0 | 1 | 0 | - | - |
| Ethambutol | 0 | 0 | 0 | - | - |
| Ethionamide | 11 | 5 | 2 | 0 | - |
| Isoniazid | 1 | 1 | 0 | 0 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 2 | 0 | 0 | 0 | - |
| Moxifloxacin | 2 | 0 | 0 | 0 | - |
| Pyrazinamide | 18 | 11 | 12 | 12 | - |
| Rifampicin | 1 | 0 | 0 | 0 | - |
| Streptomycin | 10 | 1 | 2 | 2 | - |
