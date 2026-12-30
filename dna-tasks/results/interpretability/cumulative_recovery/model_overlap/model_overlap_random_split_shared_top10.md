Shared vs model-specific recovery of WHO resistance positions (random split; recovered = rank <= 10; reference = WHO positions ranked by every model)

| Drug | Models compared | Found by all models | Found by 2 to (all-1) models | Found by exactly 1 model | Found by no model | Total reference positions |
|---|---|---|---|---|---|---|
| Amikacin | 4 | 1 | 1 | 2 | 0 | 4 |
| Capreomycin | 3 | 2 | 1 | 0 | 2 | 5 |
| Ethambutol | 3 | 0 | 7 | 2 | 0 | 9 |
| Ethionamide | 4 | 0 | 1 | 5 | 110 | 116 |
| Isoniazid | 4 | 0 | 3 | 1 | 12 | 16 |
| Kanamycin | 4 | 1 | 2 | 0 | 0 | 3 |
| Levofloxacin | 4 | 1 | 2 | 2 | 3 | 8 |
| Moxifloxacin | 4 | 1 | 3 | 2 | 2 | 8 |
| Pyrazinamide | 4 | 0 | 3 | 21 | 150 | 174 |
| Rifampicin | 4 | 0 | 7 | 2 | 3 | 12 |
| Streptomycin | 4 | 1 | 3 | 3 | 31 | 38 |
| **Total** |  | 7 | 33 | 40 | 313 | 393 |

Positions found by exactly one model, by model:

| Drug | LogReg | SD-CNN | Evo2-token | Evo2-PCA10 | Evo2-finetuned |
|---|---|---|---|---|---|
| Amikacin | 2 | 0 | 0 | 0 | - |
| Capreomycin | 0 | 0 | 0 | - | - |
| Ethambutol | 1 | 1 | 0 | - | - |
| Ethionamide | 3 | 1 | 1 | 0 | - |
| Isoniazid | 1 | 0 | 0 | 0 | - |
| Kanamycin | 0 | 0 | 0 | 0 | - |
| Levofloxacin | 1 | 1 | 0 | 0 | - |
| Moxifloxacin | 1 | 1 | 0 | 0 | - |
| Pyrazinamide | 7 | 6 | 4 | 4 | - |
| Rifampicin | 1 | 1 | 0 | 0 | - |
| Streptomycin | 2 | 1 | 0 | 0 | - |
