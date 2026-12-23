# Validation results

166 automated tests passed. Browser upload, manual correction, deterministic recheck, audit history and desktop/mobile checks passed.

These are development samples: 11 input cases from 7 designs. Counts reflect implemented rules, not a measured compliance accuracy. Timings are single runs and exclude PDF export.

| Input | PASS | FLAG | REVIEW | Nutrient rows | Analysis seconds |
|---|---:|---:|---:|---:|---:|
| A_biscuit | 14 | 0 | 0 | 10 | 0.126 |
| A_biscuit_img | 12 | 0 | 2 | 10 | 4.394 |
| B_juice | 14 | 0 | 1 | 10 | 0.016 |
| B_juice_img | 12 | 0 | 2 | 10 | 3.598 |
| C_dark | 14 | 0 | 0 | 10 | 0.016 |
| C_dark_img | 12 | 0 | 1 | 10 | 4.043 |
| D_missing | 9 | 0 | 5 | 10 | 8.808 |
| D_missing_img | 9 | 0 | 5 | 10 | 16.848 |
| powerfuel | 12 | 1 | 3 | 10 | 0.022 |
| noice | 14 | 0 | 1 | 10 | 11.641 |
| puffs | 8 | 0 | 6 | 12 | 36.289 |

Protein Puffs still needs review for ingredients, cholesterol applicability, batch number, price, fat arithmetic and ingredient/allergen consistency. Reading 12 nutrient rows does not mean the package passes every check.
