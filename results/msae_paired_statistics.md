# MSAE versus neighbor-median repair: paired statistics

McNemar tests compare masr_msae and repair_all on identical samples at severity 2. P-values are Holm-adjusted across 12 stage-wise tests. Wilson intervals are 95% intervals for MSAE stage OA.

| Dataset | Stage | Median-only correct | MSAE-only correct | dOA (pp) | Holm p | MSAE 95% Wilson OA (%) |
|---|---|---:|---:|---:|---:|---:|
| Indian Pines | clean | 0 | 0 | 0.00 | 1 | 58.46-61.00 |
| Indian Pines | gaussian | 0 | 0 | 0.00 | 1 | 53.16-55.74 |
| Indian Pines | stripe | 0 | 0 | 0.00 | 1 | 54.63-57.20 |
| Indian Pines | dead | 137 | 470 | 5.82 | 1.36e-42 | 56.56-59.12 |
| Indian Pines | mixed | 115 | 88 | -0.47 | 0.61 | 49.46-52.06 |
| Indian Pines | clean (return) | 0 | 0 | 0.00 | 1 | 58.46-61.00 |
| Salinas | clean | 0 | 0 | 0.00 | 1 | 87.31-88.48 |
| Salinas | gaussian | 1 | 2 | 0.01 | 1 | 19.05-20.47 |
| Salinas | stripe | 0 | 1 | 0.01 | 1 | 50.61-52.39 |
| Salinas | dead | 698 | 5938 | 43.67 | 0 | 76.65-78.15 |
| Salinas | mixed | 270 | 175 | -0.79 | 7.75e-05 | 16.90-18.27 |
| Salinas | clean (return) | 0 | 0 | 0.00 | 1 | 87.31-88.48 |
