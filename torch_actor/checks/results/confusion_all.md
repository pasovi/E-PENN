# Confusion matrices: every stored case

Positive = capture. Truth: capturable iff |Δ0| ≤ R = 0.88. Outcome: captured iff the trained pursuer reaches distance ≤ ε of the trained evader. TP capturable and captured, FN capturable and escaped, FP uncapturable and captured, TN uncapturable and escaped. Computed from the stored records by `checks/confusion.py`; no training or new rollouts.

| case | heads | TP | FN | FP | TN | recall TP/(TP+FN) [95 % CI] | specificity TN/(TN+FP) [95 % CI] | precision | accuracy | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MH D1, 100 runs × 16 heads (`r1_trunc`) | 1600 | 744 | 76 | 0 | 780 | 90.7 % [88.6, 92.5] | 100.0 % [99.5, 100.0] | 100.0 % | 95.2 % | 0.951 | 0.909 |
| MH D1, run init 0 / IC 0 (the body used for TL) | 16 | 4 | 0 | 0 | 12 | 100.0 % [51.0, 100.0] | 100.0 % [75.7, 100.0] | 100.0 % | 100.0 % | 1.000 | 1.000 |
| TL D1, 32 × 32 grid, 1,024 new heads | 1024 | 560 | 56 | 0 | 408 | 90.9 % [88.4, 92.9] | 100.0 % [99.1, 100.0] | 100.0 % | 94.5 % | 0.952 | 0.894 |
| TL D1, 10 × 10 grid, 100 new heads | 100 | 55 | 5 | 0 | 40 | 91.7 % [81.9, 96.4] | 100.0 % [91.2, 100.0] | 100.0 % | 95.0 % | 0.957 | 0.903 |
| MH D1 on S¹ | 16 | 14 | 0 | 0 | 2 | 100.0 % [78.5, 100.0] | 100.0 % [34.2, 100.0] | 100.0 % | 100.0 % | 1.000 | 1.000 |
| TL D1 on S¹ | 100 | 67 | 21 | 0 | 12 | 76.1 % [66.3, 83.8] | 100.0 % [75.7, 100.0] | 100.0 % | 79.0 % | 0.865 | 0.526 |
| MH D1 on S¹, no warm-up | 16 | 14 | 0 | 0 | 2 | 100.0 % [78.5, 100.0] | 100.0 % [34.2, 100.0] | 100.0 % | 100.0 % | 1.000 | 1.000 |
| TL D1 on S¹, no warm-up | 100 | 70 | 18 | 0 | 12 | 79.5 % [70.0, 86.7] | 100.0 % [75.7, 100.0] | 100.0 % | 82.0 % | 0.886 | 0.564 |
| MH D1 on T³ | 64 | 19 | 0 | 0 | 45 | 100.0 % [83.2, 100.0] | 100.0 % [92.1, 100.0] | 100.0 % | 100.0 % | 1.000 | 1.000 |
| TL D1 on T³ | 1000 | 350 | 10 | 0 | 640 | 97.2 % [95.0, 98.5] | 100.0 % [99.4, 100.0] | 100.0 % | 99.0 % | 0.986 | 0.978 |
| MH D1 on T⁴ | 96 | 15 | 0 | 0 | 81 | 100.0 % [79.6, 100.0] | 100.0 % [95.5, 100.0] | 100.0 % | 100.0 % | 1.000 | 1.000 |
| TL D1 on T⁴ | 1000 | 176 | 3 | 0 | 821 | 98.3 % [95.2, 99.4] | 100.0 % [99.5, 100.0] | 100.0 % | 99.7 % | 0.992 | 0.990 |
| TL D1 control, ICs uniform in the capturable shell, S¹, 3 seeds pooled | 1500 | 840 | 660 | 0 | 0 | 56.0 % [53.5, 58.5] | – | 100.0 % | 56.0 % | 0.718 | – |
| TL D1 control, ICs uniform in the capturable shell, T², 3 seeds pooled | 1500 | 1318 | 182 | 0 | 0 | 87.9 % [86.1, 89.4] | – | 100.0 % | 87.9 % | 0.935 | – |
| TL D1 control, ICs uniform in the capturable shell, T³, 3 seeds pooled | 1500 | 1404 | 96 | 0 | 0 | 93.6 % [92.2, 94.7] | – | 100.0 % | 93.6 % | 0.967 | – |
| TL D1 control, ICs uniform in the capturable shell, T⁴, 3 seeds pooled | 1500 | 1449 | 51 | 0 | 0 | 96.6 % [95.6, 97.4] | – | 100.0 % | 96.6 % | 0.983 | – |
| reference: MH D4, 100 runs × 16 heads (`baseline_D4`) | 1600 | 752 | 68 | 0 | 780 | 91.7 % [89.6, 93.4] | 100.0 % [99.5, 100.0] | 100.0 % | 95.8 % | 0.957 | 0.918 |
| reference: TL on the D4 body, D4 learning rates | 1024 | 537 | 79 | 66 | 342 | 87.2 % [84.3, 89.6] | 83.8 % [79.9, 87.1] | 89.1 % | 85.8 % | 0.881 | 0.706 |
| reference: TL on the D4 body, draft learning rates | 1024 | 463 | 153 | 14 | 394 | 75.2 % [71.6, 78.4] | 96.6 % [94.3, 97.9] | 97.1 % | 83.7 % | 0.847 | 0.704 |
