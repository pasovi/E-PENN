# Confusion matrices of the D1 pipeline on S¹, T³, T⁴ and of the control TL

Positive = capture. Truth: capturable iff |Δ0| ≤ R = 0.88. Outcome: captured iff the trained pursuer reaches distance ≤ ε of the trained evader. TP capturable and captured, FN capturable and escaped, FP uncapturable and captured, TN uncapturable and escaped. Computed from the stored records by `checks/confusion.py`; no training or new rollouts.
The control samples capturable ICs only, so it has no negatives (specificity undefined).

| case | heads | TP | FN | FP | TN | recall TP/(TP+FN) [95 % CI] | specificity TN/(TN+FP) [95 % CI] | precision | accuracy | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|---|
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
