# Confusion matrices of the TL benchmark (new heads on the frozen one-layer truncated baseline)

Positive = capture. Truth: capturable iff |Δ0| ≤ R = 0.88. Outcome: captured iff the trained pursuer reaches distance ≤ ε of the trained evader. TP capturable and captured, FN capturable and escaped, FP uncapturable and captured, TN uncapturable and escaped. Computed from the stored records by `checks/confusion.py`; no training or new rollouts.

| case | heads | TP | FN | FP | TN | recall TP/(TP+FN) [95 % CI] | specificity TN/(TN+FP) [95 % CI] | precision | accuracy | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TL D1, 32 × 32 grid, 1,024 new heads | 1024 | 560 | 56 | 0 | 408 | 90.9 % [88.4, 92.9] | 100.0 % [99.1, 100.0] | 100.0 % | 94.5 % | 0.952 | 0.894 |
| TL D1, 10 × 10 grid, 100 new heads | 100 | 55 | 5 | 0 | 40 | 91.7 % [81.9, 96.4] | 100.0 % [91.2, 100.0] | 100.0 % | 95.0 % | 0.957 | 0.903 |
