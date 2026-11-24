# Confusion matrix of the MH benchmark (truncated loss, one-layer body, `r1_trunc`)

Positive = capture. Truth: capturable iff |Δ0| ≤ R = 0.88. Outcome: captured iff the trained pursuer reaches distance ≤ ε of the trained evader. TP capturable and captured, FN capturable and escaped, FP uncapturable and captured, TN uncapturable and escaped. Computed from the stored records by `checks/confusion.py`; no training or new rollouts.

| case | heads | TP | FN | FP | TN | recall TP/(TP+FN) [95 % CI] | specificity TN/(TN+FP) [95 % CI] | precision | accuracy | F1 | MCC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MH D1, 100 runs × 16 heads (`r1_trunc`) | 1600 | 744 | 76 | 0 | 780 | 90.7 % [88.6, 92.5] | 100.0 % [99.5, 100.0] | 100.0 % | 95.2 % | 0.951 | 0.909 |
| MH D1, run init 0 / IC 0 (the body used for TL) | 16 | 4 | 0 | 0 | 12 | 100.0 % [51.0, 100.0] | 100.0 % [75.7, 100.0] | 100.0 % | 100.0 % | 1.000 | 1.000 |

Per run: 48 of 100 runs have no error; 52 have at least one FN and 0 at least one FP (48 runs with 0 FN, 33 runs with 1 FN, 14 runs with 2 FN, 5 runs with 3 FN).
Image margin m = d₁ − d₀ of the capturable training ICs, median [q1, q3]: FN [0.447, 0.333, 0.494], TP [0.718, 0.622, 0.947].
