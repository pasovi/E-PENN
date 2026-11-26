| | D1 body, D1 protocol (benchmark) | D4 body, D4 protocol (benchmark) | D1 body, D4 protocol | D4 body, D1 protocol | D1 body, latent frozen in time, D1 protocol |
|---|---|---|---|---|---|
| latent time variation (pursuer body) | 53.6 % | 1.8 % | 53.6 % | 1.8 % | 0.0 % |
| capturable heads on the right image at the end | 100.0 % | 93.6 % | 100.0 % | 98.9 % | 83.0 % |
| capturable heads captured | 100.0 % | 98.4 % | 100.0 % | 94.1 % | 50.0 % |
| uncapturable heads captured | 0.0 % | 27.4 % | 0.0 % | 4.1 % | 21.9 % |
| wrong at the start of self-play → right at the end | 100 % of 84 | 91 % of 74 | 100 % of 62 | 98 % of 117 | 79 % of 108 |
| right at the start of self-play → still right | 100 % | 96 % | 100 % | 100 % | 89 % |
| heads whose image no longer changes after iteration 3,500 / 10,500 | 98 % / 100 % | 74 % / 94 % | 96 % / 100 % | 76 % / 95 % | 88 % / 99 % |
| image changes in the last 500 iterations | 0 | 1 | 0 | 3 | 1 |
| turn of the pursuer's path (deg), wrong heads fixed at the next snapshot | 340 [208, 599] | 27 [13, 48] | 263 [128, 576] | 22 [9, 52] | 0 [0, 0] |
| turn (deg), wrong heads not fixed at the next snapshot | 366 [204, 665] | 23 [11, 44] | 702 [342, 1274] | 14 [5, 34] | 0 [0, 0] |
| heads stuck on a wrong image, uncaptured: n, range of m | 0 | 0 | 0 | 0 | 10, 1.17 to 1.68 |
| largest m of any head on a wrong image | – | 1.78 | – | 1.26 | 1.81 |
| right-image fraction for m < Δv t_max / m ≥ Δv t_max | – / 100 % | – / 94 % | – / 100 % | – / 99 % | – / 83 % |
| heads on a wrong image with m ≥ Δv t_max | 0 of 188 | 12 of 188 | 0 of 188 | 2 of 188 | 32 of 188 |
| heads on a wrong image: escaped / captured late (T_c / V*) | 0 / 0 | 0 / 12 (0.56) | 0 / 0 | 0 / 2 (0.50) | 10 / 22 (0.40) |
| all heads on a wrong image: share of the time in play pulling the right way, measured / t*/min(T_B, t_max) | – | 0.45 / 1.00 | – | 0.54 / 1.00 | 0.33 / 1.00 |
| stuck heads: share of the episode pulling the right way, measured / m/(2Δv t_max) | – | – | – | – | 0.27 / 1.00 |
