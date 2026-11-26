| | D1 body, D1 protocol (benchmark) | D4 body, D4 protocol (benchmark) | D1 body, D4 protocol | D4 body, D1 protocol | D1 body, latent frozen in time, D1 protocol |
|---|---|---|---|---|---|
| latent time variation (pursuer body) | 55.5 % | 0.1 % | 55.5 % | 0.1 % | 0.0 % |
| capturable heads on the right image at the end | 91.2 % | 73.9 % | 91.1 % | 73.4 % | 59.6 % |
| capturable heads captured | 90.9 % | 87.2 % | 91.1 % | 71.3 % | 49.4 % |
| uncapturable heads captured | 0.0 % | 16.2 % | 0.7 % | 2.5 % | 19.4 % |
| wrong at the start of self-play → right at the end | 87 % of 362 | 66 % of 406 | 86 % of 362 | 70 % of 443 | 51 % of 444 |
| right at the start of self-play → still right | 97 % | 89 % | 98 % | 83 % | 82 % |
| heads whose image no longer changes after iteration 3,500 / 10,500 | 94 % / 99 % | 55 % / 83 % | 84 % / 100 % | 47 % / 77 % | 82 % / 97 % |
| image changes in the last 500 iterations | 2 | 24 | 1 | 37 | 3 |
| turn of the pursuer's path (deg), wrong heads fixed at the next snapshot | 240 [142, 410] | 10 [5, 18] | 186 [101, 335] | 2 [1, 6] | 0 [0, 0] |
| turn (deg), wrong heads not fixed at the next snapshot | 77 [39, 205] | 8 [5, 16] | 260 [72, 714] | 3 [1, 7] | 0 [0, 0] |
| heads stuck on a wrong image, uncaptured: n, range of m | 54, 0.31 to 0.69 | 55, 0.31 to 0.89 | 55, 0.31 to 0.69 | 102, 0.31 to 1.21 | 134, 0.31 to 1.38 |
| largest m of any head on a wrong image | 0.69 | 1.81 | 0.69 | 1.56 | 1.81 |
| right-image fraction for m < Δv t_max / m ≥ Δv t_max | 80 % / 100 % | 61 % / 84 % | 79 % / 100 % | 54 % / 89 % | 40 % / 75 % |
| heads on a wrong image with m ≥ Δv t_max | 0 of 348 | 56 of 348 | 0 of 348 | 40 of 348 | 88 of 348 |
| heads on a wrong image: escaped / captured late (T_c / V*) | 54 / 0 | 55 / 106 (0.54) | 55 / 0 | 102 / 62 (0.57) | 134 / 115 (0.45) |
| all heads on a wrong image: share of the time in play pulling the right way, measured / t*/min(T_B, t_max) | 0.30 / 0.30 (r = 0.71) | 0.29 / 0.98 (r = 0.06) | 0.29 / 0.27 (r = 0.99) | 0.28 / 0.56 (r = -0.19) | 0.28 / 0.66 (r = -0.02) |
| stuck heads: share of the episode pulling the right way, measured / m/(2Δv t_max) | 0.30 / 0.30 (r = 0.91) | 0.29 / 0.27 (r = 0.50) | 0.29 / 0.27 (r = 0.99) | 0.28 / 0.33 (r = 0.09) | 0.28 / 0.38 (r = 0.05) |
