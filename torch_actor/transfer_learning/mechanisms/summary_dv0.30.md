| | D1 body, D1 protocol (benchmark) | D4 body, D4 protocol (benchmark) | D1 body, D4 protocol | D4 body, D1 protocol | D1 body, latent frozen in time, D1 protocol |
|---|---|---|---|---|---|
| latent time variation (pursuer body) | 46.6 % | 0.4 % | 46.6 % | 0.4 % | -0.0 % |
| capturable heads on the right image at the end | 65.7 % | 60.8 % | 69.8 % | 59.3 % | 42.6 % |
| capturable heads captured | 78.2 % | 83.8 % | 82.9 % | 70.9 % | 55.5 % |
| uncapturable heads captured | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 25.0 % |
| wrong at the start of self-play → right at the end | 56 % of 662 | 50 % of 721 | 58 % of 672 | 55 % of 755 | 36 % of 810 |
| right at the start of self-play → still right | 84 % | 89 % | 95 % | 72 % | 72 % |
| heads whose image no longer changes after iteration 3,500 / 10,500 | 85 % / 98 % | 63 % / 88 % | 82 % / 99 % | 53 % / 83 % | 80 % / 96 % |
| image changes in the last 500 iterations | 4 | 21 | 0 | 34 | 5 |
| turn of the pursuer's path (deg), wrong heads fixed at the next snapshot | 180 [121, 271] | 12 [7, 22] | 160 [85, 305] | 4 [2, 10] | 0 [0, 0] |
| turn (deg), wrong heads not fixed at the next snapshot | 22 [3, 93] | 8 [4, 17] | 85 [10, 341] | 3 [1, 7] | 0 [0, 0] |
| heads stuck on a wrong image, uncaptured: n, range of m | 214, 0.05 to 1.19 | 144, 0.05 to 1.19 | 170, 0.05 to 1.19 | 255, 0.05 to 1.56 | 337, 0.05 to 1.24 |
| largest m of any head on a wrong image | 1.31 | 1.68 | 1.19 | 1.81 | 1.68 |
| right-image fraction for m < Δv t_max / m ≥ Δv t_max | 60 % / 99 % | 57 % / 85 % | 65 % / 100 % | 53 % / 97 % | 37 % / 77 % |
| heads on a wrong image with m ≥ Δv t_max | 1 of 144 | 22 of 144 | 0 of 144 | 5 of 144 | 33 of 144 |
| heads on a wrong image: escaped / captured late (T_c / V*) | 214 / 129 (1.21) | 144 / 248 (1.07) | 170 / 132 (1.20) | 255 / 152 (1.16) | 337 / 237 (0.68) |
| all heads on a wrong image: share of the time in play pulling the right way, measured / t*/min(T_B, t_max) | 0.19 / 0.15 (r = 0.92) | 0.20 / 0.22 (r = 0.53) | 0.18 / 0.15 (r = 0.97) | 0.20 / 0.19 (r = 0.40) | 0.25 / 0.36 (r = 0.17) |
| stuck heads: share of the episode pulling the right way, measured / m/(2Δv t_max) | 0.25 / 0.21 (r = 0.82) | 0.24 / 0.22 (r = 0.82) | 0.28 / 0.23 (r = 0.94) | 0.24 / 0.20 (r = 0.63) | 0.26 / 0.18 (r = 0.57) |
