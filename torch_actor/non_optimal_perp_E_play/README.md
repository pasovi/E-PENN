# `non_optimal_perp_E_play/` — the evader forced to move perpendicular to the line of sight (24 Nov 2026)

Same game constants, actor, truncated loss and protocol as the baselines, on T², with one change: the evader is not
free. At every time step its heading is perpendicular to the min-image line joining it to the pursuer. The pursuer
is unchanged: open loop, one linear head per initial condition (IC), loss L_P = T_soft + λ_nc S(t_max) t_max + λ_d ⟨S d⟩.
Three variants, each on the two benchmark bodies (D1: one tanh layer, lr 1e-2 / 1e-3; D4: four layers, lr 1e-3 / 1e-4),
each a 100-run grid (10 init seeds × 10 IC sets, 16 heads):

| variant | evader | who trains |
|---|---|---|
| `same` | u_E = +J r̂ for every head (J = rotation by +90°): all evaders circle the pursuer counter-clockwise | pursuer only, 14,000 × 3 Adam steps |
| `random` | u_E = sⱼ J r̂ with a frozen sign sⱼ = ±1 per head, drawn once (seed 20000 + IC seed) | pursuer only |
| `learned` | u_E = tanh(z_E · J r̂) J r̂, z_E(t) the output of the evader's own network: it chooses a signed amplitude along the perpendicular (tanh as on S¹; in d = 2 the perpendicular space is a line, so there is no direction to choose) | self-play, each body's benchmark protocol (3 P : 1 E; warm-up 1500 for D1, 0 for D4) |

## What the optimum is

The evader never moves radially, so the distance closes at v_P cos θ, θ the angle between the pursuer's heading and
the line of sight. The optimum is pure pursuit, with capture at T = (|Δ₀| − ε) / v_P for **every** IC on the torus
(at most 1.11, so nothing is uncapturable and the confusion matrix has no negatives). Meanwhile the line of sight
rotates at rate s v_E / d(t), so the open-loop pursuer has to output a logarithmic spiral,
φ(t) = φ₀ + s (v_E / v_P) ln( d₀ / (d₀ − v_P t) ), a turn of 83° to 130° before capture.

## Code

| | |
|---|---|
| `perp.py` | the sequential rollout (`rollout_perp`: the baseline's trapezoidal step, the evader's end-of-step heading taken at the Euler-predicted position; the pursuer's gradient flows through the evader's reaction), the analytic spiral and a closed-loop pure-pursuit reference, `train`, and the statistics before capture (`pr_inplay`, `evaluate`, `summarise`) |
| `run.py` | one grid: `--variant same|random|learned --body D1|D4` → `results/<variant>_<body>.npz` (parameters, ICs, senses, history) and `.json` (config, ensemble summary, per-run records) |
| `step_ratio.py` | the 3:1 against 1:1 comparison of the learned variant: `summary_step_ratio.md`, `.json`, `figs/learned_<body>_1to1_overview.pdf` |
| `make_figures.py` | `figs/<variant>_<body>_overview.pdf` (trajectories drawn on the flat torus, `torus_panel`; capture times coloured by class with a histogram of T_c / optimum and the count of each class, `capture_panel`), `figs/summary_pr.pdf`, `summary.md`, `summary.json`; also recomputes the two free-game baselines with the same before-capture definitions (`results/baseline_inplay.json`) |

```bash
python3 torch_actor/non_optimal_perp_E_play/run.py --variant same --body D1
```
```bash
python3 torch_actor/non_optimal_perp_E_play/make_figures.py
```

One grid takes 21 min (frozen sense) or 40 min (learned) on CPU float32; the loop over time steps makes the GPU useless
here. The rollout was checked against the analytic solution before training: fed the analytic spiral, it captures
every head at 1.005 × the analytic time with 64 steps and 1.000 × with 256. The rollout also runs in any dimension
(frozen sense by transporting the previous heading, or a learned direction inside the perpendicular hyperplane; checked
in d = 3 against pure pursuit), but training is wired for d = 2 only.

All participation ratios are taken **before capture**: head j counts for t ≤ T_c^j (the Gram PR over the time both
heads are in play, η over each head's own time, PR(H) over time points weighted by the heads still in play), the
definitions of the Δv sweeps on the `marisol` branch.

## Results (pursuer, medians over 100 runs)

| | free game D1 | free game D4 | same D1 | same D4 | random D1 | random D4 | learned D1 | learned D4 |
|---|---|---|---|---|---|---|---|---|
| heads captured | 90.7 % of capturable | 91.7 % of capturable | 99.1 % | 97.8 % | 99.6 % | 98.9 % | 99.5 % | 100 % |
| runs capturing every head | 48 | 49 | 87 | 72 | 94 | 85 | 94 | 100 |
| T_c / optimum, median [q1, q3] | 1.01 | 1.01 | 1.007 [1.003, 1.38] | 1.017 [1.005, 1.39] | 1.007 [1.003, 1.44] | 1.014 [1.005, 1.38] | 1.045 [1.03, 1.09] | 1.036 [1.02, 1.09] |
| heads on the optimum (T_c ≤ 1.05 ×) | | | 60 % | 58 % | 59 % | 61 % | 56 % | 65 % |
| late heads: T_c / optimum | | | 1.64 | 1.64 | 1.66 | 1.61 | 1.11 | 1.27 |
| late heads that catch the initially nearest image | | | 3 % | 9 % | 2 % | 6 % | 58 % | 31 % |
| turn before capture (analytic 114°) | 0° | 0° | 105° | 110° | 106° | 108° | 35° | 37° |
| Gram PR | 1.94 | 1.93 | 2.28 | 2.36 | 2.78 | 2.78 | 2.30 | 2.30 |
| constancy η | 1.00 | 1.00 | 0.77 | 0.76 | 0.76 | 0.77 | 0.90 | 0.92 |
| temporal PR of u | 1.31 | 1.05 | 4.27 | 4.23 | 4.42 | 4.19 | 3.99 | 3.37 |
| PR(H) uncentred | 4.35 | 1.00 | 4.84 | 2.56 | 5.13 | 2.64 | 4.09 | 2.00 |
| PR(H) centred | 7.34 | 1.22 | 5.78 | 3.34 | 6.18 | 3.33 | 5.18 | 3.17 |
| latent time variation (share of the second moment) | 59 % | 0 % | 72 % | 54 % | 72 % | 54 % | 65 % | 41 % |
| evader: mean \|amplitude\|, heads switching sense | | | 1, 0 % | 1, 0 % | 1, 0 % | 1, 0 % | 0.97, 92 % | 0.86, 82 % |

The full table with interquartile ranges is `summary.md`.

**1. The pursuer learns the spiral, open loop.** With a frozen sense it captures 98 to 99.6 % of all heads, the
fastest 60 % within 5 % of the pure-pursuit optimum, with headings that turn by 105° to 110° (114° analytic) and a
constancy of 0.77 (0.79 predicted from the analytic spiral).

**2. The deep body no longer collapses.** In the free game the D4 latent is one constant direction (uncentred PR(H)
1.00, time variation 0 %). Here it has PR(H) 2.6 uncentred, 3.3 centred, and 54 % of its second moment is time
variation. The collapse was a property of the constant-heading game, not of depth: when the strategy needs time
dependence, the four-layer body supplies it. The D1 latent is barely different from the free game (4.8 against 4.4),
so on D1 PR(H) still mostly measures the body; the D4 body is the one whose PR(H) tracks the task.

**3. D1 and D4 build the spiral differently.** At lr 1e-2 the one-layer latent is saturated square waves and the
heading is a staircase that approximates the spiral; the D4 latent and heading are smooth (`*_overview.pdf`, panels
b and e).

**4. The wrong-image basin is still there, and now costs time instead of the capture.** About 40 % of heads capture
late, at 1.6 × the optimum, and over 90 % of them catch a periodic image of the evader that was not the nearest at
t = 0 (image margin 0.33 against 0.50 for the on-optimum heads). Every image is capturable against this evader, so
the pursuer no longer fails, it takes a longer road. This is also why the Gram PR sits above the analytic prediction
for an all-optimal ensemble (2.28 against 1.99 for the same sense, 2.78 against 2.40 for random senses).

Panel (a) of every `*_overview.pdf` shows these heads on the periodic flat torus [0, 2)²: paths wrap at the edges, the
pursuer start is the one point drawn at the four corners, and the grey dashed cross is its cut locus (half a box away
along x or along y). A triangle (large on the evader, small on the pursuer) marks each moment at which the pursuer
image nearest to the evader changes; the evader's line of sight jumps there, so its perpendicular path has a kink
instead of continuing the spiral. On the same-sense grids the kink and the wrong image are the same heads: every head
caught through a non-nearest image has such a switch before capture, and 99.5 % of the heads with a switch are caught
through a non-nearest image (median evader turn 135° at the switch, against 7.5° per step otherwise). These three
numbers were computed once from the stored grids and are not written by `make_figures.py`.

**5. Same against random sense.** Nothing changes for the body (PR(H), time variation, η and capture are the same
within the interquartile ranges): the sign is absorbed by the linear head. Only the ensemble statistic moves, Gram
PR 2.28 → 2.78, as predicted in direction.

**6. The learned evader does not beat the open-loop pursuer.** Predicted beforehand: no stable solution, the pursuer
should miss whenever the evader switches sense. Observed: the pursuer captures 99.5 % (D1) and 100 % (D4) of heads at
1.04 × the optimum. The evader does switch (82 to 92 % of heads change sense before capture, typically several
times, at the highest frequencies its Fourier features allow), but an evader that keeps switching goes nowhere
sideways: its net rotation of the line of sight is 35° instead of 114°, the pursuer's heading is nearly straight
(η 0.90 to 0.92), and all the switching buys is 4 % in capture time. With 3 pursuer steps per evader step at ten
times the learning rate, the pursuer tracks every change. The learned evader is in this sense *weaker* than the
frozen one: it removes the long wrong-image detours (late heads at 1.1 to 1.3 × instead of 1.6 ×) because it
never commits to circling.

**7. Step ratio 1:1 (learned evader).** `run.py --variant learned --p-steps 1` repeats the learned variant with one
pursuer step per evader step, everything else unchanged (`step_ratio.py` → `summary_step_ratio.md`,
`figs/learned_<body>_1to1_overview.pdf`). The pursuer still wins: 98.1 % (D1) and 99.2 % (D4) of heads captured,
against 99.5 % and 100 %, at the same capture time (1.050 and 1.028 × the optimum, against 1.045 and 1.036). The
evader gains a little: runs capturing every head fall from 94 to 75 (D1) and from 100 to 88 (D4), it switches sense
in fewer heads (79 % and 69 %, against 92 % and 82 %) and so rotates the line of sight further (55° against 35°), and
the pursuer's heading curves more (η 0.82 and 0.87 against 0.90 and 0.92; Gram PR 2.58 and 2.46 against 2.30). The
body statistics (PR(H), time variation) are the same within the interquartile ranges. The capture fraction is flat
from iteration 1,000 to 14,000 in both runs. With 1:1 the pursuer takes 14,000 Adam steps instead of 42,000, so this
test does not separate the step ratio from the pursuer's total number of steps, and the learning rates are still 10:1.

## Caveats

- One protocol and one seed grid per case; for the learned variant the step ratio was varied once (finding 7), the
  learning-rate ratio (10:1) was not.
- The learned evader uses tanh, so it may also slow down (mean |amplitude| 0.97 on D1, 0.86 on D4): it is not a
  constant-speed evader. A straight-through sign would keep the speed at 1.
- 64 time steps of 0.0625 against capture times of 0.27 to 1.11: a head is in play for 5 to 18 steps. The reference
  capture time is the analytic one; the discretisation error of the rollout is 0.5 %.
- "Late" is T_c > 1.05 × optimum; the image caught is read off the lifted paths at capture.
- Not done: transfer learning onto these bodies and d ≥ 3 training. The feedback policies (point 3) are in [`feedback/`](feedback/README.md).
