# `mechanisms/` — why the D1 body transfers better, and why the transfer fails near the cut locus

Two hypotheses about transfer learning (TL) of new heads on a frozen body, on T², tested on the two benchmarks
(`D1_grid1024_seed0`, `D4_grid1024_seed0`: 1,024 new heads on the 32 × 32 grid, head seed 0) by re-running them and
keeping the heads at about 50 moments of the training.

- **H4.** The D1 body transfers better than the D4 body because the frozen D4 latent is constant in time: a new head
  can only be a straight line, so a wrong choice of periodic image cannot be corrected by turning.
- **H5.** The transfer fails near the cut locus because the gradient is ambiguous there.

| | |
|---|---|
| `snapshots.py` | re-runs the two benchmarks and three controls, saving W_E, W_P at every snapshot to `snapshots/<case>.npz` (13 MB per case, not committed; about 40 s per case on MPS). The final states reproduce the stored results exactly (90.9 % / 0 % and 87.2 % / 16.2 %). |
| `heads.py` | per-head, per-snapshot quantities: capture, the image the pursuer goes for, constancy, total turn, and `forces` = −∂L_P/∂x_P(t), the pull of the loss on every point of the pursuer's path |
| `analyse.py` | `summary.md`, `summary.json`, `figs/H4_turning.pdf`, `figs/H5_gradient.pdf` |

```bash
python3 torch_actor/transfer_learning/mechanisms/snapshots.py
```
```bash
python3 torch_actor/transfer_learning/mechanisms/analyse.py
```

Definitions. A head is on the **right image** when the periodic image of the evader that its pursuer is closest to,
at the moment of closest approach, is the one that was nearest at t = 0. The **image margin** of an initial condition
is m = (distance to the second nearest image) − (distance to the nearest); m = 0 on the cut locus. All fractions are
over the 616 capturable heads unless said.

## The five cases

| | D1 body, D1 protocol (benchmark) | D4 body, D4 protocol (benchmark) | D1 body, D4 protocol | D4 body, D1 protocol | D1 body, latent frozen in time, D1 protocol |
|---|---|---|---|---|---|
| latent time variation (pursuer body) | 55.5 % | 0.1 % | 55.5 % | 0.1 % | 0.0 % |
| capturable heads on the right image at the end | 91.2 % | 73.9 % | 91.1 % | 73.4 % | 59.6 % |
| capturable heads captured | 90.9 % | 87.2 % | 91.1 % | 71.3 % | 49.4 % |
| uncapturable heads captured | 0.0 % | 16.2 % | 0.7 % | 2.5 % | 19.4 % |
| wrong at the start of self-play → right at the end | 87 % of 362 | 66 % of 406 | 86 % of 362 | 70 % of 443 | 51 % of 444 |
| image changes in the last 500 iterations | 2 | 24 | 1 | 37 | 3 |
| total turn of the pursuer's path when a head is corrected (deg) | 240 [142, 410] | 10 [5, 18] | 186 [101, 335] | 2 [1, 6] | 0 |
| largest m of a head that ends on a wrong image | 0.69 | 1.81 | 0.69 | 1.56 | 1.81 |

"D1 protocol" is pursuer warm-up 1,500 and lr 1e-2 / 1e-3; "D4 protocol" is no warm-up and lr 1e-3 / 1e-4. "Latent
frozen in time" replaces the D1 latent H(t) by its time average, so a head on it can only choose a constant heading.
The full table is `summary.md`.

## H4: supported, with one correction

1. **The body decides, not the protocol.** The D1 body ends with 91 % of heads on the right image under either
   protocol, the D4 body with 74 % under either.
2. **Time variation of the latent is the ingredient.** Freezing the D1 latent in time, with nothing else changed,
   takes the D1 body from 91 % to 60 %, below the D4 body. This is the direct test of the hypothesis.
3. **On D1 the correction happens through curved paths.** At the start of self-play only 41 % of D1 heads are on the
   right image; 87 % of the wrong ones are corrected. A head that is corrected has, at that moment, a pursuer path
   that turns by 240° in total (median); at the end all paths are straight again (median turn 1.3°). The curvature is
   used during the training and then discarded (`figs/H4_turning.pdf`, panels c and d).
4. **The correction: on D4 a wrong choice is slow to fix, not impossible to fix.** The D4 heads are straight lines at
   every moment (turn 10°), and 66 % of the initially wrong ones still end on the right image, by rotating the whole
   line. But this is slow and unfinished: 24 heads still change image in the last 500 iterations (2 on D1), and the
   right-image fraction is still rising at the end. With an exactly constant latent the heads do lock (3 changes in
   the last 500 iterations, at 60 %).

## H5: supported, and the mechanism can be written down

The loss measures the distance to the evader by the shortest way round the torus, at every instant. Take a pursuer
that goes for a wrong image, with the evader fleeing from it. The pursuer closes on the image it chases at Δv = 0.2,
and the right image recedes at Δv. So the right image is the nearest one, and the loss pulls towards it, only until

  t* = m / (2 Δv)

and after t* the loss pulls towards the wrong image. The right way gets the share t* / t_max = m / (2 Δv t_max) of
the episode. For m < Δv t_max = 0.8, more than half of the episode pulls the wrong way.

- For the 54 D1 heads that end on a wrong image, the measured share of the episode in which the right image is the
  nearest is 0.30, the formula gives 0.30, correlation 0.91 over heads (`figs/H5_gradient.pdf`, panels a to c).
- No D1 head with m > 0.69 ends on a wrong image (0 of 396, against 54 of 220 below), under either protocol
  (panels e and f). The predicted boundary is 0.8; 48 heads lie between 0.69 and 0.8 and all are right.
- Away from the cut locus a wrong-image chase is not stable: in the example of panel d (m = 1.17), 71 % of the
  episode pulls the right way at iteration 350, and the head is on the right image from iteration 750.
- Heads that can only be straight lines lose more: on the D4 body and on the frozen D1 latent, heads end on a wrong
  image up to m = 1.8 (panel e).

So "ambiguous gradient" has a precise meaning here: near the cut locus the loss of a wrong-image chase is dominated
by the wrong image, because the right one stops being the nearest early in the episode.

## Caveats

- One head seed, one IC grid, one trained body per depth (init 0 / IC 0).
- The t* formula describes the D1 heads. On the constant-heading bodies the stuck heads do not follow it
  (correlation 0.05 to 0.49): there the evader heads are not converged (16 to 19 % of uncapturable heads are
  captured), so "wrong image" also includes pursuers that respond correctly to an evader that does not flee.
- m < 0.8 is a counting argument (which image is nearest for more than half of the episode), not a stability
  proof; the observed boundary is between 0.69 and 0.8.
- The D4 benchmark is not converged at 14,000 iterations, so its final 74 % is a lower bound for a longer run.
- "Corrected heads are curved" is a statement about the moment of correction; uncorrected wrong heads of the same
  snapshots are also curved early in the training (77° on D1), so curvature is necessary for the fast correction
  seen on D1, not a predictor of which head gets corrected.
