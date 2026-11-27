# `feedback/` — the pursuer is told the direction of the evader's velocity (point 3, 24 Nov 2026)

Same game as [`../`](../README.md) (the evader forced perpendicular to the line of sight, on T², truncated loss,
100-run grids, D1 and D4 bodies), but the pursuer is no longer open loop: at every time step its heading may depend
on u_E(t), the evader's heading vector at that step. Three ways of feeding it in, against the three evaders
(`same` sense, frozen `random` sense, `learned`):

| policy | pursuer heading for head j | parameters |
|---|---|---|
| open (reference, `../`) | u = z / \|z\|, z = Wⱼ H(t) | body + heads |
| `skip` | u = z / \|z\|, z = Wⱼ H(t) + V u_E(t) | body + heads + one 2 × 2 matrix V per run (initialised 0) |
| `gain` | u = tanh(wⱼ · H(t)) · V u_E(t) / \|V u_E(t)\| | body + one scalar-gain head wⱼ per IC + V (initialised N(0, ½)) |
| `headless` | u = z / \|z\|, z = V u_E(t) | V only: no body, no heads |

In d = 2 the line of sight is r̂ = −s J u_E (s the evader's sense, J the rotation by +90°), so exact pure pursuit is
V = −J with gain s. `headless` can represent it only if every evader has the same sense, `gain` for any frozen sense
(the head stores the sign), `skip` only through its open-loop term.

**The gain head needs the tanh.** As first written, z = (wⱼ·H) V u_E with u = z / |z|, only the sign of the gain
survives the normalisation and the head has no gradient (the S¹ problem). With tanh the gain is a signed speed, so
this pursuer may move slower than v_P (it does not: median speed 1.00 v_P in every case).

## Code

| | |
|---|---|
| `feedback.py` | the policies, the step-by-step rollout of both players (`rollout_fb`; with the open policy it equals `../perp.rollout_perp` to machine zero), `train` |
| `run_feedback.py` | one grid: `--policy skip|gain|headless --variant same|random|learned --body D1|D4` → `results/<policy>_<variant>[_<body>].npz`, `_train.json` |
| `make_figures_feedback.py` | scoring (`results/<name>.json`), `figs/<name>_overview.pdf` (trajectories of run (init 0, IC 0) on the periodic flat torus, the `torus_panel` of `../make_figures.py`: paths wrap at the edges, ▲ marks a change of the nearest pursuer image; capture time against initial distance coloured by class, with a histogram of T_c / optimum and the number of heads on the optimum, late and not captured; the learned V with histograms of its rotation angle and conformality and the number of runs within 15° of ±J), `figs/summary_feedback.pdf`, `summary_feedback.md`, `.json` |

```bash
python3 torch_actor/non_optimal_perp_E_play/feedback/run_feedback.py --policy gain --variant random --body D4
```
```bash
python3 torch_actor/non_optimal_perp_E_play/feedback/make_figures_feedback.py
```

15 grids (skip and gain × 3 evaders × 2 bodies, headless × 3 evaders), 30 min each for the frozen senses and 55 min
for the learned evader on one CPU core. Checked before training: with V = −J and gain = sense the rollout captures
every head at 1.009 × the analytic pure-pursuit time. Protocol, seeds, senses and learning rates are those of `../run.py`.

## Results (medians over 100 runs; "on the optimum" = captured within 5 % of the pure-pursuit time)

| heads captured / on the optimum | open D1 | open D4 | skip D1 | skip D4 | gain D1 | gain D4 | headless |
|---|---|---|---|---|---|---|---|
| same sense | 99.1 / 60 % | 97.8 / 58 % | 100 / 69 % | 100 / 66 % | 98.2 / 87 % | 91.6 / 78 % | 96.3 / 91 % |
| random frozen sense | 99.6 / 59 % | 98.9 / 61 % | 99.9 / 61 % | 98.3 / 51 % | 97.4 / 83 % | 90.9 / 77 % | 48.1 / 38 % |
| learned evader | 99.5 / 56 % | 100 / 65 % | 100 / 57 % | 99.4 / 65 % | 94.5 / 24 % | 84.3 / 23 % | 9.0 / 0 % |

| | open D1 | open D4 | skip D1 | skip D4 | gain D1 | gain D4 | headless |
|---|---|---|---|---|---|---|---|
| **same sense** | | | | | | | |
| PR(H) uncentred / time variation | 4.84 / 72 % | 2.56 / 54 % | 4.44 / 68 % | 2.74 / 54 % | 3.08 / 61 % | **1.00 / 0 %** | no body |
| V within 15° of −J (or of +J) | | | 8 % | 27 % | 54 % (44 %) | 46 % (39 %) | 92 % |
| skip: captured with V = 0 / with Wⱼ H = 0 | | | 86 / 98 % | 71 / 100 % | | | |
| gain: sign of the gain = the sense | | | | | 99.1 % | 97.1 % | |
| **random frozen sense** | | | | | | | |
| PR(H) uncentred / time variation | 5.13 / 72 % | 2.64 / 54 % | 4.60 / 68 % | 2.66 / 53 % | 3.53 / 65 % | **1.00 / 0 %** | no body |
| V within 15° of −J (or of +J) | | | 0 % | 0 % | 55 % (41 %) | 44 % (38 %) | 31 % (39 %) |
| skip: captured with V = 0 / with Wⱼ H = 0 | | | 75 / 37 % | 63 / 32 % | | | |
| gain: sign of the gain = the sense | | | | | 99.3 % | 95.2 % | |
| **learned evader** | | | | | | | |
| T_c / optimum | 1.045 | 1.036 | 1.044 | 1.036 | 1.087 | 1.087 | 2.63 |
| PR(H) uncentred / time variation | 4.09 / 65 % | 2.00 / 41 % | 3.94 / 64 % | 2.02 / 40 % | 5.73 / 88 % | 2.27 / 89 % | no body |
| skip: captured with V = 0 / with Wⱼ H = 0 | | | 98 / 13 % | 99 / 27 % | | | |
| gain: heads whose gain changes sign before capture | | | | | 99.5 % | 96.5 % | |
| evader heads switching sense | 92 % | 82 % | 91 % | 82 % | 99 % | 97 % | 98 % |

Every number, with interquartile ranges, is in `summary_feedback.md`.

**1. With one sense, one matrix is the whole policy.** `headless` converges to V = −J in 92 % of runs and captures
91 % of heads on the optimum with a pursuit error of 0.5°: no body, no heads, and nothing to transfer to a new IC.
The other 8 % of runs are stuck at another orientation of V.

**2. With random senses the head has to store one bit, and the gain head does.** `headless` falls to 48 % (one
matrix cannot serve both signs). `gain` captures 97 % (D1), V converges to a ±90° rotation, and the sign of each
head's gain equals its evader's sense for 95 to 99 % of heads; the heads have rank 1.6 to 1.75 (they are ± one
vector).

**3. With feedback, the D4 latent collapses again.** Under the gain head with a frozen sense, the D4 body's
uncentred PR(H) is 1.00 and its time variation 0 %, against 2.6 and 54 % open loop. The time dependence the open-loop
pursuer had to compute is now supplied by the observation, so the body goes back to one constant direction. Together
with `../`, this pins down what PR(H) of the deep body measures: the time dependence the task leaves to the body.
(The D1 latent stays at PR(H) 3 with 61 % time variation: on D1 it measures the body.)

**4. Feedback removes most wrong-image detours.** Late captures fall from about 40 % open loop to 11 to 15 % (`gain`)
and 5 % (`headless`, same sense): the fed-back direction is always relative to the nearest image.

**5. The linear skip uses the feedback only when it is unambiguous.** Same sense: the feedback term alone captures
98 to 100 % and the full policy 100 % of heads (the only case with every head of every run captured). Random sense or
learned evader: V stays far from ±J, the feedback term is under 10 % of |z|², the policy is the open-loop one and
performs like it. An additive term cannot flip a sign.

**6. Against the learned evader, the instantaneous velocity direction is worse than nothing.** The open-loop pursuer
captures 99.5 to 100 %. `headless` captures 9 %: the evader switches sense in 98 % of heads, every switch flips V u_E
by 180°, and the pursuer runs away half of the time. `gain` captures 94 % (D1) and 84 % (D4), slower than open loop
(1.09 × the optimum against 1.04 ×, 24 % of heads on the optimum against 56 to 65 %): its heads have to learn the
evader's whole switching pattern in time (the gain changes sign before capture in 97 to 99 % of heads, and the latent
is 88 % time variation). `skip` learns to ignore the observation (feedback share 0 to 1 %). The velocity direction
fixes the line of sight only up to a sign, and a learned evader controls that sign.

**7. The gain head fails by runs, not by heads.** On D4 (lr 1e-3) about 15 % of runs end with V not a rotation and
lose many heads, which puts its capture rate (91 %) below the open-loop one; on D1 (lr 1e-2) it is rare.

## Caveats and what is next

- One protocol and seed grid per case; V's initialisation (0 for skip, random for gain and headless) was not varied.
- The observation is the evader's heading vector, with its amplitude for the learned evader (tanh, mean |amplitude|
  0.93 to 1).
- Not run: the integral feedback (z = Wⱼ H + V_q ∫u_E − V_p ∫u_P, which contains exact pure pursuit for any evader
  and any dimension with a constant head), the recurrent and sampled variants, and observation as an input to the body.
  Finding 6 is the argument for the integral variant: the sign that the instantaneous direction leaves open is fixed
  by the accumulated displacement.
