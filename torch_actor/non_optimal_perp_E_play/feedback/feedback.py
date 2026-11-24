"""Feedback policies for the pursuer: it is told the direction of the evader's velocity at every time step.

The evader is the perpendicular evader of ../perp.py (frozen same sense, frozen random sense, or learned).  The
pursuer's heading for head j is

  open      u_P = z / |z|,  z_j(t) = W_j H(t)              the open-loop actor of ../ (kept as the identity check)
  skip      u_P = z / |z|,  z_j(t) = W_j H(t) + V u_E^j(t) linear skip: open-loop plan + a feedback gain V (2 x 2, shared
                                                           by all heads of a run, initialised at 0)
  gain      u_P = tanh( w_j . H(t) ) V u_E^j / |V u_E^j|   gain head: the head is a scalar signed gain on the fed-back
                                                           direction (w_j = the first row of the usual head; V initialised
                                                           N(0, 1/2)).  The tanh is needed: with u = z / |z| only the SIGN of
                                                           the gain would survive and the head would have no gradient (the
                                                           S^1 problem); the price is that the pursuer may move slower than v_P
  headless  u_P = z / |z|,  z(t) = V u_E(t)                pure feedback: no body, no heads, one matrix per run

u_E^j(t) is the evader's heading vector at the same time step (the unit perpendicular for the frozen senses; with
its signed amplitude for the learned evader).  In d = 2 the line of sight is r_hat = -s J u_E, so the exact
pure-pursuit policy is V = -J with gain s_j: `headless` can represent it only when every head has the same sense,
`gain` for any frozen sense (the head stores the sign), `skip` only through its open-loop term.

Because the pursuer now reacts to the evader, both players are integrated step by step with the same Heun
(trapezoidal predictor-corrector) step: headings at the start of the step from the current positions; the pursuer's
end-of-step heading from the Euler-predicted positions; the pursuer's trapezoidal step; the evader's end-of-step heading
from its Euler-predicted position and the pursuer's new one; the evader's trapezoidal step.  With the `open` policy
this is exactly ../perp.rollout_perp.
In the evader's training step (learned evader) the pursuer's parameters are constants but its reaction to u_E is
kept in the graph: the evader optimises against the pursuer's feedback policy.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PERP = os.path.dirname(HERE)
sys.path.insert(0, PERP)
import perp as pp  # noqa: E402
pt = pp.pt

POLICIES = ("open", "skip", "gain", "headless")


def body(p: dict, phi: torch.Tensor) -> torch.Tensor:
    """H (R, T, n_b): the body of pe_torch.forward_dirs."""
    H = torch.tanh(torch.einsum("td,rbd->rtb", phi, p["B"]) + p["b"][:, None, :])
    for l in pt.extra_layers(p):
        H = torch.tanh(torch.einsum("rtb,rcb->rtc", H, p[f"B{l}"]) + p[f"b{l}"][:, None, :])
    return H


def init_pursuer(policy: str, pP_np: dict, init_seed: int) -> dict:
    """Pursuer parameters of one run for a policy, from the baseline's initial state (same streams)."""
    rng = np.random.default_rng(30000 + init_seed)
    p = dict(pP_np)
    if policy == "skip":
        p["V"] = np.zeros((2, 2))
    elif policy == "gain":
        p["w"] = p.pop("W")[:, 0, :]
        p["V"] = rng.standard_normal((2, 2)) * np.sqrt(0.5)
    elif policy == "headless":
        p = {"V": rng.standard_normal((2, 2)) * np.sqrt(0.5)}
    return p


def plan(policy: str, pP: dict, phi: torch.Tensor, detach: bool = False):
    """Open-loop quantities of the policy, computed once per rollout: (ol (R, n_h, T, 2) or None,
    g (R, n_h, T, 1) or None, V (R, 2, 2) or None)."""
    ol = g = V = None
    if policy in ("open", "skip"):
        ol = torch.einsum("rjab,rtb->rjta", pP["W"], body(pP, phi))
    if policy == "gain":
        g = torch.einsum("rjb,rtb->rjt", pP["w"], body(pP, phi))[..., None]
    if policy != "open":
        V = pP["V"]
    if detach:
        ol, g, V = (None if x is None else x.detach() for x in (ol, g, V))
    return ol, g, V


def rollout_fb(policy: str, pl, x0: torch.Tensor, cfg: pt.Config, sense=None, zE=None, use_ol: bool = True, use_fb: bool = True):
    """Step-by-step rollout of both players.  pl = plan(...).  use_ol / use_fb switch the open-loop term and the
    feedback term off (ablations of `skip`).  Returns lifted xE, xP (R, n_h, T, 2) and the headings uE, uP at the grid points."""
    ol, g, V = pl
    dt, L = cfg.t_max / cfg.n_t, cfg.L
    cE, cP = dt * cfg.v_E, dt * cfg.v_P
    ols = None if ol is None else ol.unbind(2)
    gs = None if g is None else g.unbind(2)
    zs = [None] * (cfg.n_t + 1) if zE is None else zE.unbind(2)

    def pursuer(n, uE):
        z = None
        if ols is not None and use_ol:
            z = ols[n]
        if V is not None and use_fb:
            fb = torch.einsum("rab,rjb->rja", V, uE)
            if gs is not None:                                   # gain head: signed speed tanh(g) along the fed-back direction
                return torch.tanh(gs[n]) * fb / torch.linalg.vector_norm(fb, dim=-1, keepdim=True).clamp_min(1e-8)
            z = fb if z is None else z + fb
        return z / torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-8)

    xE, xP = x0, torch.zeros_like(x0)
    xEs, xPs, uEs, uPs = [xE], [xP], [], []
    for n in range(cfg.n_t):
        uE0 = pp._evader(pp.min_image(xE - xP, L), zs[n], sense, None)
        uP0 = pursuer(n, uE0)
        xEp = xE + cE * uE0
        uP1 = pursuer(n + 1, pp._evader(pp.min_image(xEp - xP - cP * uP0, L), zs[n + 1], sense, None))
        xP = xP + (0.5 * cP) * (uP0 + uP1)
        uE1 = pp._evader(pp.min_image(xEp - xP, L), zs[n + 1], sense, None)
        xE = xE + (0.5 * cE) * (uE0 + uE1)
        uEs.append(uE0); uPs.append(uP0); xEs.append(xE); xPs.append(xP)
    uE = pp._evader(pp.min_image(xE - xP, L), zs[-1], sense, None)
    uEs.append(uE); uPs.append(pursuer(cfg.n_t, uE))
    return torch.stack(xEs, 2), torch.stack(xPs, 2), torch.stack(uEs, 2), torch.stack(uPs, 2)


def train(cfg: pt.Config, runs: list, policy: str, mode: str, sense_np=None, dtype=torch.float32,
          snapshot_every: int = 500, log_every: int = 0):
    """As ../perp.train, with the pursuer's feedback policy.  mode 'scripted' (frozen senses, pursuer only) or 'learned'."""
    states = [pt.initial_state_np(cfg, *r) for r in runs]
    stack = lambda ds: {k: torch.tensor(np.stack([np.asarray(d[k], np.float64) for d in ds]), dtype=dtype, requires_grad=True) for k in ds[0]}   # noqa: E731
    pE = stack([s[0] for s in states])
    pP = stack([init_pursuer(policy, s[1], r[0]) for s, r in zip(states, runs)])
    x0 = torch.tensor(np.stack([s[2] for s in states]), dtype=dtype)
    phi = pt.fourier_features(torch.linspace(0.0, cfg.t_max, cfg.n_t + 1, dtype=dtype), cfg.t_max, cfg.K)
    sense = None if sense_np is None else torch.tensor(sense_np[..., None], dtype=dtype)
    learned = mode == "learned"

    def play(who=None):
        zE = None
        if learned:
            zE = pt.forward_dirs(pE, phi)[2]
            if who == "P":
                zE = zE.detach()
        xE, xP, _, _ = rollout_fb(policy, plan(policy, pP, phi, detach=(who == "E")), x0, cfg, sense=None if learned else sense, zE=zE)
        L_E, L_P, _, d = pt.game_loss(xE, xP, cfg)
        return L_E, L_P, d

    def step(who, optE, optP):
        L_E, L_P, _ = play(who)
        loss, opt = (L_P.sum(), optP) if who == "P" else (L_E.sum(), optE)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    hist = {"iteration": [], "L_P": [], "L_E": [], "captured_frac": []}

    def snap(it):
        with torch.no_grad():
            L_E, L_P, d = play()
        hist["iteration"].append(it); hist["L_P"].append(L_P.numpy()); hist["L_E"].append(L_E.numpy())
        hist["captured_frac"].append((d.min(-1).values <= cfg.eps).double().mean(-1).numpy())

    optE, optP = pt.make_adam(pE, cfg.lr_E), pt.make_adam(pP, cfg.lr_P)
    t0 = time.time()
    for _ in range(cfg.warmup):
        step("P", optE, optP)
    snap(0)
    for it in range(1, cfg.n_iters + 1):
        if cfg.adam_reset_every and it > 1 and (it - 1) % cfg.adam_reset_every == 0:
            optE, optP = pt.make_adam(pE, cfg.lr_E), pt.make_adam(pP, cfg.lr_P)
        for _ in range(cfg.n_P_steps):
            step("P", optE, optP)
        if learned:
            for _ in range(cfg.n_E_steps):
                step("E", optE, optP)
        if snapshot_every and it % snapshot_every == 0:
            snap(it)
        if log_every and (it % log_every == 0 or it == cfg.n_iters):
            print(f"  it {it:6d}  L_P {hist['L_P'][-1].mean():+.4f}  captured {100 * hist['captured_frac'][-1].mean():.1f} %  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    return {"pE": pt.to_numpy(pE), "pP": pt.to_numpy(pP), "x0": x0.numpy(), "sense": sense_np,
            "hist": {k: np.array(v) for k, v in hist.items()}, "seconds": time.time() - t0}
