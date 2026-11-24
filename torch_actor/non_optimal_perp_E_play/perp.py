"""Pursuit against an evader forced to move perpendicular to the line joining it to the pursuer.

Same game constants, actor, loss and protocol as the baseline (pe_torch), with one change: the evader's heading
is not free.  At every time step it is a unit vector perpendicular to the min-image line of sight
r = x_E - x_P:
  d = 2, scripted : u_E = s J r_hat, J the rotation by +90 degrees, s = +1 / -1 the frozen sense of the head
  d = 2, learned  : u_E = tanh(z_E . J r_hat) J r_hat, z_E(t) the output of the evader's network (the perpendicular
                    space is a line, so the evader's freedom is a signed amplitude; tanh as on S^1)
  d >= 3          : the rollout supports a frozen sense (the heading is the transported perpendicular part of the
                    previous one) and a learned direction u_E = P_perp z_E / |P_perp z_E|; training is wired for d = 2 only
The pursuer stays open loop: u_P^j(t) = W_j H(t) / |W_j H(t)|, with the loss L_P = T_soft + lam_nc S(t_max) t_max
+ lam_d <S d>_t of the truncated baseline.

The evader now reacts to the pursuer, so the rollout is sequential: the pursuer's path is the baseline's
trapezoidal cumulative sum, and the evader takes the same trapezoidal step with its end-of-step heading
evaluated at the Euler-predicted position (Heun).  The pursuer's gradient flows through the evader's reaction.

Against this evader the distance closes at v_P cos(theta), theta the angle between the pursuer's heading and the
line of sight, so the optimum is pure pursuit: T_c = (|Delta_0| - eps) / v_P for EVERY initial condition, and the
line of sight (hence the pursuer's heading) turns at rate s v_E / d(t):
    phi(t) = phi_0 + s (v_E / v_P) ln( d_0 / (d_0 - v_P t) ),
a logarithmic spiral.  `spiral_headings` returns it and `pure_pursuit_reference` the capture time of a
closed-loop pure pursuer under the same integrator.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import pe_torch as pt  # noqa: E402


# ------------------------------------------------------------------ geometry and rollout
def min_image(x: torch.Tensor, L: float) -> torch.Tensor:
    return torch.remainder(x + 0.5 * L, L) - 0.5 * L


def perp_dir(r: torch.Tensor, q: torch.Tensor | None = None) -> torch.Tensor:
    """Unit vector perpendicular to r (..., d).  q None (d = 2): J r_hat, the counter-clockwise normal.
    With q (..., d): the component of q perpendicular to r, normalised (any d)."""
    nr = torch.linalg.vector_norm(r, dim=-1, keepdim=True).clamp_min(1e-9)
    if q is None:
        return torch.stack((-r[..., 1], r[..., 0]), -1) / nr
    rh = r / nr
    p = q - (q * rh).sum(-1, keepdim=True) * rh
    return p / torch.linalg.vector_norm(p, dim=-1, keepdim=True).clamp_min(1e-9)


def _evader(r, zE_n, sense, prev):
    """Evader heading at one time step.  prev (transported previous heading, any d) > zE_n (network output) > sense."""
    if prev is not None:
        return perp_dir(r, prev)
    if zE_n is not None:
        if zE_n.shape[-1] > 2:                                   # d >= 3: a direction inside the perpendicular hyperplane
            return perp_dir(r, zE_n)
        e = perp_dir(r)
        return torch.tanh((zE_n * e).sum(-1, keepdim=True)) * e
    return sense * perp_dir(r)


def rollout_perp(uP: torch.Tensor, x0: torch.Tensor, cfg: pt.Config, sense: torch.Tensor | None = None,
                 zE: torch.Tensor | None = None, q0: torch.Tensor | None = None):
    """uP (R, n_h, T, d) open-loop pursuer headings; x0 (R, n_h, d).  Exactly one of
      sense (R, n_h, 1)   d = 2, frozen sense +1 / -1,
      zE (R, n_h, T, d)   the evader network's output (d = 2: signed amplitude; d >= 3: projected direction),
      q0 (R, n_h, d)      any d, frozen sense: the heading starts as the perpendicular part of q0 and is then
                          transported, u_E(t + dt) = the perpendicular part of u_E(t) (the evader keeps circling the same way).
    Returns lifted xE, xP (R, n_h, T, d) and the evader's headings uE at the grid points."""
    dt, L = cfg.t_max / cfg.n_t, cfg.L
    incP = dt * cfg.v_P * 0.5 * (uP[:, :, :-1] + uP[:, :, 1:])
    xP = torch.cat([torch.zeros_like(incP[:, :, :1]), torch.cumsum(incP, dim=2)], dim=2)
    xPs = xP.unbind(2)                                            # one backward node instead of one per index
    zs = [None] * (cfg.n_t + 1) if zE is None else zE.unbind(2)
    c = dt * cfg.v_E
    xE, xs, us, prev = x0, [x0], [], q0
    for n in range(cfg.n_t):
        u0 = _evader(min_image(xE - xPs[n], L), zs[n], sense, prev)
        u1 = _evader(min_image(xE + c * u0 - xPs[n + 1], L), zs[n + 1], sense, None if prev is None else u0)
        xE = xE + (0.5 * c) * (u0 + u1)
        us.append(u0); xs.append(xE)
        prev = None if prev is None else u1
    us.append(_evader(min_image(xE - xPs[-1], L), zs[-1], sense, prev))
    return torch.stack(xs, 2), xP, torch.stack(us, 2)


# ------------------------------------------------------------------ analytic references
def spiral_headings(x0: np.ndarray, sense: np.ndarray, cfg: pt.Config, t: np.ndarray) -> np.ndarray:
    """Optimal open-loop pursuer headings (n_h, T, 2) for d = 2: pure pursuit of the perpendicular evader."""
    D = (x0 + cfg.L / 2) % cfg.L - cfg.L / 2
    d0, phi0 = np.hypot(D[:, 0], D[:, 1]), np.arctan2(D[:, 1], D[:, 0])
    arg = np.clip(1 - cfg.v_P * t[None] / d0[:, None], cfg.eps / (2 * d0[:, None]), None)
    phi = phi0[:, None] - sense[:, None] * (cfg.v_E / cfg.v_P) * np.log(arg)
    return np.stack([np.cos(phi), np.sin(phi)], -1)


@torch.no_grad()
def pure_pursuit_reference(x0: torch.Tensor, cfg: pt.Config, sense=None, q0=None):
    """Closed-loop pure pursuer (heading = line of sight at every grid point, Heun for both players) against
    the frozen-sense evader, same time grid.  Returns the min-image distance (R, n_h, T)."""
    dt, L = cfg.t_max / cfg.n_t, cfg.L
    unit = lambda v: v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(1e-9)   # noqa: E731
    xE, xP, ds, prev = x0, torch.zeros_like(x0), [], q0
    for _ in range(cfg.n_t + 1):
        r = min_image(xE - xP, L)
        ds.append(torch.linalg.vector_norm(r, dim=-1))
        uP0, uE0 = unit(r), _evader(r, None, sense, prev)
        r1 = min_image(xE + dt * cfg.v_E * uE0 - xP - dt * cfg.v_P * uP0, L)
        uP1, uE1 = unit(r1), _evader(r1, None, sense, None if prev is None else uE0)
        xE = xE + 0.5 * dt * cfg.v_E * (uE0 + uE1); xP = xP + 0.5 * dt * cfg.v_P * (uP0 + uP1)
        prev = None if prev is None else uE1
    return torch.stack(ds, -1)


def capture_time(d: np.ndarray, cfg: pt.Config):
    """d (..., T) distances on the grid.  T_c: first crossing of eps, linearly interpolated between grid points
    (nan if never); k: the grid index of the first point with d <= eps (n_t if never)."""
    dt = cfg.t_max / cfg.n_t
    hit = d <= cfg.eps
    k = np.where(hit.any(-1), hit.argmax(-1), cfg.n_t)
    km = np.clip(k - 1, 0, None)
    d1, d0 = np.take_along_axis(d, k[..., None], -1)[..., 0], np.take_along_axis(d, km[..., None], -1)[..., 0]
    frac = np.where(k > 0, (d0 - cfg.eps) / np.clip(d0 - d1, 1e-12, None), 0.0)
    Tc = np.where(hit.any(-1), (km + np.clip(frac, 0, 1)) * dt, np.nan)
    return Tc, k


# ------------------------------------------------------------------ training
def train(cfg: pt.Config, runs: list, mode: str, sense_np: np.ndarray | None = None, device="cpu", dtype=torch.float64,
          snapshot_every: int = 500, log_every: int = 0):
    """mode 'scripted': only the pursuer trains (cfg.warmup + n_iters x n_P_steps Adam steps, Adam reset as in the
    baseline) against the frozen-sense evader, sense_np (R, n_h) of +1 / -1.
    mode 'learned': the baseline self-play protocol, the evader's network choosing the signed amplitude along
    the perpendicular."""
    states = [pt.initial_state_np(cfg, *r) for r in runs]
    R = len(states)
    pE, pP, x0 = pt.stack_runs(states, device, dtype)
    t = torch.linspace(0.0, cfg.t_max, cfg.n_t + 1, device=device, dtype=dtype)
    phi = pt.fourier_features(t, cfg.t_max, cfg.K)
    sense = None if sense_np is None else torch.tensor(sense_np[..., None], device=device, dtype=dtype)
    learned = mode == "learned"

    def play(who=None):
        uP, _, _ = pt.forward_dirs(pP, phi)
        zE = None
        if learned:
            _, _, zE = pt.forward_dirs(pE, phi)
            if who == "P":
                zE = zE.detach()
        if who == "E":
            uP = uP.detach()
        xE, xP, uE = rollout_perp(uP, x0, cfg, sense=None if learned else sense, zE=zE)
        L_E, L_P, S, d = pt.game_loss(xE, xP, cfg)
        return L_E, L_P, d

    def step(who, optE, optP):
        L_E, L_P, _ = play(who)
        loss, opt = (L_P.sum(), optP) if who == "P" else (L_E.sum(), optE)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    hist = {"iteration": [], "L_P": [], "L_E": [], "captured_frac": []}

    def snap(it):
        with torch.no_grad():
            L_E, L_P, d = play()
        hist["iteration"].append(it); hist["L_P"].append(L_P.cpu().numpy()); hist["L_E"].append(L_E.cpu().numpy())
        hist["captured_frac"].append((d.min(-1).values <= cfg.eps).double().mean(-1).cpu().numpy())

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
    return {"pE": pt.to_numpy(pE), "pP": pt.to_numpy(pP), "x0": x0.cpu().numpy(), "sense": sense_np,
            "hist": {k: np.array(v) for k, v in hist.items()}, "seconds": time.time() - t0}


# ------------------------------------------------------------------ metrics (before capture)
def PR(ev) -> float:
    ev = np.clip(np.asarray(ev, float), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum()) if ev.sum() > 0 else float("nan")


def eig(C):
    return np.linalg.eigvalsh((C + C.T) / 2)[::-1]


def pr_inplay(u: np.ndarray, H: np.ndarray, A: np.ndarray) -> dict:
    """u (n_h, T, d) headings, H (T, n_b) latent, A (n_h, T) bool: head j is in play at time t (t <= T_c^j).
    Gram PR over the time both heads are in play, constancy over each head's own time in play, temporal PR of
    the in-play centred headings, PR(H) centred / uncentred over the in-play samples (time points weighted by the
    number of heads in play).  A all True gives the whole-episode statistics."""
    Af = A.astype(float)
    both = Af[:, None, :] * Af[None, :, :]
    G = (np.einsum("jta,lta->jlt", u, u) * both).sum(-1) / np.clip(both.sum(-1), 1, None)
    means = (u * Af[..., None]).sum(1) / Af.sum(1)[:, None]
    X = ((u - means[:, None, :]) * Af[..., None]).transpose(1, 0, 2).reshape(u.shape[1], -1)
    w = Af.sum(0); w = w / w.sum()
    Hm = (w[:, None] * H).sum(0); Hc = H - Hm
    C = (w[:, None] * Hc).T @ Hc; M = (w[:, None] * H).T @ H
    return {"gram_pr": PR(eig(G)), "constancy": float((means ** 2).sum(1).mean()), "tpr_U": PR(eig(X.T @ X / len(X))),
            "pr_H": PR(eig(C)), "pr_H_unc": PR(eig(M)), "H_time_variation": float(np.trace(C) / np.trace(M)),
            "eig_H": eig(C).tolist()}


@torch.no_grad()
def evaluate(out: dict, cfg: pt.Config, mode: str, fine: int = 16) -> list:
    """Per-run records: game outcome against the pure-pursuit optimum, pursuit error, turning, and the
    participation ratios before capture and over the whole episode (pursuer; evader too when learned)."""
    R = out["x0"].shape[0]
    T = lambda p: {k: torch.tensor(v, dtype=torch.float64) for k, v in p.items()}   # noqa: E731
    pE, pP, x0 = T(out["pE"]), T(out["pP"]), torch.tensor(out["x0"], dtype=torch.float64)
    t = torch.linspace(0.0, cfg.t_max, cfg.n_t + 1, dtype=torch.float64)
    tf = torch.linspace(0.0, cfg.t_max, fine * cfg.n_t + 1, dtype=torch.float64)
    phi, phif = pt.fourier_features(t, cfg.t_max, cfg.K), pt.fourier_features(tf, cfg.t_max, cfg.K)
    uP, _, _ = pt.forward_dirs(pP, phi); uPf, HPf, _ = pt.forward_dirs(pP, phif)
    learned = mode == "learned"
    zE = pt.forward_dirs(pE, phi)[2] if learned else None
    sense = None if learned else torch.tensor(out["sense"][..., None], dtype=torch.float64)
    xE, xP, uE = rollout_perp(uP, x0, cfg, sense=sense, zE=zE)
    r = min_image(xE - xP, cfg.L); d = torch.linalg.vector_norm(r, dim=-1)
    rh = (r / d[..., None].clamp_min(1e-9)).numpy()
    d, uP, uPf, HPf, uE = d.numpy(), uP.numpy(), uPf.numpy(), HPf.numpy(), uE.numpy()
    HEf = pt.forward_dirs(pE, phif)[1].numpy() if learned else None
    e_perp = np.stack([-rh[..., 1], rh[..., 0]], -1)
    amp = (uE * e_perp).sum(-1)                                             # signed amplitude along J r_hat, (R, n_h, T)
    Tc, k = capture_time(d, cfg)
    D0 = (out["x0"] + cfg.L / 2) % cfg.L - cfg.L / 2; d0 = np.linalg.norm(D0, axis=-1)
    Vperp = (d0 - cfg.eps) / cfg.v_P
    if learned:
        Tpp = np.full_like(Vperp, np.nan)
    else:
        Tpp, _ = capture_time(pure_pursuit_reference(x0, cfg, sense=sense).numpy(), cfg)
    tg, tfn = t.numpy(), tf.numpy()
    recs = []
    for i in range(R):
        capt = ~np.isnan(Tc[i])
        A = tg[None, :] <= np.where(capt, Tc[i], cfg.t_max)[:, None] + 1e-9            # training grid
        Afine = tfn[None, :] <= np.where(capt, Tc[i], cfg.t_max)[:, None] + 1e-9        # fine grid
        err = np.degrees(np.arccos(np.clip((uP[i] * rh[i]).sum(-1), -1, 1)))            # pursuit error, (n_h, T)
        perr = np.array([err[j, A[j]].mean() for j in range(len(A))])
        ang = np.unwrap(np.arctan2(uPf[i, :, :, 1], uPf[i, :, :, 0]), axis=1)
        kc = Afine.sum(1) - 1
        turn = np.degrees(ang[np.arange(len(kc)), kc] - ang[:, 0])
        sgn = np.sign((amp[i] * A).sum(1))                                               # the sense actually played
        rec = {"d0": d0[i].tolist(), "captured": capt.tolist(), "Tc": [None if np.isnan(v) else float(v) for v in Tc[i]],
               "V_perp": Vperp[i].tolist(), "T_pure_pursuit": [None if np.isnan(v) else float(v) for v in Tpp[i]],
               "dmin": d[i].min(-1).tolist(), "pursuit_error_deg": perr.tolist(), "turn_deg": turn.tolist(),
               "turn_analytic_deg": np.degrees(sgn * cfg.v_E / cfg.v_P * np.log(d0[i] / cfg.eps)).tolist(),
               "sense_played": sgn.tolist(),
               "P_before_capture": pr_inplay(uPf[i], HPf[i], Afine), "P_whole_episode": pr_inplay(uPf[i], HPf[i], np.ones_like(Afine)),
               "evader_amplitude_abs_mean": float((np.abs(amp[i]) * A).sum() / A.sum()),
               "evader_sense_switches": [int((np.diff(np.sign(amp[i, j, A[j]])) != 0).sum()) for j in range(len(A))]}
        if learned:
            rec["E_before_capture"] = pr_inplay(uE[i], HEf[i][::fine], A); rec["E_whole_episode"] = pr_inplay(uE[i], HEf[i][::fine], np.ones_like(A))
        recs.append(rec)
    return recs


def summarise(recs: list) -> dict:
    q = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [50, 25, 75])]   # noqa: E731
    capt = np.concatenate([r["captured"] for r in recs])
    Tc = np.concatenate([[np.nan if v is None else v for v in r["Tc"]] for r in recs])
    V = np.concatenate([r["V_perp"] for r in recs]); Tpp = np.concatenate([[np.nan if v is None else v for v in r["T_pure_pursuit"]] for r in recs])
    turn, turn_a = np.concatenate([r["turn_deg"] for r in recs]), np.concatenate([r["turn_analytic_deg"] for r in recs])
    s = {"n_runs": len(recs), "n_heads": int(len(capt)), "captured_frac": float(capt.mean()),
         "runs_all_captured": int(sum(all(r["captured"]) for r in recs)),
         "Tc_over_V_perp_captured": q((Tc / V)[capt]), "Tc_over_pure_pursuit_captured": q((Tc / Tpp)[capt]) if np.isfinite(Tpp).any() else None,
         "pursuit_error_deg": q(np.concatenate([r["pursuit_error_deg"] for r in recs])),
         "abs_turn_deg_captured": q(np.abs(turn[capt])), "abs_turn_analytic_deg": q(np.abs(turn_a)),
         "turn_matches_sense_frac_captured": float((np.sign(turn) == np.sign(turn_a))[capt].mean()),
         "evader_amplitude_abs_mean": q([r["evader_amplitude_abs_mean"] for r in recs]),
         "evader_heads_with_a_sense_switch_frac": float(np.mean(np.concatenate([np.array(r["evader_sense_switches"]) > 0 for r in recs])))}
    for who in ("P", "E"):
        for win in ("before_capture", "whole_episode"):
            key = f"{who}_{win}"
            if key in recs[0]:
                for m in ("gram_pr", "constancy", "tpr_U", "pr_H", "pr_H_unc", "H_time_variation"):
                    s[f"{m}_{key}"] = q([r[key][m] for r in recs])
    return s
