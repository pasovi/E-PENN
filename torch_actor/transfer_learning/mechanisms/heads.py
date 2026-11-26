"""Per-head, per-snapshot quantities of a snapshots/<case>.npz file (NumPy, float64).

load(case) -> dict with, for S snapshots and N heads (arrays S x N unless said):
  captured, Tc (nan if not), dmin, LP, LE          the game and the two per-head losses
  image (S x N x 2)                                periodic image of the evader that the pursuer is closest to at the
                                                   moment of closest approach (before capture): rint((x_E - x_P) / L)
  right                                            image == the image nearest at t = 0
  angP, angE                                       angle of the mean heading before capture (rad)
  etaP, etaE                                       constancy |mean_t u|^2 before capture (1 = straight line)
  turnP                                            total |change of the pursuer's heading| before capture (deg)
and N-arrays: x0, d0, cap (capturable), m (image margin d1 - d0), a0 (angle from the pursuer to the nearest evader
image), image0 (N x 2); plus step, iteration, phase, the frozen latents HE, HP (T x 16) and the config.
"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE); ROOT = os.path.dirname(TL)
sys.path.insert(0, ROOT)
import pe_torch as pt  # noqa: E402

SNAP = os.path.join(HERE, "snapshots")


def fourier(t, t_max, K):
    w = 2 * np.pi / t_max * np.arange(1, K + 1)
    return np.concatenate([np.sin(np.outer(t, w)), np.cos(np.outer(t, w)), (t / t_max)[:, None]], 1)


def latent(z, who, phi):
    H = np.tanh(phi @ z["B" + who].astype(np.float64).T + z["b" + who].astype(np.float64))
    l = 2
    while f"B{l}{who}" in z.files:
        H = np.tanh(H @ z[f"B{l}{who}"].astype(np.float64).T + z[f"b{l}{who}"].astype(np.float64)); l += 1
    return H


def headings(W, H):
    zz = np.einsum("...jab,tb->...jta", W.astype(np.float64), H)
    return zz / np.linalg.norm(zz, axis=-1, keepdims=True).clip(1e-8)


def paths(uE, uP, x0, cfg):
    dt = cfg.t_max / cfg.n_t
    cum = lambda u, v: np.concatenate([np.zeros_like(u[..., :1, :]), np.cumsum(dt * v * 0.5 * (u[..., :-1, :] + u[..., 1:, :]), -2)], -2)   # noqa: E731
    return x0[..., None, :] + cum(uE, cfg.v_E), cum(uP, cfg.v_P)


def losses(d, cfg):
    """Per-head L_P, L_E of pe_torch.game_loss (truncated)."""
    arg = (cfg.eps ** 2 - d ** 2) / cfg.tau
    S = np.exp(np.cumsum(-np.logaddexp(0, arg), -1)); dt = cfg.t_max / cfg.n_t
    ET = dt * (0.5 * S[..., 0] + S[..., 1:-1].sum(-1) + 0.5 * S[..., -1]); dm = (S * d).mean(-1)
    return ET + cfg.lam_nc * S[..., -1] * cfg.t_max + cfg.lam_d * dm, -ET - cfg.lam_d * dm


def game(uE, uP, x0, cfg):
    """Everything about one set of heads (leading axes free)."""
    L = cfg.L; xE, xP = paths(uE, uP, x0, cfg); D = xE - xP
    d = np.linalg.norm((D + L / 2) % L - L / 2, axis=-1)
    t = np.linspace(0, cfg.t_max, cfg.n_t + 1)
    hit = d <= cfg.eps; captured = hit.any(-1); k = np.where(captured, hit.argmax(-1), cfg.n_t)
    km = np.maximum(k - 1, 0); dk = np.take_along_axis(d, k[..., None], -1)[..., 0]; dkm = np.take_along_axis(d, km[..., None], -1)[..., 0]
    frac = np.where(dkm > dk, (dkm - cfg.eps) / np.where(dkm > dk, dkm - dk, 1), 0.0)
    Tc = np.where(captured, np.where(k > 0, t[km] + frac * (t[1] - t[0]), 0.0), np.nan)
    A = np.arange(cfg.n_t + 1) <= k[..., None]                                 # in play (up to and including the capture step)
    dm = np.where(A, d, np.inf); kmin = dm.argmin(-1)
    image = np.rint(np.take_along_axis(D, kmin[..., None, None].repeat(D.shape[-1], -1), -2)[..., 0, :] / L).astype(int)
    w = A[..., None] / A.sum(-1)[..., None, None]
    mP, mE = (uP * w).sum(-2), (uE * w).sum(-2)
    ang = np.unwrap(np.arctan2(uP[..., 1], uP[..., 0]), axis=-1)
    turn = np.degrees((np.abs(np.diff(ang, axis=-1)) * A[..., 1:]).sum(-1))
    LP, LE = losses(d, cfg)
    return dict(captured=captured, Tc=Tc, dmin=d.min(-1), LP=LP, LE=LE, image=image, angP=np.arctan2(mP[..., 1], mP[..., 0]),
                angE=np.arctan2(mE[..., 1], mE[..., 0]), etaP=(mP ** 2).sum(-1), etaE=(mE ** 2).sum(-1), turnP=turn)


def load(case, chunk=8):
    """case: a file name of snapshots/ without .npz (e.g. 'D1', 'D1_dv0.30')."""
    from dataclasses import replace
    z = np.load(os.path.join(SNAP, case + ".npz"))
    cfg = pt.Config(truncate=True, depth=int(z["depth"]))
    cfg = replace(cfg, v_P=float(z["v_P"])) if "v_P" in z.files else cfg
    phi = fourier(np.linspace(0, cfg.t_max, cfg.n_t + 1), cfg.t_max, cfg.K)
    HE, HP = latent(z, "E", phi), latent(z, "P", phi); x0 = z["x_E0"].astype(np.float64); L = cfg.L
    out = {}
    for s in range(0, len(z["step"]), chunk):
        g = game(headings(z["WE"][s:s + chunk], HE), headings(z["WP"][s:s + chunk], HP), x0[None], cfg)
        for k, v in g.items():
            out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    D0 = (x0 + L / 2) % L - L / 2; d0 = np.linalg.norm(D0, axis=1)
    offs = np.array(list(itertools.product([-1, 0, 1], repeat=2))) * L
    dist = np.sort(np.linalg.norm(D0[:, None] + offs[None], axis=-1), -1)
    image0 = np.rint((x0 - D0) / L).astype(int)
    out.update(x0=x0, D0=D0, d0=d0, cap=d0 <= cfg.eps + (cfg.v_P - cfg.v_E) * cfg.t_max, m=dist[:, 1] - dist[:, 0], a0=np.arctan2(D0[:, 1], D0[:, 0]),
               image0=image0, step=z["step"], iteration=z["iteration"], phase=z["phase"], HE=HE, HP=HP, cfg=cfg, WE=z["WE"], WP=z["WP"])
    out["right"] = (out["image"] == image0[None]).all(-1)
    return out


if __name__ == "__main__":
    import snapshots as sn
    for case in sn.CASES:
        g = load(case); cap = g["cap"]
        print(f"\n{case}: {sn.CASES[case]['label']}; latent time variation P {1 - (g['HP'].mean(0) ** 2).sum() / (g['HP'] ** 2).sum(1).mean():.3f}, E {1 - (g['HE'].mean(0) ** 2).sum() / (g['HE'] ** 2).sum(1).mean():.3f}")
        print("  phase     step    iter | capturable: captured  right image | uncapturable captured | eta_P med [min]  turn_P med | image changes since previous")
        for s in range(len(g["step"])):
            ch = 0 if s == 0 else int(((g["image"][s] != g["image"][s - 1]).any(-1) & cap).sum())
            print(f"  {g['phase'][s]:8s} {g['step'][s]:6d} {g['iteration'][s]:6d} |   {100 * g['captured'][s][cap].mean():5.1f} %   {100 * g['right'][s][cap].mean():5.1f} %   |  {100 * g['captured'][s][~cap].mean():5.1f} %  |"
                  f"  {np.median(g['etaP'][s][cap]):.2f} [{g['etaP'][s][cap].min():.2f}]  {np.median(g['turnP'][s][cap]):6.1f} | {ch}")


def forces(uE, uP, x0, cfg):
    """Where the loss pulls the pursuer's path.  F[..., t, :] = -dL_P / dx_P(t) for each head, with the positions at
    the grid times treated as free variables (evader fixed); `right_t` (bool, per time) says whether the image of the
    evader nearest to the pursuer at that time is the one that was nearest at t = 0; S is the survival probability."""
    import torch
    xE, xP = paths(uE, uP, x0, cfg); L = cfg.L
    xEt = torch.tensor(xE); xPt = torch.tensor(xP, requires_grad=True)
    disp = torch.remainder(xEt - xPt + L / 2, L) - L / 2; d2 = (disp ** 2).sum(-1); d = torch.sqrt(d2 + 1e-12)
    S = torch.exp(torch.cumsum(-torch.nn.functional.softplus((cfg.eps ** 2 - d2) / cfg.tau), -1)); dt = cfg.t_max / cfg.n_t
    LP = dt * (0.5 * S[..., 0] + S[..., 1:-1].sum(-1) + 0.5 * S[..., -1]) + cfg.lam_nc * S[..., -1] * cfg.t_max + cfg.lam_d * (S * d).mean(-1)
    LP.sum().backward()
    img = np.rint((xE - xP) / L).astype(int); img0 = np.rint((x0 - ((x0 + L / 2) % L - L / 2)) / L).astype(int)
    return dict(F=-xPt.grad.numpy(), right_t=(img == img0[..., None, :]).all(-1), S=S.detach().numpy(), xE=xE, xP=xP, img=img)


def pull_share(uE, uP, x0, cfg):
    """Share of the loss's pull on the pursuer's path that is exerted at times when the nearest image is the right
    one (by |force|), and the share of the in-play time (survival-weighted) during which it is."""
    f = forces(uE, uP, x0, cfg); a = np.linalg.norm(f["F"], axis=-1)
    return (a * f["right_t"]).sum(-1) / a.sum(-1).clip(1e-30), (f["S"] * f["right_t"]).sum(-1) / f["S"].sum(-1).clip(1e-30)
