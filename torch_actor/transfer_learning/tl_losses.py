"""Loss histories of the two baseline T^2 transfer-learning runs (tl.py did not record them).

Re-runs, with the same seeds and protocols as the stored results,
  D1: frozen one-layer truncated baseline (paper/ckpt/baseline_trunc/grid_i0_c0.npz), warm-up 1500, lr 1e-2 / 1e-3
  D4: frozen baseline_D4 body (baseline_D4/ckpt/grid_i0_c0.npz), no warm-up, lr 1e-3 / 1e-4
on the 32 x 32 grid of new ICs (1,024 heads, head seed 0), and every --every gradient-step blocks evaluates,
without gradients, the per-head terms of the loss: L_P = T_soft + lam_nc S(t_max) t_max + lam_d <S d>_t and
L_E = -T_soft - lam_d <S d>_t, averaged over all heads (the objective), over the capturable heads and over the
uncapturable heads, plus the fraction of heads captured (min distance <= eps).

Usage: python3 torch_actor/transfer_learning/tl_losses.py [--device mps --dtype float32] [--every 10] [--plot-only]
Outputs: results/<tag>_losses.npz for tag in (D1_grid1024_seed0, D4_grid1024_seed0), figs/TL_losses_T2.pdf
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import pe_torch as pt  # noqa: E402
import tl  # noqa: E402

CASES = {"D1_grid1024_seed0": dict(ckpt=os.path.join(ROOT, "paper", "ckpt", "baseline_trunc", "grid_i0_c0.npz"), lr_scale=1.0, warmup=True,
                                   label="D1 body (one tanh layer), warm-up 1500, lr 1e-2 / 1e-3"),
         "D4_grid1024_seed0": dict(ckpt=os.path.join(ROOT, "baseline_D4", "ckpt", "grid_i0_c0.npz"), lr_scale=0.1, warmup=False,
                                   label="D4 body (four tanh layers), no warm-up, lr 1e-3 / 1e-4")}
C_E, C_P = "#1f6f8b", "#c0392b"


@torch.no_grad()
def evaluate(pE, pP, x0, phi, cfg, cap):
    uE, _, _ = pt.forward_dirs(pE, phi); uP, _, _ = pt.forward_dirs(pP, phi)
    xE, xP = pt.rollout(uE, uP, x0, cfg)
    _, _, S, d = pt.game_loss(xE, xP, cfg)
    dt = cfg.t_max / cfg.n_t
    ET = dt * (0.5 * S[..., 0] + S[..., 1:-1].sum(-1) + 0.5 * S[..., -1])
    dm = (S * d).mean(-1) if cfg.truncate else d.mean(-1)
    LP = (ET + cfg.lam_nc * S[..., -1] * cfg.t_max + cfg.lam_d * dm)[0]; LE = (-ET - cfg.lam_d * dm)[0]
    capt = (d.min(-1).values[0] <= cfg.eps)
    f = lambda v, m: float(v[m].float().mean())                               # noqa: E731
    allm = torch.ones_like(cap)
    return [f(LP, allm), f(LE, allm), f(LP, cap), f(LE, cap), f(LP, ~cap), f(LE, ~cap), f(capt, cap), f(capt, ~cap)]


def run(tag, device, dtype, every):
    c = CASES[tag]
    pE_np, pP_np, _ = pt.load_ckpt(c["ckpt"])
    cfg = pt.Config(truncate=True, depth=1 + len(pt.extra_layers(pE_np)))
    cfg = replace(cfg, lr_P=cfg.lr_P * c["lr_scale"], lr_E=cfg.lr_E * c["lr_scale"], warmup=cfg.warmup if c["warmup"] else 0)
    x0_new = tl.ic_grid(32, cfg.L)
    rng = np.random.default_rng(0)
    pE = tl.frozen_actor(pE_np, len(x0_new), rng, device, dtype); pP = tl.frozen_actor(pP_np, len(x0_new), rng, device, dtype)
    x0 = torch.tensor(x0_new[None], device=device, dtype=dtype)
    phi = pt.fourier_features(torch.linspace(0.0, cfg.t_max, cfg.n_t + 1, device=device, dtype=dtype), cfg.t_max, cfg.K)
    d0 = np.linalg.norm((x0_new + cfg.L / 2) % cfg.L - cfg.L / 2, axis=1)
    cap = torch.tensor(d0 <= cfg.eps + (cfg.v_P - cfg.v_E) * cfg.t_max, device=device)
    heads = lambda p: {"W": p["W"]}                                           # noqa: E731
    optE, optP = pt.make_adam(heads(pE), cfg.lr_E), pt.make_adam(heads(pP), cfg.lr_P)
    steps, rows = [0], [evaluate(pE, pP, x0, phi, cfg, cap)]; g = 0; t0 = time.time()
    for k in range(1, cfg.warmup + 1):
        pt.step("P", pE, pP, x0, phi, cfg, optE, optP); g += 1
        if k % every == 0:
            steps.append(g); rows.append(evaluate(pE, pP, x0, phi, cfg, cap))
    for it in range(1, cfg.n_iters + 1):
        if cfg.adam_reset_every and it > 1 and (it - 1) % cfg.adam_reset_every == 0:
            optE, optP = pt.make_adam(heads(pE), cfg.lr_E), pt.make_adam(heads(pP), cfg.lr_P)
        for _ in range(cfg.n_P_steps):
            pt.step("P", pE, pP, x0, phi, cfg, optE, optP)
        for _ in range(cfg.n_E_steps):
            pt.step("E", pE, pP, x0, phi, cfg, optE, optP)
        g += cfg.n_P_steps + cfg.n_E_steps
        if it % every == 0:
            steps.append(g); rows.append(evaluate(pE, pP, x0, phi, cfg, cap))
    rows = np.array(rows)
    np.savez_compressed(os.path.join(HERE, "results", f"{tag}_losses.npz"), step=np.array(steps), values=rows,
                        columns=np.array(["LP_all", "LE_all", "LP_capturable", "LE_capturable", "LP_uncapturable", "LE_uncapturable",
                                          "captured_frac_capturable", "captured_frac_uncapturable"]),
                        warmup=cfg.warmup, n_iters=cfg.n_iters, steps_per_iter=cfg.n_P_steps + cfg.n_E_steps, adam_reset_every=cfg.adam_reset_every,
                        n_capturable=int(cap.sum()), n_heads=len(x0_new), lr_P=cfg.lr_P, lr_E=cfg.lr_E)
    print(f"{tag}: {time.time() - t0:.0f} s; final captured {100 * rows[-1, 6]:.1f} % of capturable, {100 * rows[-1, 7]:.1f} % of uncapturable; "
          f"L_P {rows[-1, 0]:.3f}, L_E {rows[-1, 1]:.3f}", flush=True)


def plot():
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))
    for r, tag in enumerate(CASES):
        z = np.load(os.path.join(HERE, "results", f"{tag}_losses.npz")); s, v = z["step"], z["values"]
        wu, spi, ar, ni = int(z["warmup"]), int(z["steps_per_iter"]), int(z["adam_reset_every"]), int(z["n_iters"])
        for ax in axes[r]:
            if wu:
                ax.axvspan(0, wu, color="0.92", lw=0)
            for k in range(1, ni // ar):
                ax.axvline(wu + k * ar * spi, color="0.6", lw=0.7, ls=":")
            ax.set_xlim(0, s[-1]); ax.grid(alpha=0.3); ax.set_xlabel("gradient step (warm-up: 1 per step; self-play: 3 P + 1 E per iteration)")
        ax = axes[r, 0]
        ax.plot(s, v[:, 0], color=C_P, lw=1.1, label="$L_P$ (pursuer heads minimise)"); ax.plot(s, v[:, 1], color=C_E, lw=1.1, label="$L_E$ (evader heads minimise)")
        ax.set_ylabel("loss, mean over the 1,024 new heads"); ax.legend(fontsize=8, loc="center right")
        ax.set_title(f"{CASES[tag]['label']}\nthe objective: mean over all new heads (final $L_P$ = {v[-1, 0]:.2f}, $L_E$ = {v[-1, 1]:.2f})", fontsize=9)
        ax = axes[r, 1]
        ax.plot(s, v[:, 2], color=C_P, lw=1.1, label=f"$L_P$, capturable ({int(z['n_capturable'])})"); ax.plot(s, v[:, 4], color=C_P, lw=1.1, ls="--", label=f"$L_P$, uncapturable ({int(z['n_heads']) - int(z['n_capturable'])})")
        ax.plot(s, v[:, 3], color=C_E, lw=1.1, label="$L_E$, capturable"); ax.plot(s, v[:, 5], color=C_E, lw=1.1, ls="--", label="$L_E$, uncapturable")
        ax.set_ylabel("loss, mean over the class"); ax.legend(fontsize=8, loc="center right", ncol=2)
        ax.set_title("the same split by capturable / uncapturable new ICs", fontsize=9)
        ax = axes[r, 2]
        ax.plot(s, 100 * v[:, 6], color="#d62728", lw=1.2, label=f"capturable heads captured (final {100 * v[-1, 6]:.1f} %)")
        ax.plot(s, 100 * v[:, 7], color="#2ca02c", lw=1.2, label=f"uncapturable heads captured (final {100 * v[-1, 7]:.1f} %)")
        ax.set_ylim(-3, 103); ax.set_ylabel("% of heads captured (min distance ≤ ε)"); ax.legend(fontsize=8, loc="center right")
        ax.set_title("capture fraction during the transfer", fontsize=9)
    fig.suptitle("Transfer learning on $T^2$: loss histories of the new heads on the frozen bodies (32 × 32 grid of new ICs, head seed 0); "
                 "grey = pursuer-only warm-up, dotted = Adam resets", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "TL_losses_T2.pdf"), bbox_inches="tight"); plt.close(fig)
    print("wrote", os.path.join(HERE, "figs", "TL_losses_T2.pdf"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps"); ap.add_argument("--dtype", default="float32"); ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        for tag in CASES:
            run(tag, a.device, {"float64": torch.float64, "float32": torch.float32}[a.dtype], a.every)
    plot()
