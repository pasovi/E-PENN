"""Re-run the T^2 transfer-learning benchmarks keeping the new heads at ~50 moments of the training.

Benchmarks (same seeds, protocols and device as the stored results/<tag>.json; the final state reproduces them):
  D1        frozen one-layer truncated baseline, D1 protocol (pursuer warm-up 1500, lr 1e-2 / 1e-3)
  D4        frozen baseline_D4 body,             D4 protocol (no warm-up,           lr 1e-3 / 1e-4)
Controls that separate the body from the protocol:
  D1_protD4     the D1 body trained with the D4 protocol
  D4_protD1     the D4 body trained with the D1 protocol
  D1const       the D1 body with its latent frozen in time, H(t) -> its time average (B = 0, b = atanh(mean_t H)),
                D1 protocol: a D1 head that can only choose a constant heading, as on the D4 body

New ICs: the 32 x 32 cell-centred grid (1,024 heads), head seed 0.  Snapshots: warm-up steps 0, 1, 2, 5, ..., 1500 and
self-play iterations 1, 2, 5, ..., 1000, then every 500.  Output: snapshots/<case>.npz (W_E, W_P at every snapshot,
float32, 13 MB per case: not committed, this script regenerates them in about a minute per case).

--dv 0.3 does the same on the bodies of train_bodies.py --dv 0.3 (v_P = 1.3), writing snapshots/<case>_dv0.30.npz.

Usage: python3 torch_actor/transfer_learning/mechanisms/snapshots.py [--cases D1 D4 ...] [--dv 0.2] [--device mps]
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE); ROOT = os.path.dirname(TL)
sys.path.insert(0, ROOT); sys.path.insert(0, TL)
import pe_torch as pt  # noqa: E402
import tl  # noqa: E402

SNAP = os.path.join(HERE, "snapshots")
CKPT = {"D1": os.path.join(ROOT, "paper", "ckpt", "baseline_trunc", "grid_i0_c0.npz"), "D4": os.path.join(ROOT, "baseline_D4", "ckpt", "grid_i0_c0.npz")}
PROT = {"D1": dict(lr_scale=1.0, warmup=True), "D4": dict(lr_scale=0.1, warmup=False)}
CASES = {"D1": dict(body="D1", prot="D1", label="D1 body, D1 protocol (benchmark)"),
         "D4": dict(body="D4", prot="D4", label="D4 body, D4 protocol (benchmark)"),
         "D1_protD4": dict(body="D1", prot="D4", label="D1 body, D4 protocol"),
         "D4_protD1": dict(body="D4", prot="D1", label="D4 body, D1 protocol"),
         "D1const": dict(body="D1", prot="D1", const=True, label="D1 body, latent frozen in time, D1 protocol")}
WARM = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
ITER = [1, 2, 5, 10, 20, 50, 100, 200, 350, 500, 750] + list(range(1000, 14001, 500))


def suffix(dv: float) -> str:
    """'' for the benchmark velocity difference 0.2, '_dv0.30' etc. otherwise (file names of every output)."""
    return "" if abs(dv - 0.2) < 1e-9 else f"_dv{dv:.2f}"


def ckpt(body: str, dv: float) -> str:
    return CKPT[body] if not suffix(dv) else os.path.join(HERE, "bodies", f"{body}_dv{dv:.2f}.npz")


def config(case: str, dv: float = 0.2) -> pt.Config:
    c = CASES[case]; p = PROT[c["prot"]]
    cfg = pt.Config(truncate=True, depth=1 if c["body"] == "D1" else 4)
    cfg = replace(cfg, v_P=cfg.v_E + dv)
    return replace(cfg, lr_P=cfg.lr_P * p["lr_scale"], lr_E=cfg.lr_E * p["lr_scale"], warmup=cfg.warmup if p["warmup"] else 0)


def bodies(case: str, cfg: pt.Config, dv: float = 0.2):
    """The two frozen bodies (NumPy parameter dicts); for a `const` case the latent is replaced by its time average."""
    pE, pP, _ = pt.load_ckpt(ckpt(CASES[case]["body"], dv))
    if CASES[case].get("const"):
        phi = pt.fourier_features(torch.linspace(0.0, cfg.t_max, cfg.n_t + 1, dtype=torch.float64), cfg.t_max, cfg.K).numpy()
        for p in (pE, pP):
            assert not pt.extra_layers(p)
            Hbar = np.tanh(phi @ np.asarray(p["B"], np.float64).T + np.asarray(p["b"], np.float64)).mean(0)
            p["b"] = np.arctanh(np.clip(Hbar, -1 + 1e-9, 1 - 1e-9)); p["B"] = np.zeros_like(np.asarray(p["B"], np.float64))
    return pE, pP


def run(case: str, device: str, dtype, dv: float = 0.2):
    cfg = config(case, dv); pE_np, pP_np = bodies(case, cfg, dv)
    x0_new = tl.ic_grid(32, cfg.L); rng = np.random.default_rng(0)
    pE = tl.frozen_actor(pE_np, len(x0_new), rng, device, dtype); pP = tl.frozen_actor(pP_np, len(x0_new), rng, device, dtype)
    x0 = torch.tensor(x0_new[None], device=device, dtype=dtype)
    phi = pt.fourier_features(torch.linspace(0.0, cfg.t_max, cfg.n_t + 1, device=device, dtype=dtype), cfg.t_max, cfg.K)
    heads = lambda p: {"W": p["W"]}                                           # noqa: E731
    optE, optP = pt.make_adam(heads(pE), cfg.lr_E), pt.make_adam(heads(pP), cfg.lr_P)
    S = {"step": [], "iteration": [], "phase": [], "WE": [], "WP": []}; g = 0

    def snap(it, phase):
        S["step"].append(g); S["iteration"].append(it); S["phase"].append(phase)
        S["WE"].append(pE["W"][0].detach().cpu().numpy().astype(np.float32)); S["WP"].append(pP["W"][0].detach().cpu().numpy().astype(np.float32))

    t0 = time.time(); snap(0, "init")
    for k in range(1, cfg.warmup + 1):
        pt.step("P", pE, pP, x0, phi, cfg, optE, optP); g += 1
        if k in WARM or k == cfg.warmup:
            snap(0, "warmup")
    for it in range(1, cfg.n_iters + 1):
        if cfg.adam_reset_every and it > 1 and (it - 1) % cfg.adam_reset_every == 0:
            optE, optP = pt.make_adam(heads(pE), cfg.lr_E), pt.make_adam(heads(pP), cfg.lr_P)
        for _ in range(cfg.n_P_steps):
            pt.step("P", pE, pP, x0, phi, cfg, optE, optP)
        for _ in range(cfg.n_E_steps):
            pt.step("E", pE, pP, x0, phi, cfg, optE, optP)
        g += cfg.n_P_steps + cfg.n_E_steps
        if it in ITER:
            snap(it, "selfplay")
    os.makedirs(SNAP, exist_ok=True)
    np.savez_compressed(os.path.join(SNAP, case + suffix(dv) + ".npz"), x_E0=x0_new, v_P=cfg.v_P, step=np.array(S["step"]), iteration=np.array(S["iteration"]),
                        phase=np.array(S["phase"]), WE=np.stack(S["WE"]), WP=np.stack(S["WP"]),
                        **{f"{k}E": np.asarray(v) for k, v in pE_np.items() if k != "W"}, **{f"{k}P": np.asarray(v) for k, v in pP_np.items() if k != "W"},
                        warmup=cfg.warmup, lr_P=cfg.lr_P, lr_E=cfg.lr_E, depth=cfg.depth)
    print(f"{case}{suffix(dv)}: {len(S['step'])} snapshots, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES)); ap.add_argument("--device", default="mps"); ap.add_argument("--dtype", default="float32")
    ap.add_argument("--dv", type=float, default=0.2, help="velocity difference v_P - v_E; other than 0.2 needs the bodies of train_bodies.py --dv")
    a = ap.parse_args()
    for c in a.cases:
        run(c, a.device, {"float64": torch.float64, "float32": torch.float32}[a.dtype], a.dv)
