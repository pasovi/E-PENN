"""Train the two benchmark bodies (multi-head phase) at another velocity difference.

Same setup as the benchmarks (16 heads, init seed 0, IC seed 0, truncated loss, 14,000 iterations of 3 P + 1 E):
  D1  one tanh layer,  pursuer warm-up 1500, lr 1e-2 / 1e-3      (paper/ckpt/baseline_trunc/grid_i0_c0.npz at dv = 0.2)
  D4  four tanh layers, no warm-up,          lr 1e-3 / 1e-4      (baseline_D4/ckpt/grid_i0_c0.npz at dv = 0.2)
with v_P = v_E + dv, on the Mac GPU in float32 as the benchmarks.  Writes bodies/<body>_dv<dv>.npz (checkpoint) and bodies/<body>_dv<dv>.json (statistics of the
16 training heads).  --check re-trains at dv = 0.2 and compares with the stored benchmark checkpoints.

Usage: python3 torch_actor/transfer_learning/mechanisms/train_bodies.py --dv 0.3
"""
import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); TL = os.path.dirname(HERE); ROOT = os.path.dirname(TL)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import pe_torch as pt  # noqa: E402
import heads as hd  # noqa: E402

BODIES = os.path.join(HERE, "bodies")
BENCH = {"D1": os.path.join(ROOT, "paper", "ckpt", "baseline_trunc", "grid_i0_c0.npz"), "D4": os.path.join(ROOT, "baseline_D4", "ckpt", "grid_i0_c0.npz")}
PR = lambda ev: float(np.clip(ev, 0, None).sum() ** 2 / (np.clip(ev, 0, None) ** 2).sum())   # noqa: E731


def config(body: str, dv: float) -> pt.Config:
    cfg = pt.Config(truncate=True, depth=1 if body == "D1" else 4)
    cfg = replace(cfg, v_P=cfg.v_E + dv)
    return cfg if body == "D1" else replace(cfg, lr_P=cfg.lr_P * 0.1, lr_E=cfg.lr_E * 0.1, warmup=0)


def stats(pE, pP, x0, cfg):
    """The 16 training heads: game outcome and participation ratios (whole episode, dense time grid)."""
    phi = hd.fourier(np.linspace(0, cfg.t_max, cfg.n_t + 1), cfg.t_max, cfg.K); out = {}
    class Z(dict):
        files = property(lambda self: list(self.keys()))
    zE, zP = Z({k + "E": np.asarray(v) for k, v in pE.items()}), Z({k + "P": np.asarray(v) for k, v in pP.items()})     # the key layout of snapshots/
    HE, HP = hd.latent(zE, "E", phi), hd.latent(zP, "P", phi)
    g = hd.game(hd.headings(pE["W"], HE), hd.headings(pP["W"], HP), x0, cfg)
    D0 = (x0 + cfg.L / 2) % cfg.L - cfg.L / 2; d0 = np.linalg.norm(D0, axis=1); cap = d0 <= cfg.reach
    right = (g["image"] == np.rint((x0 - D0) / cfg.L).astype(int)).all(-1); V = (d0 - cfg.eps) / cfg.dv
    out.update(n_heads=len(x0), n_capturable=int(cap.sum()), captured_capturable=int((g["captured"] & cap).sum()), captured_uncapturable=int((g["captured"] & ~cap).sum()),
               capturable_on_the_right_image=int((right & cap).sum()),
               Tc_over_Vstar_captured=[float(x) for x in np.percentile((g["Tc"] / V)[g["captured"] & cap], [50, 25, 75])] if (g["captured"] & cap).any() else None)
    T = 512; phid = hd.fourier(np.linspace(0, cfg.t_max, T), cfg.t_max, cfg.K)
    for who, z, p in (("E", zE, pE), ("P", zP, pP)):
        H = hd.latent(z, who, phid); u = hd.headings(p["W"], H); U = u.reshape(len(u), -1) / np.sqrt(T); Hc = H - H.mean(0)
        out[who] = {"gram_pr": PR(np.linalg.eigvalsh(U @ U.T)), "constancy": float((u.mean(1) ** 2).sum(1).mean()),
                    "pr_H_centred": PR(np.linalg.eigvalsh(Hc.T @ Hc / T)), "pr_H_uncentred": PR(np.linalg.eigvalsh(H.T @ H / T)),
                    "latent_time_variation": float(1 - (H.mean(0) ** 2).sum() / (H ** 2).sum(1).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dv", type=float, default=0.3); ap.add_argument("--bodies", nargs="+", default=["D1", "D4"]); ap.add_argument("--check", action="store_true")
    ap.add_argument("--stats-only", action="store_true", help="recompute the statistics of stored bodies")
    ap.add_argument("--device", default="mps"); ap.add_argument("--dtype", default="float32")
    a = ap.parse_args(); os.makedirs(BODIES, exist_ok=True); dv = 0.2 if a.check else a.dv
    for body in a.bodies:
        cfg = config(body, dv); tag = f"{body}_dv{dv:.2f}"
        if a.stats_only:
            pE, pP, x0 = pt.load_ckpt(os.path.join(BODIES, tag + ".npz")); old = json.load(open(os.path.join(BODIES, tag + ".json")))
            s = stats(pE, pP, x0.astype(np.float64), cfg); s.update(tag=tag, dv=dv, reach=cfg.reach, seconds=old["seconds"])
            json.dump(s, open(os.path.join(BODIES, tag + ".json"), "w"), indent=1); print(tag, json.dumps(s), flush=True)
            continue
        out = pt.train(cfg, runs=[(0, 0)], device=a.device, dtype={"float64": torch.float64, "float32": torch.float32}[a.dtype])
        pE = {k: v[0] for k, v in out["pE"].items()}; pP = {k: v[0] for k, v in out["pP"].items()}
        if a.check:
            qE, qP, x0 = pt.load_ckpt(BENCH[body])
            print(f"{body} at dv = 0.2 against the stored benchmark: max |dW_P| = {np.abs(pP['W'] - qP['W']).max():.2e}, max |dW_E| = {np.abs(pE['W'] - qE['W']).max():.2e}, "
                  f"max |dx0| = {np.abs(out['x0'][0] - x0).max():.1e}  ({out['seconds']:.0f} s)", flush=True)
            continue
        pt.save_run_ckpt(os.path.join(BODIES, tag + ".npz"), cfg, out, 0)
        s = stats(pE, pP, out["x0"][0].astype(np.float64), cfg); s.update(tag=tag, dv=dv, reach=cfg.reach, seconds=out["seconds"])
        json.dump(s, open(os.path.join(BODIES, tag + ".json"), "w"), indent=1)
        print(tag, json.dumps({k: v for k, v in s.items() if k not in ("tag",)}), flush=True)


if __name__ == "__main__":
    main()
