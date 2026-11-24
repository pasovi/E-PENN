"""Train one feedback-policy grid (100 runs) against one perpendicular evader.

  --policy skip | gain | headless     (see feedback.py)
  --variant same | random | learned   the evader, as in ../run.py (same senses, same seeds)
  --body D1 | D4                      ignored for headless (it has no body)

Protocol, seeds and learning rates are those of ../run.py.  Writes results/<policy>_<variant>[_<body>].npz
(parameters, ICs, senses, training history) and _train.json (config, wall time); scoring and figures are
make_figures_feedback.py.

Usage: python3 torch_actor/non_optimal_perp_E_play/feedback/run_feedback.py --policy gain --variant random --body D4
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import feedback as fb  # noqa: E402
import run as base  # noqa: E402  (../run.py: config and senses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=["skip", "gain", "headless"])
    ap.add_argument("--variant", required=True, choices=["same", "random", "learned"])
    ap.add_argument("--body", default="D1", choices=["D1", "D4"])
    ap.add_argument("--iters", type=int, default=None); ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = base.config(a.body, a.variant, a.iters)
    runs = [(i, c) for c in range(10) for i in range(10)][:a.runs]
    sense = base.senses(a.variant, runs, cfg.n_h)
    name = f"{a.policy}_{a.variant}" + ("" if a.policy == "headless" else f"_{a.body}")
    mode = "learned" if a.variant == "learned" else "scripted"
    print(f"[{name}] {len(runs)} runs, {mode}, depth {cfg.depth}, lr {cfg.lr_P:g} / {cfg.lr_E:g}, warm-up {cfg.warmup}, {cfg.n_iters} iterations", flush=True)
    out = fb.train(cfg, runs, a.policy, mode, sense, snapshot_every=max(cfg.n_iters // 28, 1), log_every=max(cfg.n_iters // 14, 1))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, name + ".npz"), x_E0=out["x0"], sense=np.zeros(0) if sense is None else sense, runs=np.array(runs),
                        **{"E_" + k: v for k, v in out["pE"].items()}, **{"P_" + k: v for k, v in out["pP"].items()},
                        **{"hist_" + k: v for k, v in out["hist"].items()})
    json.dump({"name": name, "policy": a.policy, "variant": a.variant, "body": None if a.policy == "headless" else a.body, "mode": mode,
               "config": asdict(cfg), "runs": runs, "seconds": out["seconds"], "device": "cpu float32"},
              open(os.path.join(a.out, name + "_train.json"), "w"), indent=1)
    print(f"[{name}] trained in {out['seconds']:.0f} s; final captured {100 * out['hist']['captured_frac'][-1].mean():.1f} %", flush=True)


if __name__ == "__main__":
    t0 = time.time(); main(); print(f"done in {time.time() - t0:.0f} s")
