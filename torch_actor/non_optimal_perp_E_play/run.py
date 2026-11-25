"""Train one variant of the perpendicular-evader game on a 100-run grid and score it.

  --variant same      every head's evader circles the pursuer counter-clockwise (frozen sense +1); only P trains
  --variant random    a frozen sense +1 / -1 per head, drawn once (seed 20000 + ic_seed); only P trains
  --variant learned   the evader's network chooses the signed amplitude along the perpendicular; self-play
  --body D1 | D4      one tanh layer at lr 1e-2 / 1e-3, or four at lr 1e-3 / 1e-4 (the two benchmarks)

Everything else is the truncated baseline: 16 heads, K = 12, 64 time steps, 14,000 iterations of 3 pursuer steps
(+ 1 evader step when learned), Adam reset every 3,500, 10 init seeds x 10 IC sets.  The frozen-sense variants have
no warm-up (there is no evader to wait for); the learned variant uses each body's benchmark warm-up (1500 / 0).

Usage: python3 torch_actor/non_optimal_perp_E_play/run.py --variant same --body D1
Outputs: results/<variant>_<body>.npz (parameters, ICs, senses, training history) and .json (config, ensemble
summary, per-run records).  --iters / --runs / --out are for quick tests.  --p-steps 1 trains 1:1 (one pursuer step
per evader step, everything else unchanged) and writes results/<variant>_<body>_1to1.*
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perp as pp  # noqa: E402
pt = pp.pt


def config(body: str, variant: str, iters: int | None = None) -> pt.Config:
    cfg = pt.Config(truncate=True, depth=1 if body == "D1" else 4)
    if body == "D4":
        cfg = replace(cfg, lr_P=cfg.lr_P * 0.1, lr_E=cfg.lr_E * 0.1, warmup=0)
    if variant != "learned":
        cfg = replace(cfg, warmup=0)
    if iters:
        cfg = replace(cfg, n_iters=iters, adam_reset_every=max(iters // 4, 1), warmup=min(cfg.warmup, iters // 4))
    return cfg


def senses(variant: str, runs: list, n_h: int):
    if variant == "learned":
        return None
    if variant == "same":
        return np.ones((len(runs), n_h))
    return np.stack([np.random.default_rng(20000 + c).choice([-1.0, 1.0], n_h) for _, c in runs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["same", "random", "learned"])
    ap.add_argument("--body", required=True, choices=["D1", "D4"])
    ap.add_argument("--iters", type=int, default=None); ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--dtype", default="float32"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--p-steps", type=int, default=None, help="pursuer steps per evader step (benchmark: 3); 1 gives 1:1 training, saved as <variant>_<body>_1to1")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = config(a.body, a.variant, a.iters)
    if a.p_steps:
        cfg = replace(cfg, n_P_steps=a.p_steps)
    runs = [(i, c) for c in range(10) for i in range(10)][:a.runs]
    sense = senses(a.variant, runs, cfg.n_h)
    name = f"{a.variant}_{a.body}" + (f"_{a.p_steps}to1" if a.p_steps else "")
    mode = "learned" if a.variant == "learned" else "scripted"
    print(f"[{name}] {len(runs)} runs, {mode}, depth {cfg.depth}, lr {cfg.lr_P:g} / {cfg.lr_E:g}, warm-up {cfg.warmup}, "
          f"{cfg.n_iters} iterations, cpu {a.dtype}", flush=True)
    out = pp.train(cfg, runs, mode, sense, dtype={"float64": torch.float64, "float32": torch.float32}[a.dtype],
                   snapshot_every=max(cfg.n_iters // 28, 1), log_every=max(cfg.n_iters // 14, 1))
    print(f"[{name}] trained in {out['seconds']:.0f} s; scoring ...", flush=True)
    recs = pp.evaluate(out, cfg, mode)
    summ = pp.summarise(recs)
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, name + ".npz"), x_E0=out["x0"], sense=np.zeros(0) if sense is None else sense,
                        runs=np.array(runs), **{k + "E": v for k, v in out["pE"].items()}, **{k + "P": v for k, v in out["pP"].items()},
                        **{"hist_" + k: v for k, v in out["hist"].items()})
    json.dump({"name": name, "variant": a.variant, "body": a.body, "mode": mode, "config": asdict(cfg), "runs": runs,
               "seconds": out["seconds"], "device": f"cpu {a.dtype}", "summary": summ, "per_run": recs},
              open(os.path.join(a.out, name + ".json"), "w"))
    print(f"[{name}] " + json.dumps({k: ([round(x, 3) for x in v] if isinstance(v, list) else (round(v, 3) if isinstance(v, float) else v))
                                     for k, v in summ.items()}), flush=True)


if __name__ == "__main__":
    t0 = time.time(); main(); print(f"done in {time.time() - t0:.0f} s")
