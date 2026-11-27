"""Figures and summary of the perpendicular-evader experiments.

For every stored case results/<variant>_<body>.{json,npz} (variant in same, random, learned; body in D1, D4):
  figs/<variant>_<body>_overview.pdf   trajectories (on the flat torus) and pursuer headings of run (init 0, IC 0) against the analytic
                                       spiral, capture times against (|Delta_0| - eps) / v_P, the latent while heads are
                                       in play, the training history, and the participation ratios before capture
and across cases:
  figs/summary_pr.pdf                  participation ratios before capture, every case against the two baselines
  summary.md, summary.json             the table of the README
The baselines' statistics are recomputed here with the same before-capture definitions (perp.pr_inplay) from
checks/ckpt/r1_trunc (D1) and baseline_D4/ckpt (D4), and cached in results/baseline_inplay.json.

Usage: python3 torch_actor/non_optimal_perp_E_play/make_figures.py
"""
import glob
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import perp as pp  # noqa: E402
pt = pp.pt
ROOT = pp.ROOT
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figs")
VARIANTS = [("same", "same sense"), ("random", "random frozen sense"), ("learned", "learned evader")]
BODIES = ["D1", "D4"]
METRICS = [("gram_pr", "Gram PR"), ("constancy", "constancy $\\eta$"), ("tpr_U", "temporal PR of $u$"),
           ("pr_H_unc", "PR($H$) uncentred"), ("pr_H", "PR($H$) centred"), ("H_time_variation", "latent time variation")]
COL = {"baseline": "0.55", "same": "#1f77b4", "random": "#ff7f0e", "learned": "#2ca02c"}
q3 = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [50, 25, 75])]   # noqa: E731


# ------------------------------------------------------------------ baselines, before capture
@torch.no_grad()
def baseline_inplay():
    path = os.path.join(RES, "baseline_inplay.json")
    if os.path.exists(path):
        return json.load(open(path))
    out = {}
    for body, folder, depth in (("D1", os.path.join(ROOT, "checks", "ckpt", "r1_trunc"), 1), ("D4", os.path.join(ROOT, "baseline_D4", "ckpt"), 4)):
        cfg = pt.Config(truncate=True, depth=depth); fine = 16
        t = torch.linspace(0, cfg.t_max, cfg.n_t + 1, dtype=torch.float64); tf = torch.linspace(0, cfg.t_max, fine * cfg.n_t + 1, dtype=torch.float64)
        phi, phif = pt.fourier_features(t, cfg.t_max, cfg.K), pt.fourier_features(tf, cfg.t_max, cfg.K)
        rows = {"P": [], "E": [], "P_whole": [], "E_whole": []}; cap_n = capt_n = 0
        for f in sorted(glob.glob(os.path.join(folder, "grid_i*_c*.npz"))):
            pE, pP, x0 = pt.load_ckpt(f)
            T = lambda p: {k: torch.tensor(np.asarray(v, np.float64)[None]) for k, v in p.items()}   # noqa: E731
            uE, _, _ = pt.forward_dirs(T(pE), phi); uP, _, _ = pt.forward_dirs(T(pP), phi)
            xE, xP = pt.rollout(uE, uP, torch.tensor(x0[None]), cfg)
            d = torch.linalg.vector_norm(pp.min_image(xE - xP, cfg.L), dim=-1)[0].numpy()
            Tc, _ = pp.capture_time(d, cfg)
            A = tf.numpy()[None, :] <= np.where(np.isnan(Tc), cfg.t_max, Tc)[:, None] + 1e-9
            for who, p in (("P", pP), ("E", pE)):
                u, H, _ = pt.forward_dirs(T(p), phif)
                rows[who].append(pp.pr_inplay(u[0].numpy(), H[0].numpy(), A)); rows[who + "_whole"].append(pp.pr_inplay(u[0].numpy(), H[0].numpy(), np.ones_like(A)))
            d0 = np.linalg.norm((x0 + 1) % 2 - 1, axis=1); cap_n += int((d0 <= cfg.reach).sum()); capt_n += int((~np.isnan(Tc) & (d0 <= cfg.reach)).sum())
        out[body] = {"n_runs": len(rows["P"]), "capture_rate_capturable": capt_n / cap_n,
                     **{f"{m}_{who}": q3([r[m] for r in rows[who]]) for who in rows for m, _ in METRICS}}
    json.dump(out, open(path, "w"), indent=1)
    return out


# ------------------------------------------------------------------ one case
@torch.no_grad()
def replay(z, cfg, mode, i=0, fine=16):
    """Run i of a stored grid: grid-time paths and distances, fine-grid pursuer headings and latent."""
    get = lambda s: {k[:-1]: torch.tensor(z[k][i:i + 1], dtype=torch.float64) for k in z.files   # noqa: E731
                     if k.endswith(s) and k[0] in "BbW" and not k.startswith("hist")}
    pE, pP = get("E"), get("P"); x0 = torch.tensor(z["x_E0"][i:i + 1], dtype=torch.float64)
    t = torch.linspace(0, cfg.t_max, cfg.n_t + 1, dtype=torch.float64); tf = torch.linspace(0, cfg.t_max, fine * cfg.n_t + 1, dtype=torch.float64)
    phi, phif = pt.fourier_features(t, cfg.t_max, cfg.K), pt.fourier_features(tf, cfg.t_max, cfg.K)
    uP = pt.forward_dirs(pP, phi)[0]; uPf, HPf, _ = pt.forward_dirs(pP, phif)
    zE = pt.forward_dirs(pE, phi)[2] if mode == "learned" else None
    sense = None if mode == "learned" else torch.tensor(z["sense"][i:i + 1, :, None], dtype=torch.float64)
    xE, xP, uE = pp.rollout_perp(uP, x0, cfg, sense=sense, zE=zE)
    r = pp.min_image(xE - xP, cfg.L); d = torch.linalg.vector_norm(r, dim=-1)[0].numpy()
    e = pp.perp_dir(r); amp = (uE * e).sum(-1)[0].numpy()
    return dict(xE=xE[0].numpy(), xP=xP[0].numpy(), d=d, amp=amp, uPf=uPf[0].numpy(), HPf=HPf[0].numpy(), t=t.numpy(), tf=tf.numpy(), x0=z["x_E0"][i])


@torch.no_grad()
def late_stats(r, z, cfg):
    """Captured heads on the pure-pursuit optimum (T_c <= 1.05 optimum) and late ones.  For each class: the image
    margin m = d1 - d0 of the IC, and whether the periodic image of the evader that the pursuer finally catches is the
    one that was nearest at t = 0 (read off the lifted paths at capture: round((x_E - x_P) / L))."""
    import itertools
    get = lambda sfx: {k[:-1]: torch.tensor(z[k], dtype=torch.float64) for k in z.files if k.endswith(sfx) and k[0] in "BbW"}   # noqa: E731
    pE, pP = get("E"), get("P"); x0t = torch.tensor(z["x_E0"], dtype=torch.float64)
    phi = pt.fourier_features(torch.linspace(0, cfg.t_max, cfg.n_t + 1, dtype=torch.float64), cfg.t_max, cfg.K)
    learned = r["mode"] == "learned"
    xE, xP, _ = pp.rollout_perp(pt.forward_dirs(pP, phi)[0], x0t, cfg, sense=None if learned else torch.tensor(z["sense"][..., None], dtype=torch.float64),
                                zE=pt.forward_dirs(pE, phi)[2] if learned else None)
    rel = (xE - xP).numpy(); d = np.linalg.norm((rel + cfg.L / 2) % cfg.L - cfg.L / 2, axis=-1)
    Tc, k = pp.capture_time(d, cfg)
    chart_end = np.rint(np.take_along_axis(rel, k[..., None, None].repeat(2, -1), 2)[:, :, 0] / cfg.L)
    chart_0 = np.rint(z["x_E0"] / cfg.L)
    same_image = (chart_end == chart_0).all(-1)
    x0 = z["x_E0"] % cfg.L
    offs = np.array(list(itertools.product([-1, 0, 1], repeat=2))) * cfg.L
    dist = np.sort(np.linalg.norm(x0[:, :, None, :] + offs[None, None], axis=-1), -1); m = dist[..., 1] - dist[..., 0]
    V = np.array([p["V_perp"] for p in r["per_run"]])
    capt = ~np.isnan(Tc); on = capt & (Tc <= 1.05 * V); late = capt & ~on
    cls = lambda sel: {"n": int(sel.sum()), "image_margin": q3(m[sel]) if sel.any() else None,                 # noqa: E731
                       "catches_the_initially_nearest_image": float(same_image[sel].mean()) if sel.any() else None,
                       "Tc_over_optimum": q3((Tc / V)[sel]) if sel.any() else None}
    return {"on_optimum": cls(on), "late": cls(late), "escaped": {"n": int((~capt).sum()), "image_margin": q3(m[~capt]) if (~capt).any() else None},
            "on_optimum_frac": float(on.mean()), "late_frac": float(late.mean())}


def wrapped(x, L):
    """A path on the torus [0, L)^2 as a list of pieces, split wherever it crosses an edge of the box."""
    xm = x % L
    jumps = np.where(np.abs(np.diff(xm, axis=0)).max(1) > L / 2)[0] + 1
    return np.split(xm, jumps)


def torus_panel(ax, g, cfg, heads=None):
    """Trajectories of one run on the periodic flat torus [0, L)^2, cut at capture.  The pursuer start is one point of
    the torus, drawn at the four corners; its cut locus (the points half a box away along x or along y) is the grey
    dashed cross.  A triangle marks every moment at which the pursuer image nearest to the evader changes (large on the
    evader, small on the pursuer), with a short dotted piece of the pursuer's cut locus at that moment."""
    L = cfg.L; Tc, k = pp.capture_time(g["d"], cfg); cols = plt.get_cmap("tab20").colors
    heads = range(len(Tc)) if heads is None else heads
    ax.axvline(L / 2, color="0.45", lw=0.9, ls=(0, (6, 4)), zorder=1); ax.axhline(L / 2, color="0.45", lw=0.9, ls=(0, (6, 4)), zorder=1)
    chart = np.rint((g["xE"] - g["xP"]) / L)             # which image of the pursuer is the nearest to the evader
    for j in heads:
        kk = k[j] + 1; c = cols[j % 20]
        for seg in wrapped(g["xE"][j, :kk], L):
            ax.plot(seg[:, 0], seg[:, 1], color=c, lw=1.6, zorder=3)
        for seg in wrapped(g["xP"][j, :kk], L):
            ax.plot(seg[:, 0], seg[:, 1], color=c, lw=1.1, ls="--", zorder=3)
        ax.plot(*(g["x0"][j] % L), "o", color=c, ms=4.5, zorder=4)
        if not np.isnan(Tc[j]):
            ax.plot(*(g["xE"][j, k[j]] % L), "o", mfc="none", mec="k", ms=8, mew=1.2, zorder=5)
        for n in np.where((np.diff(chart[j, :kk], axis=0) != 0).any(-1))[0]:      # the nearest image changes between steps n and n + 1
            e, p = g["xE"][j, n + 1] % L, g["xP"][j, n + 1] % L
            ax.plot(*e, "^", color=c, mec="k", mew=0.7, ms=8, zorder=6); ax.plot(*p, "^", color=c, mec="k", mew=0.7, ms=5, zorder=6)
            for a in np.where(np.diff(chart[j, n:n + 2], axis=0)[0] != 0)[0]:
                if a == 0:
                    ax.plot([e[0], e[0]], [e[1] - 0.22, e[1] + 0.22], color=c, lw=1.0, ls=":", zorder=2)
                else:
                    ax.plot([e[0] - 0.22, e[0] + 0.22], [e[1], e[1]], color=c, lw=1.0, ls=":", zorder=2)
    for cnr in ((0, 0), (L, 0), (0, L), (L, L)):
        ax.plot(*cnr, "s", color="k", ms=8, clip_on=False, zorder=7)
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_yticks([0, 0.5, 1, 1.5, 2]); ax.grid(alpha=0.2)
    ax.set_title("run (init 0, IC 0) on the flat torus $[0, 2)^2$, paths wrap at the edges\n"
                 "evader solid (● start, ○ capture), pursuer dashed (■ start, at the four corners)\n"
                 "grey dashed: cut locus of the pursuer start;  ▲: the nearest pursuer image changes", fontsize=8)


C_ON, C_LATE, C_ESC = "#2a9d8f", "#e76f51", "0.15"      # heads on the optimum, late, not captured


def capture_panel(ax, d0, Tc, cfg, title, free_game=False):
    """Capture time against the initial distance for every head of a grid, coloured by class (on the pure-pursuit
    optimum: T_c <= 1.05 optimum; late; not captured, drawn at t_max), with the number of heads of each class in the
    legend, and on top a histogram of T_c / optimum: the points on the line overlap, the histogram counts them."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    d0, Tc = np.ravel(d0), np.ravel(Tc); opt = (d0 - cfg.eps) / cfg.v_P; n = len(Tc)
    esc = np.isnan(Tc); on = ~esc & (Tc <= 1.05 * opt); late = ~esc & ~on
    lab = lambda txt, m: f"{txt}: {int(m.sum()):,} heads ({100 * m.mean():.1f} %)"                       # noqa: E731
    ax.scatter(d0[on], Tc[on], s=5, color=C_ON, alpha=0.5, linewidths=0)
    ax.scatter(d0[late], Tc[late], s=6, color=C_LATE, alpha=0.7, linewidths=0)
    ax.scatter(d0[esc], np.full(esc.sum(), cfg.t_max), s=14, color=C_ESC, marker="x", linewidths=0.8, alpha=0.7)
    xx = np.linspace(cfg.eps, np.sqrt(2), 50); ax.plot(xx, (xx - cfg.eps) / cfg.v_P, "k-", lw=1.2)
    if free_game:
        ax.plot(xx, (xx - cfg.eps) / (cfg.v_P - cfg.v_E), color="0.6", lw=1, ls="--")
    ax.set_ylim(0, cfg.t_max + 0.15); ax.set_xlim(0.3, 1.45); ax.grid(alpha=0.3); ax.set_ylabel("capture time (× at $t_{max}$: not captured)")
    ax.set_xlabel("initial distance $|\\Delta_0|$\nblack line: pure-pursuit optimum $(|\\Delta_0| - \\varepsilon)/v_P$" + ("; grey dashed: $V^*$ of the free game" if free_game else ""), fontsize=9)
    top = make_axes_locatable(ax).append_axes("top", size="45%", pad=0.5)
    w = 0.05; edges = np.arange(0.95, 4.0 + w / 2, w); ratio = np.clip((Tc / opt)[~esc], None, 4.0 - w / 2)
    cnt, _ = np.histogram(ratio, edges)
    top.bar(edges[:-1], cnt, w, align="edge", color=[C_ON if e < 1.05 - 1e-9 else C_LATE for e in edges[:-1]], lw=0)
    top.bar(4.2, esc.sum(), 0.2, color=C_ESC, lw=0)
    top.axvline(1.05, color="k", lw=0.7, ls=":")
    top.set_yscale("log"); top.set_ylim(0.6, 300 * n); top.set_xlim(0.9, 4.4); top.set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.2]); top.set_xticklabels(["1", "1.5", "2", "2.5", "3", "3.5", "≥ 4", "not\ncapt."], fontsize=7.5)
    top.set_yticks([1, 10, 100, 1000]); top.tick_params(axis="y", labelsize=7.5); top.grid(alpha=0.3); top.set_ylabel("heads", fontsize=8)
    top.set_xlabel("$T_c$ / optimum (bins of 0.05; dotted: 1.05)", fontsize=8, labelpad=1)
    kw = dict(transform=top.transAxes, fontsize=8, va="top", ha="left", fontweight="bold")
    top.text(0.09, 0.96, lab("on the optimum ($T_c \\leq 1.05\\times$)", on), color=C_ON, **kw)
    top.text(0.09, 0.83, lab("late", late), color=C_LATE, **kw)
    top.text(0.09, 0.70, lab("not captured", esc), color=C_ESC, **kw)
    top.set_title(title, fontsize=9)


def overview(name, label, body, base):
    r = json.load(open(os.path.join(RES, name + ".json"))); z = np.load(os.path.join(RES, name + ".npz"))
    cfg = pt.Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in r["config"].items()}); mode = r["mode"]; s = r["summary"]
    g = replay(z, cfg, mode); rec = r["per_run"][0]
    Tc, k = pp.capture_time(g["d"], cfg); n_h = len(Tc)
    cols = plt.get_cmap("tab20").colors
    fig, axes = plt.subplots(2, 4, figsize=(21, 9.5))
    # (a) trajectories on the periodic flat torus
    torus_panel(axes[0, 0], g, cfg)
    D0 = (g["x0"] + cfg.L / 2) % cfg.L - cfg.L / 2
    # (b) pursuer heading against the analytic spiral
    ax = axes[0, 1]
    ang = np.unwrap(np.arctan2(g["uPf"][..., 1], g["uPf"][..., 0]), axis=1)
    d0 = np.linalg.norm(D0, axis=1); phi0 = np.arctan2(D0[:, 1], D0[:, 0]); sg = np.array(rec["sense_played"])
    for j in range(n_h):
        m = g["tf"] <= (cfg.t_max if np.isnan(Tc[j]) else Tc[j])
        rel = np.degrees((ang[j] - phi0[j] + np.pi) % (2 * np.pi) - np.pi + 0 * ang[j])        # initial offset to the line of sight
        rel = np.degrees(np.unwrap(np.radians(rel)))
        ax.plot(g["tf"][m], sg[j] * rel[m] if sg[j] != 0 else rel[m], color=cols[j], lw=1.5)
        ta = np.linspace(0, (d0[j] - cfg.eps) / cfg.v_P, 100)
        ax.plot(ta, np.degrees(cfg.v_E / cfg.v_P * np.log(d0[j] / (d0[j] - cfg.v_P * ta))), color=cols[j], lw=0.9, ls=":")
    ax.set_xlim(0, 1.3); ax.set_ylim(-60, 200); ax.grid(alpha=0.3); ax.set_xlabel("t"); ax.set_ylabel("sense × (pursuer heading − initial line of sight)  [deg]")
    ax.set_title("pursuer heading until capture (solid) against the pure-pursuit spiral\n$(v_E/v_P)\\,\\ln(d_0/(d_0 - v_P t))$ (dotted), same run", fontsize=9)
    # (c) capture times, all runs
    ax = axes[0, 2]
    d0a = np.concatenate([p["d0"] for p in r["per_run"]]); Tca = np.concatenate([[np.nan if v is None else v for v in p["Tc"]] for p in r["per_run"]])
    capture_panel(ax, d0a, Tca, cfg, f"all {s['n_heads']} heads: {100 * s['captured_frac']:.1f} % captured, {s['runs_all_captured']} / {s['n_runs']} runs capture all;\n"
                  f"$T_c$ / pure pursuit = {s['Tc_over_V_perp_captured'][0]:.3f} [{s['Tc_over_V_perp_captured'][1]:.3f}, {s['Tc_over_V_perp_captured'][2]:.3f}]", free_game=True)
    # (d) pursuit error
    ax = axes[0, 3]
    pe = np.concatenate([p["pursuit_error_deg"] for p in r["per_run"]]); ca = np.concatenate([p["captured"] for p in r["per_run"]])
    bins = np.linspace(0, 90, 46)
    ax.hist(np.clip(pe[ca], 0, 90), bins=bins, color=COL[r["variant"]], alpha=0.8, label=f"captured ({int(ca.sum())})")
    if (~ca).any():
        ax.hist(np.clip(pe[~ca], 0, 90), bins=bins, color="k", alpha=0.6, label=f"escaped ({int((~ca).sum())})")
    ax.set_yscale("log"); ax.set_xlabel("mean angle (pursuer heading, line of sight) before capture [deg]"); ax.set_ylabel("heads"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(f"pure-pursuit error per head, median {s['pursuit_error_deg'][0]:.1f}° [{s['pursuit_error_deg'][1]:.1f}, {s['pursuit_error_deg'][2]:.1f}]", fontsize=9)
    # (e) latent in play
    ax = axes[1, 0]
    tmaxplay = np.nanmax(np.where(np.isnan(Tc), cfg.t_max, Tc)); m = g["tf"] <= 1.5
    ax.plot(g["tf"][m], g["HPf"][m], lw=1)
    ax.axvspan(0, min(tmaxplay, 1.5), color="0.93", lw=0, zorder=0)
    for T in Tc[~np.isnan(Tc)]:
        ax.axvline(T, color="0.6", lw=0.5, ymax=0.04)
    ax.set_xlim(0, 1.5); ax.set_xlabel("t"); ax.set_ylabel("latent components $H_k(t)$"); ax.grid(alpha=0.3)
    ax.set_title("pursuer latent, same run; grey = some head still in play, ticks = capture times", fontsize=9)
    # (f) training history
    ax = axes[1, 1]
    it, cf, LP = z["hist_iteration"], z["hist_captured_frac"], z["hist_L_P"]
    ax.fill_between(it, 100 * np.percentile(cf, 25, 1), 100 * np.percentile(cf, 75, 1), color=COL[r["variant"]], alpha=0.25)
    ax.plot(it, 100 * cf.mean(1), color=COL[r["variant"]], lw=1.6, label="heads captured, mean over runs (band: IQR)")
    ax.set_ylim(0, 103); ax.set_xlabel("iteration"); ax.set_ylabel("% of heads captured"); ax.grid(alpha=0.3)
    ax2 = ax.twinx(); ax2.plot(it, np.median(LP, 1), color="#c0392b", lw=1.1, label="$L_P$, median over runs"); ax2.set_ylabel("$L_P$")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax.set_title("training history (100 runs)", fontsize=9)
    # (g) PRs before capture against the baseline of the same body
    ax = axes[1, 2]
    x = np.arange(len(METRICS)); w = 0.38
    bv = [base[body][f"{m}_P"] for m, _ in METRICS]; cv = [s[f"{m}_P_before_capture"] for m, _ in METRICS]
    for off, vals, c, lab in ((-w / 2, bv, COL["baseline"], f"free game, {body} baseline"), (w / 2, cv, COL[r["variant"]], label)):
        ax.bar(x + off, [v[0] for v in vals], w, color=c, label=lab, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], capsize=2, error_kw=dict(lw=0.8))
        for xi, v in zip(x + off, vals):
            ax.text(xi, v[2] + 0.1, f"{v[0]:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in METRICS], fontsize=7.5, rotation=15); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    ax.set_title("pursuer, before capture: median [IQR] over 100 runs", fontsize=9)
    # (h) evader amplitude (learned) or latent spectrum (frozen sense)
    ax = axes[1, 3]
    if mode == "learned":
        for j in range(n_h):
            ax.plot(g["t"][:k[j] + 1], g["amp"][j, :k[j] + 1], color=cols[j], lw=1.3)
        ax.axhline(0, color="k", lw=0.6); ax.set_xlim(0, max(1.3, np.nanmax(np.where(np.isnan(Tc), cfg.t_max, Tc)))); ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("t"); ax.set_ylabel("signed amplitude of $u_E$ along $J\\hat r$"); ax.grid(alpha=0.3)
        ax.set_title(f"evader's choice until capture, same run; ensemble mean |amplitude| {s['evader_amplitude_abs_mean'][0]:.2f},\n"
                     f"{100 * s['evader_heads_with_a_sense_switch_frac']:.0f} % of heads switch sense before capture", fontsize=9)
    else:
        ev = np.array([p["P_before_capture"]["eig_H"] for p in r["per_run"]]); ev = ev / ev.sum(1, keepdims=True)
        ax.semilogy(np.arange(1, ev.shape[1] + 1), np.median(ev, 0), "o-", color=COL[r["variant"]], label=label)
        ax.fill_between(np.arange(1, ev.shape[1] + 1), np.percentile(ev, 25, 0), np.percentile(ev, 75, 0), color=COL[r["variant"]], alpha=0.25)
        ax.set_ylim(1e-6, 1); ax.set_xlabel("principal component of the latent, before capture"); ax.set_ylabel("share of the centred variance"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax.set_title("spectrum of the pursuer's latent before capture (median, IQR)", fontsize=9)
    fig.suptitle(f"Evader forced perpendicular to the line of sight, {label}, {body} body ({cfg.depth} tanh layer{'s' if cfg.depth > 1 else ''}, lr {cfg.lr_P:g}"
                 f"{' / %g' % cfg.lr_E if mode == 'learned' else ''}); truncated loss, 100 runs × 16 heads", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name + "_overview.pdf"), bbox_inches="tight"); plt.close(fig)
    s["capture_classes"] = late_stats(r, z, cfg)
    return s


def main():
    os.makedirs(FIG, exist_ok=True)
    base = baseline_inplay()
    summ = {}
    for v, lab in VARIANTS:
        for b in BODIES:
            if os.path.exists(os.path.join(RES, f"{v}_{b}.json")):
                summ[f"{v}_{b}"] = overview(f"{v}_{b}", lab, b, base); print("overview", v, b, flush=True)
    json.dump({"baseline_before_capture": base, "cases": summ}, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    # ---- summary figure
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    groups = [("baseline", "free game\n(baseline)")] + [(v, l.replace(" ", "\n", 1)) for v, l in VARIANTS]
    for ax, (m, mlab) in zip(axes.ravel(), METRICS):
        for bi, b in enumerate(BODIES):
            for gi, (gk, _) in enumerate(groups):
                v = base[b][f"{m}_P"] if gk == "baseline" else summ.get(f"{gk}_{b}", {}).get(f"{m}_P_before_capture")
                if v is None:
                    continue
                xpos = gi + (bi - 0.5) * 0.38
                ax.bar(xpos, v[0], 0.36, color=COL[gk], alpha=1.0 if b == "D1" else 0.55, hatch=None if b == "D1" else "//",
                       yerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=2, error_kw=dict(lw=0.8))
                ax.text(xpos, v[2] + 0.02 * ax.get_ylim()[1], f"{v[0]:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups], fontsize=8); ax.grid(alpha=0.3, axis="y")
        ax.set_title(f"{mlab}, pursuer, before capture", fontsize=10)
        if m == "gram_pr":
            ax.axhline(2, color="0.3", ls=":", lw=1)
    axes[0, 0].bar([0], [0], color="0.3", label="D1 body (solid)"); axes[0, 0].bar([0], [0], color="0.3", alpha=0.55, hatch="//", label="D4 body (hatched)"); axes[0, 0].legend(fontsize=8)
    fig.suptitle("Pursuer's participation ratios before capture: free game against the three perpendicular-evader variants (median [IQR] over 100 runs)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "summary_pr.pdf"), bbox_inches="tight"); plt.close(fig)
    # ---- table
    f3 = lambda v, n=2: "–" if v is None else f"{v[0]:.{n}f} [{v[1]:.{n}f}, {v[2]:.{n}f}]"   # noqa: E731
    cols = [("free game, D1", None, "D1"), ("free game, D4", None, "D4")] + [(f"{l}, {b}", f"{v}_{b}", b) for v, l in VARIANTS for b in BODIES if f"{v}_{b}" in summ]
    L = ["| | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    def line(lab, fn_case, fn_base):
        L.append(f"| {lab} | " + " | ".join(fn_base(base[c[2]]) if c[1] is None else fn_case(summ[c[1]]) for c in cols) + " |")
    line("heads captured", lambda s: f"{100 * s['captured_frac']:.1f} %", lambda b: f"{100 * b['capture_rate_capturable']:.1f} % of capturable")
    line("runs capturing every head", lambda s: f"{s['runs_all_captured']} / {s['n_runs']}", lambda b: "")
    line("T_c / pure-pursuit optimum", lambda s: f3(s["Tc_over_V_perp_captured"], 3), lambda b: "")
    line("heads captured on the optimum (T_c ≤ 1.05 × optimum)", lambda s: f"{100 * s['capture_classes']['on_optimum_frac']:.1f} %", lambda b: "")
    line("heads captured late", lambda s: f"{100 * s['capture_classes']['late_frac']:.1f} %, T_c / optimum {s['capture_classes']['late']['Tc_over_optimum'][0]:.2f}", lambda b: "")
    line("heads catching the initially nearest image: on optimum / late", lambda s: f"{100 * s['capture_classes']['on_optimum']['catches_the_initially_nearest_image']:.0f} % / {100 * s['capture_classes']['late']['catches_the_initially_nearest_image']:.0f} %", lambda b: "")
    line("image margin m: on optimum, late", lambda s: f"{s['capture_classes']['on_optimum']['image_margin'][0]:.2f}, {s['capture_classes']['late']['image_margin'][0]:.2f}", lambda b: "")
    line("pursuit error (deg)", lambda s: f3(s["pursuit_error_deg"], 1), lambda b: "")
    line("turn before capture (deg), analytic", lambda s: f"{s['abs_turn_deg_captured'][0]:.0f}, {s['abs_turn_analytic_deg'][0]:.0f}", lambda b: "0")
    for m, mlab in METRICS:
        line(f"P: {mlab.replace('$', '')}, before capture", lambda s, m=m: f3(s[f"{m}_P_before_capture"]), lambda b, m=m: f3(b[f"{m}_P"]))
    line("P: Gram PR, whole episode", lambda s: f3(s["gram_pr_P_whole_episode"]), lambda b: f3(b["gram_pr_P_whole"]))
    line("E: mean |amplitude| before capture", lambda s: f3(s["evader_amplitude_abs_mean"]), lambda b: "1 (free heading)")
    line("E: heads switching sense before capture", lambda s: f"{100 * s['evader_heads_with_a_sense_switch_frac']:.0f} %", lambda b: "")
    open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
