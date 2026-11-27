"""Score the feedback-policy grids and draw the figures.

For every results/<policy>_<variant>[_<body>].npz written by run_feedback.py:
  results/<name>.json          ensemble summary and per-run records (game against the pure-pursuit optimum, statistics
                               before capture, the feedback matrix V, ablations of `skip`, the gains of `gain`)
  figs/<name>_overview.pdf     trajectories on the flat torus, capture times, training history, latent, V, and a policy-specific panel
and across cases:
  figs/summary_feedback.pdf    open loop (../) against skip, gain and headless, per evader variant
  summary_feedback.md, .json   the tables of the README

Usage: python3 torch_actor/non_optimal_perp_E_play/feedback/make_figures_feedback.py [--only name1,name2]
"""
import argparse
import itertools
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
import feedback as fb  # noqa: E402
pp, pt = fb.pp, fb.pt
sys.path.insert(0, fb.PERP)
from make_figures import torus_panel, capture_panel  # noqa: E402  (trajectories on the periodic flat torus, as in ../figs)
RES = os.environ.get("FB_RES", os.path.join(HERE, "results")); FIG = os.environ.get("FB_FIG", os.path.join(HERE, "figs"))
VARIANTS = [("same", "same sense"), ("random", "random frozen sense"), ("learned", "learned evader")]
POLICIES = [("skip", "linear skip"), ("gain", "gain head"), ("headless", "headless")]
COL = {"open": "0.55", "skip": "#1f77b4", "gain": "#d62728", "headless": "#9467bd"}
T64 = torch.float64
q3 = lambda v: [float(x) for x in np.nanpercentile(np.asarray(v, float), [50, 25, 75])]   # noqa: E731


def cases():
    out = []
    for v, _ in VARIANTS:
        for p, _ in POLICIES:
            for b in ([None] if p == "headless" else ["D1", "D4"]):
                name = f"{p}_{v}" + ("" if b is None else f"_{b}")
                if os.path.exists(os.path.join(RES, name + ".npz")):
                    out.append((name, p, v, b))
    return out


def load(name):
    z = np.load(os.path.join(RES, name + ".npz")); tr = json.load(open(os.path.join(RES, name + "_train.json")))
    cfg = pt.Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in tr["config"].items()})
    get = lambda pre: {k[2:]: torch.tensor(z[k], dtype=T64) for k in z.files if k.startswith(pre)}   # noqa: E731
    return z, tr, cfg, get("E_"), get("P_")


@torch.no_grad()
def play(policy, cfg, pE, pP, x0, sense, learned, **kw):
    phi = pt.fourier_features(torch.linspace(0, cfg.t_max, cfg.n_t + 1, dtype=T64), cfg.t_max, cfg.K)
    zE = pt.forward_dirs(pE, phi)[2] if learned else None
    xE, xP, uE, uP = fb.rollout_fb(policy, fb.plan(policy, pP, phi), x0, cfg, sense=None if learned else sense, zE=zE, **kw)
    rel = xE - xP; r = pp.min_image(rel, cfg.L); d = torch.linalg.vector_norm(r, dim=-1)
    return dict(xE=xE.numpy(), xP=xP.numpy(), uE=uE.numpy(), uP=uP.numpy(), rel=rel.numpy(), d=d.numpy(), rh=(r / d[..., None].clamp_min(1e-9)).numpy())


@torch.no_grad()
def score(name, policy, variant, bodyname):
    z, tr, cfg, pE, pP = load(name)
    learned = variant == "learned"; R = z["x_E0"].shape[0]
    x0 = torch.tensor(z["x_E0"], dtype=T64); sense = None if learned else torch.tensor(z["sense"][..., None], dtype=T64)
    g = play(policy, cfg, pE, pP, x0, sense, learned)
    Tc, k = pp.capture_time(g["d"], cfg); capt = ~np.isnan(Tc)
    D0 = (z["x_E0"] + cfg.L / 2) % cfg.L - cfg.L / 2; d0 = np.linalg.norm(D0, axis=-1); V_opt = (d0 - cfg.eps) / cfg.v_P
    tg = np.linspace(0, cfg.t_max, cfg.n_t + 1)
    A = tg[None, None, :] <= np.where(capt, Tc, cfg.t_max)[..., None] + 1e-9                     # (R, n_h, T) in play
    speed = np.linalg.norm(g["uP"], axis=-1); udir = g["uP"] / np.clip(speed[..., None], 1e-9, None)
    err = np.degrees(np.arccos(np.clip((udir * g["rh"]).sum(-1), -1, 1)))
    perr = (err * A).sum(-1) / A.sum(-1); mspeed = (speed * A).sum(-1) / A.sum(-1)
    ang = np.unwrap(np.arctan2(udir[..., 1], udir[..., 0]), axis=-1)
    turn = np.degrees(np.take_along_axis(ang, k[..., None], -1)[..., 0] - ang[..., 0])
    chart_end = np.rint(np.take_along_axis(g["rel"], k[..., None, None].repeat(2, -1), 2)[:, :, 0] / cfg.L)
    same_image = (chart_end == np.rint(z["x_E0"] / cfg.L)).all(-1)
    offs = np.array(list(itertools.product([-1, 0, 1], repeat=2))) * cfg.L
    dist = np.sort(np.linalg.norm((z["x_E0"] % cfg.L)[:, :, None, :] + offs[None, None], axis=-1), -1); m = dist[..., 1] - dist[..., 0]
    on = capt & (Tc <= 1.05 * V_opt); late = capt & ~on
    amp = (g["uE"] * np.stack([-g["rh"][..., 1], g["rh"][..., 0]], -1)).sum(-1)
    # latent on a fine grid (not for headless)
    has_body = policy != "headless"
    if has_body:
        fine = 16; tf = np.linspace(0, cfg.t_max, fine * cfg.n_t + 1)
        H = fb.body(pP, pt.fourier_features(torch.tensor(tf), cfg.t_max, cfg.K)).numpy()
        Af = tf[None, None, :] <= np.where(capt, Tc, cfg.t_max)[..., None] + 1e-9
        heads = (pP["W"].reshape(R, cfg.n_h, -1) if "W" in pP else pP["w"]).numpy()
    Vm = pP["V"].numpy() if "V" in pP else None
    recs = []
    for i in range(R):
        st = pp.pr_inplay(udir[i], np.zeros((cfg.n_t + 1, 1)) + 1.0, A[i])
        rec = {"captured_frac": float(capt[i].mean()), "gram_pr": st["gram_pr"], "constancy": st["constancy"], "tpr_U": st["tpr_U"],
               "pursuit_error_deg": float(perr[i].mean()), "speed": float(mspeed[i].mean())}
        if has_body:
            sh = pp.pr_inplay(np.zeros((cfg.n_h, len(tf), 2)), H[i], Af[i])
            rec.update(pr_H=sh["pr_H"], pr_H_unc=sh["pr_H_unc"], H_time_variation=sh["H_time_variation"], head_pr=pp.PR(pp.eig(heads[i] @ heads[i].T)))
        if Vm is not None:
            V = Vm[i]; a, b = V[0, 0] + V[1, 1], V[1, 0] - V[0, 1]
            rec.update(V=V.tolist(), V_angle_deg=float(np.degrees(np.arctan2(b, a))), V_conformality=float(np.hypot(a, b) / (np.sqrt(2) * np.linalg.norm(V) + 1e-12)))
        recs.append(rec)
    s = {"n_runs": R, "captured_frac": float(capt.mean()), "runs_all_captured": int(capt.all(1).sum()),
         "Tc_over_optimum": q3((Tc / V_opt)[capt]), "on_optimum_frac": float(on.mean()), "late_frac": float(late.mean()),
         "late_Tc_over_optimum": q3((Tc / V_opt)[late]) if late.any() else None,
         "late_catching_nearest_image_frac": float(same_image[late].mean()) if late.any() else None,
         "on_optimum_catching_nearest_image_frac": float(same_image[on].mean()) if on.any() else None,
         "image_margin_on_late": [float(np.median(m[on])) if on.any() else None, float(np.median(m[late])) if late.any() else None],
         "pursuit_error_deg": q3(perr), "abs_turn_deg": q3(np.abs(turn[capt])), "pursuer_speed": q3(mspeed),
         "evader_amplitude_abs": float((np.abs(amp) * A).sum() / A.sum()),
         "evader_heads_switching_sense_frac": float(np.mean([[(np.diff(np.sign(amp[i, j, A[i, j]])) != 0).any() for j in range(cfg.n_h)] for i in range(R)]))}
    for key in ("gram_pr", "constancy", "tpr_U", "pr_H", "pr_H_unc", "H_time_variation", "head_pr", "V_angle_deg", "V_conformality"):
        if key in recs[0]:
            s[key] = q3([r[key] for r in recs])
    if Vm is not None:
        ang_V = np.array([r["V_angle_deg"] for r in recs])
        s["V_within_15deg_of_minus_J"] = float((np.abs(ang_V + 90) <= 15).mean()); s["V_within_15deg_of_plus_J"] = float((np.abs(ang_V - 90) <= 15).mean())
    extra = {}
    if policy == "skip":
        for lab, kw in (("open_loop_term_only", dict(use_fb=False)), ("feedback_term_only", dict(use_ol=False))):
            ga = play(policy, cfg, pE, pP, x0, sense, learned, **kw); Ta, _ = pp.capture_time(ga["d"], cfg)
            s[f"ablation_{lab}_captured_frac"] = float((~np.isnan(Ta)).mean())
            s[f"ablation_{lab}_Tc_over_optimum"] = q3((Ta / V_opt)[~np.isnan(Ta)]) if (~np.isnan(Ta)).any() else None
        phi = pt.fourier_features(torch.linspace(0, cfg.t_max, cfg.n_t + 1, dtype=T64), cfg.t_max, cfg.K)
        ol = torch.einsum("rjab,rtb->rjta", pP["W"], fb.body(pP, phi)).numpy(); fbk = np.einsum("rab,rjtb->rjta", Vm, g["uE"])
        e_ol, e_fb = (ol ** 2).sum(-1), (fbk ** 2).sum(-1)
        share = ((e_fb / (e_fb + e_ol + 1e-12)) * A).sum((1, 2)) / A.sum((1, 2))
        s["feedback_share_of_z"] = q3(share); extra["share"] = share
    if policy == "gain":
        phi = pt.fourier_features(torch.linspace(0, cfg.t_max, cfg.n_t + 1, dtype=T64), cfg.t_max, cfg.K)
        gain = np.tanh(torch.einsum("rjb,rtb->rjt", pP["w"], fb.body(pP, phi)).numpy())
        sg = np.sign((gain * A).sum(-1))
        s["gain_abs_mean"] = float((np.abs(gain) * A).sum() / A.sum())
        s["gain_heads_changing_sign_frac"] = float(np.mean([[(np.diff(np.sign(gain[i, j, A[i, j]])) != 0).any() for j in range(cfg.n_h)] for i in range(R)]))
        if not learned:                                           # does sign(gain) x orientation of V reproduce the sense?
            orient = np.sign(-np.sin(np.radians([r["V_angle_deg"] for r in recs])))[:, None]     # +1 when V ~ -J
            s["gain_sign_equals_sense_frac"] = float((sg * orient == z["sense"]).mean())
        extra["gain"] = gain
    json.dump({"name": name, "policy": policy, "variant": variant, "body": bodyname, "config": tr["config"], "seconds": tr["seconds"],
               "summary": s, "per_run": recs}, open(os.path.join(RES, name + ".json"), "w"))
    return s, dict(z=z, cfg=cfg, g=g, Tc=Tc, k=k, capt=capt, d0=d0, D0=D0, V_opt=V_opt, perr=perr, recs=recs, H=H if has_body else None,
                   tf=tf if has_body else None, A=A, amp=amp, **extra)


def V_panel(fig, ax, angV, conf, capfrac):
    """The learned feedback matrix V, one point per run: rotation angle against conformality, with a histogram of
    each on the margins (the points overlap) and the number of runs within 15 deg of -J and of +J."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    sc = ax.scatter(angV, conf, c=capfrac, cmap="viridis", vmin=0.5, vmax=1, s=22, alpha=0.8, zorder=3)
    div = make_axes_locatable(ax); top = div.append_axes("top", size="28%", pad=0.08, sharex=ax); right = div.append_axes("right", size="22%", pad=0.08, sharey=ax)
    cax = div.append_axes("right", size="4%", pad=0.12); fig.colorbar(sc, cax=cax, label="heads captured in the run")
    top.hist(angV, bins=np.arange(-180, 181, 5), color="0.35"); right.hist(conf, bins=np.arange(0, 1.0001, 0.02), orientation="horizontal", color="0.35")
    for a0, nm, ha in ((-90, "$-J$", "right"), (90, "$+J$", "left")):
        nin = int((np.abs(angV - a0) <= 15).sum())
        for A in (ax, top):
            A.axvspan(a0 - 15, a0 + 15, color="#f4d35e", alpha=0.35, lw=0, zorder=0); A.axvline(a0, color="0.4", ls=":", lw=1)
        top.text(-176 if ha == "right" else 176, 0.96, f"{nin} runs within 15° of {nm}", transform=top.get_xaxis_transform(), fontsize=7.5, va="top",
                 ha="left" if ha == "right" else "right", fontweight="bold")
    top.set_ylim(0, 1.4 * top.get_ylim()[1])
    n98 = int((conf > 0.98).sum()); right.text(0.95, 0.93, f"{n98} runs\nabove\n0.98", transform=right.transAxes, fontsize=8, va="top", ha="right", fontweight="bold")
    ax.set_xlim(-180, 180); ax.set_ylim(0, 1.03); ax.set_xticks(range(-180, 181, 90)); ax.grid(alpha=0.3)
    ax.set_xlabel("rotation angle of $V$ [deg]  (pure pursuit: $-J$, −90°)"); ax.set_ylabel("conformality of $V$ (1 = rotation × scale)")
    top.tick_params(labelbottom=False, labelsize=7.5); right.tick_params(labelleft=False, labelsize=7.5); top.set_ylabel("runs", fontsize=8); right.set_xlabel("runs", fontsize=8); top.grid(alpha=0.3); right.grid(alpha=0.3)
    right.set_xlim(0, len(angV)); right.set_xticks([len(angV) // 2, len(angV)])
    top.set_title(f"the learned $V$, one point per run ({len(angV)} runs)\nyellow: within 15° of $\\pm J$; histograms in bins of 5° and 0.02", fontsize=9)


def overview(name, policy, variant, bodyname, s, e):
    cfg, g, Tc, k = e["cfg"], e["g"], e["Tc"], e["k"]; cols = plt.get_cmap("tab20").colors; c = COL[policy]
    plab, vlab = dict(POLICIES)[policy], dict(VARIANTS)[variant]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    torus_panel(axes[0, 0], dict(xE=g["xE"][0], xP=g["xP"][0], d=g["d"][0], x0=e["z"]["x_E0"][0]), cfg)
    capture_panel(axes[0, 1], e["d0"], Tc, cfg, f"{100 * s['captured_frac']:.1f} % captured, {s['runs_all_captured']} / {s['n_runs']} runs capture all; $T_c$ / optimum {s['Tc_over_optimum'][0]:.3f} "
                  f"[{s['Tc_over_optimum'][1]:.3f}, {s['Tc_over_optimum'][2]:.3f}]; pursuit error {s['pursuit_error_deg'][0]:.1f}°")
    ax = axes[0, 2]; z = e["z"]; it, cf, LP = z["hist_iteration"], z["hist_captured_frac"], z["hist_L_P"]
    ax.fill_between(it, 100 * np.percentile(cf, 25, 1), 100 * np.percentile(cf, 75, 1), color=c, alpha=0.25); ax.plot(it, 100 * cf.mean(1), color=c, lw=1.6, label="heads captured, mean (band: IQR)")
    ax.set_ylim(0, 103); ax.set_xlabel("iteration"); ax.set_ylabel("% of heads captured"); ax.grid(alpha=0.3)
    ax2 = ax.twinx(); ax2.plot(it, np.median(LP, 1), color="k", lw=1.0, label="$L_P$, median"); ax2.set_ylabel("$L_P$")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right"); ax.set_title("training history (100 runs)", fontsize=9)
    ax = axes[1, 0]
    if e["H"] is not None:
        mm = e["tf"] <= 1.5; ax.plot(e["tf"][mm], e["H"][0][mm], lw=1); ax.set_xlim(0, 1.5); ax.set_xlabel("t"); ax.set_ylabel("latent components $H_k(t)$"); ax.grid(alpha=0.3)
        ax.axvspan(0, min(np.nanmax(np.where(e["capt"][0], Tc[0], cfg.t_max)), 1.5), color="0.93", lw=0, zorder=0)
        ax.set_title(f"pursuer latent, same run (grey: some head in play); ensemble PR($H$) unc {s['pr_H_unc'][0]:.2f}, centred {s['pr_H'][0]:.2f},\n"
                     f"time variation {100 * s['H_time_variation'][0]:.0f} % of the second moment; rank of the heads (PR) {s['head_pr'][0]:.2f}", fontsize=9)
    else:
        ax.hist(e["perr"].ravel(), bins=np.linspace(0, 90, 46), color=c); ax.set_yscale("log"); ax.set_xlabel("mean pursuit error before capture [deg]"); ax.set_ylabel("heads"); ax.grid(alpha=0.3)
        ax.set_title("pursuit error per head (no body in this policy)", fontsize=9)
    V_panel(fig, axes[1, 1], np.array([r["V_angle_deg"] for r in e["recs"]]), np.array([r["V_conformality"] for r in e["recs"]]), [r["captured_frac"] for r in e["recs"]])
    ax = axes[1, 2]
    if policy == "skip":
        vals = [s["captured_frac"], s["ablation_open_loop_term_only_captured_frac"], s["ablation_feedback_term_only_captured_frac"]]
        ax.bar([0, 1, 2], [100 * v for v in vals], color=[c, "0.55", "#17becf"])
        for xi, v in enumerate(vals):
            ax.text(xi, 100 * v + 1.5, f"{100 * v:.1f} %", ha="center", fontsize=9)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["full policy", "open-loop term only\n($V$ = 0)", "feedback term only\n($W_j H$ = 0)"]); ax.set_ylim(0, 112); ax.set_ylabel("% of heads captured"); ax.grid(alpha=0.3, axis="y")
        ax.set_title(f"ablations; feedback share of $|z|^2$ before capture {100 * s['feedback_share_of_z'][0]:.0f} % [{100 * s['feedback_share_of_z'][1]:.0f}, {100 * s['feedback_share_of_z'][2]:.0f}]", fontsize=9)
    elif policy == "gain":
        tg = np.linspace(0, cfg.t_max, cfg.n_t + 1)
        for j in range(cfg.n_h):
            ax.plot(tg[:k[0, j] + 1], e["gain"][0, j, :k[0, j] + 1], color=cols[j], lw=1.4, ls="-" if (variant == "learned" or z["sense"][0, j] > 0) else "--")
        ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-1.05, 1.05); ax.set_xlim(0, 1.3); ax.set_xlabel("t"); ax.set_ylabel("gain $\\tanh(w_j \\cdot H(t))$ until capture"); ax.grid(alpha=0.3)
        extra = "" if variant == "learned" else f"; sign(gain) × orientation of $V$ = sense for {100 * s['gain_sign_equals_sense_frac']:.1f} % of heads"
        ax.set_title(f"the heads' gains, same run (dashed: sense −1); mean |gain| {s['gain_abs_mean']:.2f},\n{100 * s['gain_heads_changing_sign_frac']:.0f} % of heads change sign before capture{extra}", fontsize=9)
    else:
        tg = np.linspace(0, cfg.t_max, cfg.n_t + 1)
        for j in range(cfg.n_h):
            ax.plot(tg[:k[0, j] + 1], e["amp"][0, j, :k[0, j] + 1], color=cols[j], lw=1.3)
        ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-1.05, 1.05); ax.set_xlim(0, max(1.3, float(np.nanmax(np.where(e["capt"][0], Tc[0], 1.3))))); ax.set_xlabel("t"); ax.set_ylabel("evader: signed amplitude along $J\\hat r$"); ax.grid(alpha=0.3)
        ax.set_title(f"the evader until capture, same run; mean |amplitude| {s['evader_amplitude_abs']:.2f}, {100 * s['evader_heads_switching_sense_frac']:.0f} % of heads switch sense", fontsize=9)
    fig.suptitle(f"Feedback on the evader's velocity direction: {plab} policy, {vlab}" + ("" if bodyname is None else f", {bodyname} body") + "; truncated loss, 100 runs × 16 heads", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name + "_overview.pdf"), bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    todo = [c for c in cases() if a.only is None or c[0] in a.only.split(",")]
    for name, p, v, b in todo:
        s, e = score(name, p, v, b); overview(name, p, v, b, s, e); print("scored", name, f"captured {100 * s['captured_frac']:.1f} %", flush=True)
    # ---- summary across every scored case, with the open-loop grids of ../ as the reference
    S = {c[0]: json.load(open(os.path.join(RES, c[0] + ".json")))["summary"] for c in cases() if os.path.exists(os.path.join(RES, c[0] + ".json"))}
    ol = json.load(open(os.path.join(fb.PERP, "summary.json")))["cases"]
    def ref(v, b, key):
        o = ol[f"{v}_{b}"]
        return {"captured_frac": o["captured_frac"], "Tc_over_optimum": o["Tc_over_V_perp_captured"], "on_optimum_frac": o["capture_classes"]["on_optimum_frac"],
                "late_frac": o["capture_classes"]["late_frac"], "pursuit_error_deg": o["pursuit_error_deg"], "gram_pr": o["gram_pr_P_before_capture"],
                "constancy": o["constancy_P_before_capture"], "pr_H_unc": o["pr_H_unc_P_before_capture"], "pr_H": o["pr_H_P_before_capture"],
                "H_time_variation": o["H_time_variation_P_before_capture"]}.get(key)
    json.dump(S, open(os.path.join(HERE, "summary_feedback.json"), "w"), indent=1)
    panels = [("captured_frac", "heads captured", 100, "%"), ("on_optimum_frac", "heads on the optimum ($T_c \\leq 1.05\\times$)", 100, "%"), ("Tc_over_optimum", "$T_c$ / optimum (median)", 1, ""),
              ("constancy", "constancy $\\eta$ before capture", 1, ""), ("pr_H_unc", "PR($H$) uncentred before capture", 1, ""), ("H_time_variation", "latent time variation", 100, "%")]
    fig, axes = plt.subplots(len(panels), 3, figsize=(17, 3.3 * len(panels)))
    groups = [("open", "open loop\n(point 2)")] + [(p, l.replace(" ", "\n")) for p, l in POLICIES]
    for ci, (v, vlab) in enumerate(VARIANTS):
        for ri, (key, lab, scale, unit) in enumerate(panels):
            ax = axes[ri, ci]
            for gi, (gk, _) in enumerate(groups):
                for bi, b in enumerate(["D1", "D4"]):
                    if gk == "headless":
                        if bi: continue
                        val = S.get(f"headless_{v}", {}).get(key); xpos, wdt, hatch, alpha = gi, 0.5, None, 1.0
                    else:
                        val = ref(v, b, key) if gk == "open" else S.get(f"{gk}_{v}_{b}", {}).get(key)
                        xpos, wdt, hatch, alpha = gi + (bi - 0.5) * 0.38, 0.36, (None if b == "D1" else "//"), (1.0 if b == "D1" else 0.55)
                    if val is None: continue
                    med = val[0] if isinstance(val, list) else val
                    yerr = [[(val[0] - val[1]) * scale], [(val[2] - val[0]) * scale]] if isinstance(val, list) else None
                    ax.bar(xpos, med * scale, wdt, color=COL[gk], hatch=hatch, alpha=alpha, yerr=yerr, capsize=2, error_kw=dict(lw=0.8))
                    ax.text(xpos, (val[2] if isinstance(val, list) else med) * scale, f"{med * scale:.{0 if scale == 100 else 2}f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(range(len(groups))); ax.set_xticklabels([g_[1] for g_ in groups], fontsize=8); ax.grid(alpha=0.3, axis="y")
            ax.set_title(f"{vlab}: {lab}", fontsize=9.5)
            if key == "Tc_over_optimum": ax.set_ylim(0.95, None); ax.axhline(1, color="0.3", ls=":", lw=1)
    axes[0, 0].bar([0], [0], color="0.3", label="D1 body (solid)"); axes[0, 0].bar([0], [0], color="0.3", alpha=0.55, hatch="//", label="D4 body (hatched)"); axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Pursuer told the evader's velocity direction: open loop against linear skip, gain head and headless feedback, for the three perpendicular evaders (median [IQR] over 100 runs)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(os.path.join(FIG, "summary_feedback.pdf"), bbox_inches="tight"); plt.close(fig)
    # ---- tables
    f3 = lambda v, n=2: "–" if v is None else (f"{v[0]:.{n}f}" if isinstance(v, list) else f"{v:.{n}f}")   # noqa: E731
    pc = lambda v: "–" if v is None else f"{100 * v:.1f} %"                                                    # noqa: E731
    L = []
    for v, vlab in VARIANTS:
        colsn = [("open D1", ("open", "D1")), ("open D4", ("open", "D4"))] + [(f"{p} {b}" if b else p, (p, b)) for p, _ in POLICIES for b in ([None] if p == "headless" else ["D1", "D4"])]
        get = lambda pk, key: ref(v, pk[1], key) if pk[0] == "open" else S.get(f"{pk[0]}_{v}" + ("" if pk[1] is None else f"_{pk[1]}"), {}).get(key)   # noqa: E731
        L += [f"### {vlab}\n", "| | " + " | ".join(c_[0] for c_ in colsn) + " |", "|---|" + "---|" * len(colsn)]
        rows = [("heads captured", "captured_frac", pc), ("heads on the optimum", "on_optimum_frac", pc), ("heads late", "late_frac", pc), ("T_c / optimum", "Tc_over_optimum", lambda x: f3(x, 3)),
                ("pursuit error (deg)", "pursuit_error_deg", lambda x: f3(x, 1)), ("Gram PR", "gram_pr", f3), ("constancy η", "constancy", f3), ("PR(H) uncentred", "pr_H_unc", f3),
                ("PR(H) centred", "pr_H", f3), ("latent time variation", "H_time_variation", lambda x: "–" if x is None else f"{100 * x[0]:.0f} %"), ("rank of the heads (PR)", "head_pr", f3),
                ("V rotation angle (deg)", "V_angle_deg", lambda x: f3(x, 0)), ("V within 15° of −J", "V_within_15deg_of_minus_J", pc), ("V within 15° of +J", "V_within_15deg_of_plus_J", pc),
                ("skip: captured with V = 0", "ablation_open_loop_term_only_captured_frac", pc), ("skip: captured with W H = 0", "ablation_feedback_term_only_captured_frac", pc),
                ("skip: feedback share of |z|²", "feedback_share_of_z", lambda x: "–" if x is None else f"{100 * x[0]:.0f} %"), ("gain: mean |gain|", "gain_abs_mean", f3),
                ("gain: sign = sense", "gain_sign_equals_sense_frac", pc), ("gain: heads changing sign", "gain_heads_changing_sign_frac", pc), ("pursuer speed / v_P (median head)", "pursuer_speed", f3),
                ("evader heads switching sense", "evader_heads_switching_sense_frac", pc)]
        for lab, key, fmt in rows:
            L.append(f"| {lab} | " + " | ".join(fmt(get(c_[1], key)) for c_ in colsn) + " |")
        L.append("")
    open(os.path.join(HERE, "summary_feedback.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
