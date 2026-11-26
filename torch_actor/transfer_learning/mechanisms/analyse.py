"""Two mechanisms of transfer learning on T^2, tested on the snapshots of snapshots.py.

H4  "The D1 body transfers better than the D4 body because the frozen D4 latent is constant in time: a new head can
     only be a straight line, so a wrong choice of periodic image cannot be corrected by turning."
H5  "Transfer fails near the cut locus because the gradient is ambiguous there."

Outputs: summary.json, summary.md, figs/H4_turning.pdf, figs/H5_gradient.pdf.
Usage: python3 torch_actor/transfer_learning/mechanisms/analyse.py     (after snapshots.py)
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import heads as hd  # noqa: E402
import snapshots as sn  # noqa: E402

HERE = hd.HERE; FIG = os.path.join(HERE, "figs")
STYLE = {"D1": dict(color="#1f77b4", ls="-"), "D1_protD4": dict(color="#1f77b4", ls="--"), "D4": dict(color="#d62728", ls="-"),
         "D4_protD1": dict(color="#d62728", ls="--"), "D1const": dict(color="k", ls="-")}
SHORT = {"D1": "D1 body\n(benchmark)", "D1_protD4": "D1 body,\nD4 protocol", "D4": "D4 body\n(benchmark)", "D4_protD1": "D4 body,\nD1 protocol",
         "D1const": "D1 body,\nlatent frozen\nin time"}
C_RIGHT, C_WRONG = "#1f77b4", "#ff7f0e"
EX_H4 = 285            # an IC (0.53, 1.84) away from the cut locus (m = 0.92): fixed on D1, not on the constant-heading bodies
EX_STUCK = 379        # (0.72, 1.72), m = 0.54: a D1 head that ends on a wrong image
EX_FREE, EX_FREE_IT = 194, 350   # (0.41, 0.16), m = 1.17: on a wrong image at iteration 350, on the right one from 750
q3 = lambda v: [float(x) for x in np.percentile(np.asarray(v, float), [50, 25, 75])] if len(v) else None   # noqa: E731


def wrapped(x, L):
    xm = x % L
    return np.split(xm, np.where(np.abs(np.diff(xm, axis=0)).max(1) > L / 2)[0] + 1)


def s_start(g):
    """Index of the snapshot at the start of self-play (end of the warm-up, or the initialisation)."""
    return int(np.where(g["phase"] == "selfplay")[0][0]) - 1


# ------------------------------------------------------------------ numbers
def summarise(G):
    out = {}
    for case, g in G.items():
        cap = g["cap"]; R, C = g["right"][:, cap], g["captured"][:, cap]; m = g["m"][cap]; s0 = s_start(g); S = len(g["step"])
        ch = (g["image"][1:] != g["image"][:-1]).any(-1)[:, cap]
        it_last = g["iteration"][np.where(ch.any(0), S - 1 - ch[::-1].argmax(0), 0)]
        sp = np.where((g["phase"][:-1] == "selfplay") & (g["iteration"][:-1] >= 50))[0]          # snapshots s with a successor
        wrong_now = ~R[sp]; fixed_next = wrong_now & R[sp + 1]; stays = wrong_now & ~R[sp + 1]
        turn = g["turnP"][:, cap][sp]
        tv = lambda H: float(1 - (H.mean(0) ** 2).sum() / (H ** 2).sum(1).mean())                # noqa: E731
        stuck = ~R[-1] & ~C[-1]
        out[case] = {
            "label": sn.CASES[case]["label"], "n_capturable": int(cap.sum()), "latent_time_variation_P": tv(g["HP"]), "latent_time_variation_E": tv(g["HE"]),
            "final_right_image_frac": float(R[-1].mean()), "final_captured_capturable": float(C[-1].mean()),
            "final_captured_uncapturable": float(g["captured"][-1][~cap].mean()),
            "final_classes": {"right_captured": int((R[-1] & C[-1]).sum()), "right_escaped": int((R[-1] & ~C[-1]).sum()),
                              "wrong_captured": int((~R[-1] & C[-1]).sum()), "wrong_escaped": int(stuck.sum())},
            "wrong_at_start_of_selfplay": int((~R[s0]).sum()), "of_those_right_at_the_end": float((~R[s0] & R[-1]).sum() / max((~R[s0]).sum(), 1)),
            "right_at_start_of_selfplay_still_right": float((R[s0] & R[-1]).sum() / max(R[s0].sum(), 1)),
            "heads_settled_by_iteration": {str(x): float((it_last <= x).mean()) for x in (500, 3500, 7000, 10500)},
            "image_changes_in_last_500_iterations": int(ch[-1].sum()),
            "turn_deg_of_wrong_heads_fixed_at_next_snapshot": q3(turn[fixed_next]), "turn_deg_of_wrong_heads_not_fixed_at_next_snapshot": q3(turn[stays]),
            "n_fix_events": int(fixed_next.sum()),
            "m_of_wrong_escaped_heads_min_max": [float(m[stuck].min()), float(m[stuck].max())] if stuck.any() else None,
            "m_max_of_any_wrong_head": float(m[~R[-1]].max()) if (~R[-1]).any() else None,
            "right_frac_by_m": {f"{lo}-{hi}": [float(R[-1][(m >= lo) & (m < hi)].mean()), int(((m >= lo) & (m < hi)).sum())]
                                for lo, hi in ((0.2, 0.4), (0.4, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0), (1.0, 1.2), (1.2, 2.1))},
        }
    return out


def switch_time_table(G):
    """For every capturable head that ends on a wrong image without being captured: the measured share of the episode
    during which the right image is the nearest one, against the prediction m / (2 dv t_max) of a chase from behind."""
    rows = {}
    for case, g in G.items():
        cfg = g["cfg"]; sel = np.where(g["cap"] & ~g["right"][-1] & ~g["captured"][-1])[0]
        f = hd.forces(hd.headings(g["WE"][-1][sel], g["HE"]), hd.headings(g["WP"][-1][sel], g["HP"]), g["x0"][sel], cfg)
        rows[case] = dict(m=g["m"][sel], share=f["right_t"].mean(-1), pred=np.minimum(g["m"][sel] / (2 * (cfg.v_P - cfg.v_E) * cfg.t_max), 1.0))
    return rows


# ------------------------------------------------------------------ figure H4
def torus_axes(ax, L=2.0):
    ax.axvline(L / 2, color="0.6", lw=0.8, ls=(0, (6, 4)), zorder=1); ax.axhline(L / 2, color="0.6", lw=0.8, ls=(0, (6, 4)), zorder=1)
    for c in ((0, 0), (L, 0), (0, L), (L, L)):
        ax.plot(*c, "s", color="k", ms=8, clip_on=False, zorder=7)
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1, 1.5, 2]); ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.grid(alpha=0.2); ax.set_xlabel("x"); ax.set_ylabel("y")


def head_paths(g, s, j):
    cfg = g["cfg"]
    xE, xP = hd.paths(hd.headings(g["WE"][s][j:j + 1], g["HE"]), hd.headings(g["WP"][s][j:j + 1], g["HP"]), g["x0"][j:j + 1], cfg)
    d = np.linalg.norm((xE - xP + cfg.L / 2) % cfg.L - cfg.L / 2, axis=-1)[0]; hit = d <= cfg.eps
    return xE[0], xP[0], (int(hit.argmax()) if hit.any() else cfg.n_t)


def panel_history(ax, g, j, title, its=(0, 100, 350, 750, 1500, 3500, 14000)):
    """The pursuer's path of head j at successive moments of the training, on the flat torus (cut at capture)."""
    cm = plt.get_cmap("viridis"); torus_axes(ax); hs = []
    idx = [s_start(g)] + [int(np.where(g["iteration"] == it)[0][0]) for it in its[1:]]
    for n, s in enumerate(idx):
        xE, xP, k = head_paths(g, s, j); c = cm(n / (len(idx) - 1)); ok = bool(g["right"][s][j])
        for seg in wrapped(xP[:k + 1], 2.0):
            ax.plot(seg[:, 0], seg[:, 1], color=c, lw=1.7, ls="-" if ok else (0, (3, 2)), zorder=3)
        if g["captured"][s][j]:
            ax.plot(*(xP[k] % 2.0), "o", mfc="none", mec=c, ms=8, mew=1.4, zorder=5)
        if n == len(idx) - 1:
            for seg in wrapped(xE[:k + 1], 2.0):
                ax.plot(seg[:, 0], seg[:, 1], color="0.35", lw=1.2, zorder=2)
        hs.append(Line2D([], [], color=c, lw=1.7, ls="-" if ok else (0, (3, 2)), label=("start of self-play" if n == 0 else f"iteration {its[n]:,}") + ("" if ok else "  (wrong image)")))
    ax.plot(*(g["x0"][j] % 2.0), "*", color="k", ms=13, zorder=6)
    ax.legend(handles=hs, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, handlelength=2.6)
    ax.set_title(title, fontsize=9)


def figure_H4(G, S):
    fig = plt.figure(figsize=(17.5, 11.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.12], hspace=0.5, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    for case, g in G.items():
        ax.plot(g["step"] + 1, 100 * g["right"][:, g["cap"]].mean(1), lw=1.8, label=sn.CASES[case]["label"].replace(" (benchmark)", ""), **STYLE[case])
    ax.set_xscale("log"); ax.set_xlabel("gradient step + 1"); ax.set_ylabel("% of the 616 capturable heads whose pursuer\ngoes for the right (nearest) image"); ax.grid(alpha=0.3)
    ax.set_ylim(0, 100); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("(a) who finds the right image, during the transfer", fontsize=9.5)
    ax = fig.add_subplot(gs[0, 1]); cases = list(G); x = np.arange(len(cases))
    v1 = [100 * S[c]["final_right_image_frac"] for c in cases]; v2 = [100 * S[c]["of_those_right_at_the_end"] for c in cases]
    b1 = ax.bar(x - 0.2, v1, 0.38, color=[STYLE[c]["color"] for c in cases], label="on the right image at the end")
    b2 = ax.bar(x + 0.2, v2, 0.38, color=[STYLE[c]["color"] for c in cases], alpha=0.45, hatch="//", label="wrong at the start of self-play, right at the end")
    for b, v in list(zip(b1, v1)) + list(zip(b2, v2)):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[c] for c in cases], fontsize=7.5); ax.set_ylim(0, 108); ax.set_ylabel("% of heads"); ax.grid(alpha=0.3, axis="y")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="0.4"), plt.Rectangle((0, 0), 1, 1, color="0.4", alpha=0.45, hatch="//")],
              labels=["on the right image at the end", "wrong at the start of self-play → right at the end"], fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    ax.set_title("(b) the body decides, not the protocol; without time variation\nthe D1 body loses its advantage", fontsize=9.5)
    ax = fig.add_subplot(gs[0, 2])
    for case in ("D1", "D4"):
        g = G[case]; cap = g["cap"]; R = g["right"][:, cap]; turn = g["turnP"][:, cap]
        sp = np.where((g["phase"][:-1] == "selfplay"))[0]; fx = (~R[sp]) & R[sp + 1]; ot = ~fx
        med = lambda sel: np.array([np.median(turn[s][sel[i]]) if sel[i].sum() >= 3 else np.nan for i, s in enumerate(sp)])   # noqa: E731
        ax.plot(g["iteration"][sp] + 1, med(fx) + 0.1, "o-", ms=3.5, lw=1.4, color=STYLE[case]["color"], label=f"{SHORT[case].splitlines()[0]}: heads corrected at the next snapshot")
        ax.plot(g["iteration"][sp] + 1, med(ot) + 0.1, lw=1.0, ls=":", color=STYLE[case]["color"], label=f"{SHORT[case].splitlines()[0]}: all other heads")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("self-play iteration + 1"); ax.set_ylabel("total turn of the pursuer's heading before capture\n(median, degrees, + 0.1)")
    ax.grid(alpha=0.3); ax.set_ylim(0.5, 1000); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, columnspacing=1.0, handlelength=1.6)
    ax.set_title("(c) on D1 a head is curved when it corrects its image; on D4 it is a straight\nline at all times (with the frozen D1 latent the turn is exactly 0)", fontsize=9.5)
    j = EX_H4
    for col, case in enumerate(("D1", "D4", "D1const")):
        g = G[case]
        panel_history(fig.add_subplot(gs[1, col]), g, j, f"({'def'[col]}) {sn.CASES[case]['label'].replace(' (benchmark)', '')}\n"
                      f"the pursuer's path of the head with the evader ★ at ({g['x0'][j][0]:.2f}, {g['x0'][j][1]:.2f}), m = {g['m'][j]:.2f}")
    fig.suptitle("H4. Transfer learning on $T^2$, 1,024 new heads on a frozen body: can a head correct a wrong choice of periodic image?\n"
                 "bottom row: one head during the transfer; dashed paths go for a wrong image, solid ones for the right one; ○ capture; grey: the evader's final path; ■ the pursuer's start", fontsize=11)
    fig.savefig(os.path.join(FIG, "H4_turning.pdf"), bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------ figure H5
def panel_pull(ax, g, s, j, title, every=3):
    """One head on the flat torus with the pull of the loss on the pursuer's path: at each time the arrow is
    -dL_P/dx_P(t), which points along the shortest way from the pursuer to the evader at that time."""
    cfg = g["cfg"]; torus_axes(ax)
    f = hd.forces(hd.headings(g["WE"][s][j:j + 1], g["HE"]), hd.headings(g["WP"][s][j:j + 1], g["HP"]), g["x0"][j:j + 1], cfg)
    xE, xP, F, rt = f["xE"][0], f["xP"][0], f["F"][0], f["right_t"][0]
    d = np.linalg.norm((xE - xP + 1) % 2 - 1, axis=-1); k = int((d <= cfg.eps).argmax()) if (d <= cfg.eps).any() else cfg.n_t
    for seg in wrapped(xE[:k + 1], 2.0):
        ax.plot(seg[:, 0], seg[:, 1], color="0.3", lw=1.6, zorder=3)
    for seg in wrapped(xP[:k + 1], 2.0):
        ax.plot(seg[:, 0], seg[:, 1], color="0.3", lw=1.2, ls="--", zorder=3)
    ax.plot(*(g["x0"][j] % 2.0), "*", color="k", ms=13, zorder=6)
    pos = lambda n: (xP[1] % 2.0 - (xP[1] - xP[0])) if n == 0 else xP[n] % 2.0          # noqa: E731  t = 0: the corner the path leaves from
    for n in range(0, k + 1, every):
        u = F[n] / max(np.linalg.norm(F[n]), 1e-30)
        ax.annotate("", xy=pos(n) + 0.17 * u, xytext=pos(n), arrowprops=dict(arrowstyle="-|>", color=C_RIGHT if rt[n] else C_WRONG, lw=1.5), zorder=5, annotation_clip=False)
    for n in (0, k // 2, k):
        for p, dy in ((pos(n), -0.1), (xE[n] % 2.0, 0.05)):
            ax.plot(*p, "o", color="0.1", ms=3.5, zorder=6); ax.text(p[0] + 0.03, p[1] + dy, f"t = {n * cfg.t_max / cfg.n_t:.1f}", fontsize=7, color="0.15", zorder=6)
    ax.legend(handles=[Line2D([], [], color="0.3", lw=1.6, label="evader (★ start)"), Line2D([], [], color="0.3", lw=1.2, ls="--", label="pursuer (■ start)"),
                       Line2D([], [], color=C_RIGHT, lw=2, label="pull of the loss: shortest way is to the right image"),
                       Line2D([], [], color=C_WRONG, lw=2, label="pull of the loss: shortest way is to a wrong image")], fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
    ax.set_title(title, fontsize=9)
    return f


def figure_H5(G, S, T):
    g = G["D1"]; cfg = g["cfg"]; dv = cfg.v_P - cfg.v_E; mstar = dv * cfg.t_max
    fig = plt.figure(figsize=(17.5, 12.0)); gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.3)
    j = EX_STUCK
    f = panel_pull(fig.add_subplot(gs[0, 0]), g, len(g["step"]) - 1, j,
                   f"(a) near the cut locus (m = {g['m'][j]:.2f}): a D1 head that stays\non the wrong image (end of the transfer)")
    ax = fig.add_subplot(gs[0, 1]); t = np.linspace(0, cfg.t_max, cfg.n_t + 1)
    D = f["xE"][0] - f["xP"][0]; img0 = g["image0"][j]; imgc = g["image"][-1][j]
    dA = np.linalg.norm(D - img0 * cfg.L, axis=-1); dB = np.linalg.norm(D - imgc * cfg.L, axis=-1)
    ax.plot(t, dA, color=C_RIGHT, lw=1.8, label="distance to the evader the right way (nearest image at t = 0)")
    ax.plot(t, dB, color=C_WRONG, lw=1.8, label="distance the way the pursuer is going (the image it chases)")
    ax.plot(t, np.minimum(dA, dB), color="k", lw=4, alpha=0.25, label="what the loss measures: the shorter of the two")
    ts = g["m"][j] / (2 * dv); ax.axvline(ts, color="0.3", ls=":", lw=1.2); ax.text(ts + 0.05, 0.12, f"$t^* = m / (2\\,\\Delta v)$ = {ts:.2f}", fontsize=8.5)
    ax.axhline(cfg.eps, color="0.6", lw=0.8); ax.text(3.45, cfg.eps + 0.02, "capture ε", fontsize=7.5, color="0.4")
    ax.axvspan(0, ts, color=C_RIGHT, alpha=0.07, lw=0); ax.axvspan(ts, cfg.t_max, color=C_WRONG, alpha=0.07, lw=0)
    ax.set_xlim(0, cfg.t_max); ax.set_ylim(0, 1.6); ax.set_xlabel("t"); ax.set_ylabel("distance"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="upper center")
    ax.set_title(f"(b) the same head: the loss looks at the right image only until $t^*$,\n{100 * ts / cfg.t_max:.0f} % of the episode; after that it pulls towards the wrong one", fontsize=9)
    ax = fig.add_subplot(gs[0, 2])
    for case, col, sz in (("D1const", "0.6", 14), ("D4", "#e8a0a0", 14), ("D1", STYLE["D1"]["color"], 34)):
        r = T[case]; ax.scatter(r["m"], 100 * r["share"], s=sz, color=col, linewidths=0, zorder=4 if case == "D1" else 3, label=f"{SHORT[case].replace(chr(10), ' ')}: {len(r['m'])} heads stuck on a wrong image")
    mm = np.linspace(0, 2, 100); ax.plot(mm, 100 * np.minimum(mm / (2 * mstar), 1), color="k", lw=1.3, label="chase from behind: $m / (2\\,\\Delta v\\, t_{max})$")
    ax.axhline(50, color="0.5", ls=":", lw=1); ax.axvline(mstar, color="0.5", ls=":", lw=1); ax.text(mstar + 0.03, 4, f"m = Δv t_max = {mstar:.1f}", fontsize=8, color="0.3")
    ax.set_xlim(0, 2); ax.set_ylim(0, 100); ax.set_xlabel("image margin m (2nd nearest image distance − nearest)")
    ax.set_ylabel("% of the episode in which the right image\nis the nearest one, while chasing a wrong one"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("(c) every stuck head: how much of the episode\nstill points the right way", fontsize=9)
    j = EX_FREE; s = int(np.where(g["iteration"] == EX_FREE_IT)[0][0])
    fd = panel_pull(fig.add_subplot(gs[1, 0]), g, s, j, f"(d) away from the cut locus (m = {g['m'][j]:.2f}): a D1 head on a wrong\nimage at iteration {EX_FREE_IT}; it is on the right one from iteration 750")
    S["D1"]["example_d_right_way_share"] = float(fd["right_t"][0].mean())
    ax = fig.add_subplot(gs[1, 1]); edges = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0]); mid = 0.5 * (edges[:-1] + edges[1:])
    for case in ("D1", "D1_protD4", "D4", "D4_protD1", "D1const"):
        gg = G[case]; cap = gg["cap"]; m = gg["m"][cap]; R = gg["right"][-1][cap]
        ax.plot(mid, [100 * R[(m >= lo) & (m < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])], "o-", ms=4, lw=1.6, label=sn.CASES[case]["label"].replace(" (benchmark)", ""), **STYLE[case])
    ax.axvspan(0, mstar, color=C_WRONG, alpha=0.07, lw=0); ax.axvline(mstar, color="0.5", ls=":", lw=1)
    ax.text(0.03, 94, "more than half of the\nepisode pulls the\nwrong way", fontsize=8, color="0.3", va="top")
    ax.set_xlim(0, 2); ax.set_ylim(0, 103); ax.set_xlabel("image margin m"); ax.set_ylabel("% of capturable heads ending on the right image"); ax.grid(alpha=0.3); ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("(e) outcome against the margin: with a time-varying latent\n(blue) no head is lost beyond m = 0.7", fontsize=9)
    ax = fig.add_subplot(gs[1, 2]); n = 400; c = (np.arange(n) + 0.5) * 2.0 / n; X, Y = np.meshgrid(c, c, indexing="ij")
    Dx, Dy = (X + 1) % 2 - 1, (Y + 1) % 2 - 1
    dist = np.sort(np.stack([np.hypot(Dx + a, Dy + b) for a in (-2, 0, 2) for b in (-2, 0, 2)], -1), -1); M = dist[..., 1] - dist[..., 0]
    im = ax.pcolormesh(X, Y, 100 * np.minimum(M / (2 * mstar), 1), cmap="RdBu", vmin=0, vmax=100, shading="auto", rasterized=True)
    ax.contour(X, Y, M, levels=[mstar], colors="k", linewidths=1.0)
    th = np.linspace(0, 2 * np.pi, 200)
    for cx in (0, 2):
        for cy in (0, 2):
            ax.plot(cx + cfg.reach * np.cos(th), cy + cfg.reach * np.sin(th), color="0.2", lw=1.0, ls=":")
    cap = g["cap"]; st = cap & ~g["right"][-1]
    ax.scatter(g["x0"][st, 0], g["x0"][st, 1], s=20, facecolors="none", edgecolors="k", linewidths=1.1, label=f"D1 heads ending on a wrong image ({int(st.sum())})", zorder=4)
    torus_axes(ax); ax.grid(False); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.11), frameon=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("% of the episode that pulls the right way\nduring a wrong-image chase", fontsize=8)
    ax.set_title("(f) on the torus: red = most of the loss pulls the wrong way\n(black line: m = 0.8; dotted: capturable region)", fontsize=9)
    fig.suptitle("H5. Why the transfer fails near the cut locus: the loss measures the distance by the shortest way, and during a wrong-image chase\n"
                 "the shortest way is the right one only for the first $t^* = m / (2\\,\\Delta v)$ of the episode", fontsize=11)
    fig.savefig(os.path.join(FIG, "H5_gradient.pdf"), bbox_inches="tight"); plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    G = {c: hd.load(c) for c in sn.CASES}
    S = summarise(G); T = switch_time_table(G)
    for c in T:
        r = T[c]; S[c]["stuck_heads_right_way_share_measured_vs_predicted"] = {"n": int(len(r["m"])), "measured": q3(r["share"]), "predicted": q3(r["pred"]),
                                                                              "corr": float(np.corrcoef(r["share"], r["pred"])[0, 1]) if len(r["m"]) > 2 else None,
                                                                              "median_abs_difference": float(np.median(np.abs(r["share"] - r["pred"]))) if len(r["m"]) else None}
    cases = list(S); L = ["| | " + " | ".join(S[c]["label"] for c in cases) + " |", "|---|" + "---|" * len(cases)]
    row = lambda lab, fn: L.append(f"| {lab} | " + " | ".join(fn(S[c]) for c in cases) + " |")   # noqa: E731
    row("latent time variation (pursuer body)", lambda s: f"{100 * s['latent_time_variation_P']:.1f} %")
    row("capturable heads on the right image at the end", lambda s: f"{100 * s['final_right_image_frac']:.1f} %")
    row("capturable heads captured", lambda s: f"{100 * s['final_captured_capturable']:.1f} %")
    row("uncapturable heads captured", lambda s: f"{100 * s['final_captured_uncapturable']:.1f} %")
    row("wrong at the start of self-play → right at the end", lambda s: f"{100 * s['of_those_right_at_the_end']:.0f} % of {s['wrong_at_start_of_selfplay']}")
    row("right at the start of self-play → still right", lambda s: f"{100 * s['right_at_start_of_selfplay_still_right']:.0f} %")
    row("heads whose image no longer changes after iteration 3,500 / 10,500", lambda s: f"{100 * s['heads_settled_by_iteration']['3500']:.0f} % / {100 * s['heads_settled_by_iteration']['10500']:.0f} %")
    row("image changes in the last 500 iterations", lambda s: str(s["image_changes_in_last_500_iterations"]))
    row("turn of the pursuer's path (deg), wrong heads fixed at the next snapshot", lambda s: "{:.0f} [{:.0f}, {:.0f}]".format(*s["turn_deg_of_wrong_heads_fixed_at_next_snapshot"]))
    row("turn (deg), wrong heads not fixed at the next snapshot", lambda s: "{:.0f} [{:.0f}, {:.0f}]".format(*s["turn_deg_of_wrong_heads_not_fixed_at_next_snapshot"]))
    row("heads stuck on a wrong image, uncaptured: n, range of m", lambda s: f"{s['final_classes']['wrong_escaped']}, {s['m_of_wrong_escaped_heads_min_max'][0]:.2f} to {s['m_of_wrong_escaped_heads_min_max'][1]:.2f}")
    row("largest m of any head on a wrong image", lambda s: f"{s['m_max_of_any_wrong_head']:.2f}")
    row("right-image fraction for m < 0.7 / m ≥ 0.7", lambda s: "{:.0f} % / {:.0f} %".format(
        100 * sum(v[0] * v[1] for k, v in s["right_frac_by_m"].items() if float(k.split("-")[1]) <= 0.7) / sum(v[1] for k, v in s["right_frac_by_m"].items() if float(k.split("-")[1]) <= 0.7),
        100 * sum(v[0] * v[1] for k, v in s["right_frac_by_m"].items() if float(k.split("-")[0]) >= 0.7) / sum(v[1] for k, v in s["right_frac_by_m"].items() if float(k.split("-")[0]) >= 0.7)))
    row("stuck heads: share of the episode pulling the right way, measured / m/(2Δv t_max)", lambda s: "{:.2f} / {:.2f} (r = {:.2f})".format(
        s["stuck_heads_right_way_share_measured_vs_predicted"]["measured"][0], s["stuck_heads_right_way_share_measured_vs_predicted"]["predicted"][0], s["stuck_heads_right_way_share_measured_vs_predicted"]["corr"]))
    open(os.path.join(HERE, "summary.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    figure_H4(G, S); figure_H5(G, S, T)
    json.dump(S, open(os.path.join(HERE, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
