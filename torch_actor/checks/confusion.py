"""Confusion matrices of the capture outcome, from stored records only (no training, no rollouts).

Ground truth: an IC is CAPTURABLE iff its geodesic distance to the pursuer is <= R = eps + (v_P - v_E) t_max
(the analytic value V* is then <= t_max).  Prediction: the trained pair's outcome, CAPTURED iff the trained
pursuer reaches distance <= eps of the trained evader (`game.captured` of the records).  Positive = capture:

                      captured            escaped
    capturable        TP                  FN   (pursuer fails: wrong-image chases)
    uncapturable      FP                  TN   (FP: evader fails)

Benchmark cases (capture-truncated loss, one-layer body, D1):
  MH  the 100-run grid checks/results/r1_trunc (1,600 training heads), and its run (init 0, IC 0), the body of the TL
  TL  transfer_learning/results/D1_grid1024_seed0 (32 x 32 grid of new ICs) and D1_grid100_seed0
Also, with the same definitions: the D1 pipeline on S^1, T^3, T^4 (topologies/results), the control TL on ICs
uniform in the capturable shell, and for reference the 4-layer benchmark (baseline_D4) and its TL.

Usage: python3 torch_actor/checks/confusion.py
Outputs:
  checks/results/r1_trunc_confusion.json, .md            MH benchmark (pooled, per run, run i0_c0), figs/r1_trunc_confusion.pdf
  transfer_learning/results/D1_grid1024_seed0_confusion.json, D1_grid100_seed0_confusion.json, D1_confusion.md,
  transfer_learning/figs/D1_grid1024_seed0_confusion.pdf  TL benchmark
  topologies/results/confusion.json, .md                 S^1, T^3, T^4 (MH and TL) and the control
  checks/results/confusion_all.md                        every row in one table, with the D4 reference rows
"""
import glob
import itertools
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
TL, TOP = os.path.join(ROOT, "transfer_learning"), os.path.join(ROOT, "topologies")
L, R = 2.0, 0.88


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [p, max(c - h, 0.0), min(c + h, 1.0)]


def confusion(cap, capt) -> dict:
    cap, capt = np.asarray(cap, bool), np.asarray(capt, bool)
    tp, fn, fp, tn = int((cap & capt).sum()), int((cap & ~capt).sum()), int((~cap & capt).sum()), int((~cap & ~capt).sum())
    n = tp + fn + fp + tn
    div = lambda a, b: (a / b if b else None)                                  # noqa: E731
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"n": n, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall_TPR": div(tp, tp + fn), "recall_CI95": wilson(tp, tp + fn),
            "specificity_TNR": div(tn, tn + fp), "specificity_CI95": wilson(tn, tn + fp),
            "precision_PPV": div(tp, tp + fp), "negative_predictive_value": div(tn, tn + fn),
            "accuracy": div(tp + tn, n), "balanced_accuracy": (None if not (tp + fn) or not (tn + fp) else 0.5 * (tp / (tp + fn) + tn / (tn + fp))),
            "F1": div(2 * tp, 2 * tp + fp + fn), "MCC": ((tp * tn - fp * fn) / den if den else None)}


def image_margin(x0, d):
    offs = np.array(list(itertools.product([-1, 0, 1], repeat=d))) * L
    dist = np.sort(np.linalg.norm(np.asarray(x0)[:, None, :] % L - offs[None] - 0, axis=-1), axis=1)
    return dist[:, 1] - dist[:, 0]


def grid(folder):
    """Pooled and per-run confusion of a 100-run grid of rev2 records (final checkpoint)."""
    cap, capt, per_run, m_fn, m_tp = [], [], {}, [], []
    for f in sorted(glob.glob(os.path.join(folder, "grid_i*_c*.json"))):
        r = json.load(open(f)); g = r["full"]["14000"]["game"]
        c, k = np.array(g["capturable"], bool), np.array(g["captured"], bool)
        cap += list(c); capt += list(k); per_run[os.path.basename(f)[:-5]] = confusion(c, k)
        m = image_margin(np.array(r["x_E0"]), 2); m_fn += list(m[c & ~k]); m_tp += list(m[c & k])
    pooled = confusion(cap, capt)
    runs = list(per_run.values())
    pooled["n_runs"] = len(runs)
    pooled["runs_without_error"] = int(sum(1 for q in runs if q["FN"] == 0 and q["FP"] == 0))
    pooled["runs_with_FN"] = int(sum(1 for q in runs if q["FN"] > 0)); pooled["runs_with_FP"] = int(sum(1 for q in runs if q["FP"] > 0))
    pooled["FN_per_run_histogram"] = {str(k): int(sum(1 for q in runs if q["FN"] == k)) for k in sorted({q["FN"] for q in runs})}
    pooled["image_margin_median_q1_q3"] = {"FN": np.percentile(m_fn, [50, 25, 75]).round(3).tolist() if m_fn else None,
                                           "TP": np.percentile(m_tp, [50, 25, 75]).round(3).tolist() if m_tp else None}
    return pooled, per_run


def from_game(g):
    return confusion(g["capturable"], g["captured"])


def heat(c, title, path):
    M = np.array([[c["TP"], c["FN"]], [c["FP"], c["TN"]]]); rows = M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(M / np.maximum(rows, 1), cmap="Blues", vmin=0, vmax=1)
    names = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            frac = M[i, j] / rows[i, 0] if rows[i, 0] else 0
            ax.text(j, i, f"{names[i][j]}\n{M[i, j]}\n({100 * frac:.1f} %)", ha="center", va="center", fontsize=11, color="white" if frac > 0.5 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["captured", "escaped"]); ax.set_yticks([0, 1])
    ax.set_yticklabels([f"capturable\n(n = {M[0].sum()})", f"uncapturable\n(n = {M[1].sum()})"])
    ax.set_xlabel("outcome of the trained pair"); ax.set_ylabel("ground truth ($|\\Delta_0| \\leq R$)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fmt(x, pct=True):
    return "–" if x is None else (f"{100 * x:.1f} %" if pct else f"{x:.3f}")


def row(name, c):
    ci = lambda v: "" if v is None else f" [{100 * v[1]:.1f}, {100 * v[2]:.1f}]"   # noqa: E731
    return (f"| {name} | {c['n']} | {c['TP']} | {c['FN']} | {c['FP']} | {c['TN']} | {fmt(c['recall_TPR'])}{ci(c['recall_CI95'])} | "
            f"{fmt(c['specificity_TNR'])}{ci(c['specificity_CI95'])} | {fmt(c['precision_PPV'])} | {fmt(c['accuracy'])} | {fmt(c['F1'], False)} | {fmt(c['MCC'], False)} |")


HEAD = ["| case | heads | TP | FN | FP | TN | recall TP/(TP+FN) [95 % CI] | specificity TN/(TN+FP) [95 % CI] | precision | accuracy | F1 | MCC |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
DEFN = ("Positive = capture. Truth: capturable iff |Δ0| ≤ R = 0.88. Outcome: captured iff the trained pursuer reaches distance ≤ ε of the "
        "trained evader. TP capturable and captured, FN capturable and escaped, FP uncapturable and captured, TN uncapturable and escaped. "
        "Computed from the stored records by `checks/confusion.py`; no training or new rollouts.\n")


def main():
    rows_all = []
    # ---------------- MH benchmark: r1_trunc
    pooled, per_run = grid(os.path.join(HERE, "results", "r1_trunc"))
    i0 = per_run["grid_i0_c0"]
    json.dump({"definition": DEFN, "pooled_100_runs": pooled, "run_i0_c0_body_of_the_TL": i0, "per_run": per_run},
              open(os.path.join(HERE, "results", "r1_trunc_confusion.json"), "w"), indent=1)
    mh_rows = [row("MH D1, 100 runs × 16 heads (`r1_trunc`)", pooled), row("MH D1, run init 0 / IC 0 (the body used for TL)", i0)]
    hist = ", ".join(f"{v} runs with {k} FN" for k, v in pooled["FN_per_run_histogram"].items())
    im = pooled["image_margin_median_q1_q3"]
    open(os.path.join(HERE, "results", "r1_trunc_confusion.md"), "w").write(
        "# Confusion matrix of the MH benchmark (truncated loss, one-layer body, `r1_trunc`)\n\n" + DEFN + "\n" + "\n".join(HEAD + mh_rows) +
        f"\n\nPer run: {pooled['runs_without_error']} of {pooled['n_runs']} runs have no error; {pooled['runs_with_FN']} have at least one FN and "
        f"{pooled['runs_with_FP']} at least one FP ({hist}).\n"
        f"Image margin m = d₁ − d₀ of the capturable training ICs, median [q1, q3]: FN {im['FN']}, TP {im['TP']}.\n")
    heat(pooled, "MH benchmark (D1, truncated loss): 100 runs × 16 training heads", os.path.join(HERE, "figs", "r1_trunc_confusion.pdf"))
    rows_all += mh_rows

    # ---------------- TL benchmark: D1 body
    tl_rows = []
    for tag, name in (("D1_grid1024_seed0", "TL D1, 32 × 32 grid, 1,024 new heads"), ("D1_grid100_seed0", "TL D1, 10 × 10 grid, 100 new heads")):
        c = from_game(json.load(open(os.path.join(TL, "results", f"{tag}.json")))["full"]["game"])
        json.dump({"definition": DEFN, "tag": tag, "confusion": c}, open(os.path.join(TL, "results", f"{tag}_confusion.json"), "w"), indent=1)
        tl_rows.append(row(name, c))
        if tag == "D1_grid1024_seed0":
            heat(c, "TL benchmark (frozen D1 body): 1,024 new heads, head seed 0", os.path.join(TL, "figs", f"{tag}_confusion.pdf"))
    open(os.path.join(TL, "results", "D1_confusion.md"), "w").write(
        "# Confusion matrices of the TL benchmark (new heads on the frozen one-layer truncated baseline)\n\n" + DEFN + "\n" + "\n".join(HEAD + tl_rows) + "\n")
    rows_all += tl_rows

    # ---------------- topologies (D1 pipeline) and the control
    top, top_rows = {}, []
    for nm, lab in (("S1", "S¹"), ("S1_w0", "S¹, no warm-up"), ("T3", "T³"), ("T4", "T⁴")):
        for st, what in (("mh", "MH"), ("tl", "TL")):
            f = os.path.join(TOP, "results", f"{nm}_{st}.json")
            if os.path.exists(f):
                c = from_game(json.load(open(f))["game"]); top[f"{nm}_{st}"] = c; top_rows.append(row(f"{what} D1 on {lab}", c))
    for d in (1, 2, 3, 4):
        cap, capt = [], []
        for f in sorted(glob.glob(os.path.join(TOP, "conditional_analysis", "results", f"ball_T{d}_seed*.json"))):
            g = json.load(open(f))["game"]; cap += g["capturable"]; capt += g["captured"]
        if cap:
            c = confusion(cap, capt); top[f"control_ball_T{d}"] = c
            top_rows.append(row(f"TL D1 control, ICs uniform in the capturable shell, {'S¹' if d == 1 else 'T' + '⁰¹²³⁴'[d]}, 3 seeds pooled", c))
    json.dump({"definition": DEFN, "cases": top}, open(os.path.join(TOP, "results", "confusion.json"), "w"), indent=1)
    open(os.path.join(TOP, "results", "confusion.md"), "w").write(
        "# Confusion matrices of the D1 pipeline on S¹, T³, T⁴ and of the control TL\n\n" + DEFN +
        "The control samples capturable ICs only, so it has no negatives (specificity undefined).\n\n" + "\n".join(HEAD + top_rows) + "\n")
    rows_all += top_rows

    # ---------------- reference: the 4-layer benchmark
    ref_rows = []
    p4, _ = grid(os.path.join(ROOT, "baseline_D4", "results")); ref_rows.append(row("reference: MH D4, 100 runs × 16 heads (`baseline_D4`)", p4))
    for tag, name in (("D4_grid1024_seed0", "reference: TL on the D4 body, D4 learning rates"), ("D4_grid1024_seed0_lr1", "reference: TL on the D4 body, draft learning rates")):
        ref_rows.append(row(name, from_game(json.load(open(os.path.join(TL, "results", f"{tag}.json")))["full"]["game"])))
    open(os.path.join(HERE, "results", "confusion_all.md"), "w").write(
        "# Confusion matrices: every stored case\n\n" + DEFN + "\n" + "\n".join(HEAD + rows_all + ref_rows) + "\n")
    print("\n".join(HEAD + rows_all + ref_rows))
    print(f"\nMH per run: {pooled['runs_without_error']} / {pooled['n_runs']} without error; {hist}; image margin FN {im['FN']} vs TP {im['TP']}")


if __name__ == "__main__":
    main()
