"""Step-ratio check of the learned perpendicular evader: 3 pursuer steps per evader step (the benchmark,
results/learned_<body>.*) against 1:1 (results/learned_<body>_1to1.*, from run.py --variant learned --p-steps 1).
Everything else is unchanged: learning rates, warm-up, 14,000 iterations, Adam resets, seeds.  With 1:1 the pursuer
therefore takes 14,000 Adam steps instead of 42,000; the evader takes 14,000 in both.

Writes figs/learned_<body>_1to1_overview.pdf, summary_step_ratio.md and summary_step_ratio.json.

Usage: python3 torch_actor/non_optimal_perp_E_play/step_ratio.py
"""
import json
import os

import make_figures as mf

HERE = mf.HERE


def main():
    base = mf.baseline_inplay(); S = {}
    for b in mf.BODIES:
        S[f"{b}, 3:1"] = mf.overview(f"learned_{b}", "learned evader", b, base)
        S[f"{b}, 1:1"] = mf.overview(f"learned_{b}_1to1", "learned evader, 1:1 steps", b, base)
    json.dump(S, open(os.path.join(HERE, "summary_step_ratio.json"), "w"), indent=1)
    f3 = lambda v, n=2: f"{v[0]:.{n}f} [{v[1]:.{n}f}, {v[2]:.{n}f}]"   # noqa: E731
    cols = list(S)
    L = ["| learned evader | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    def line(lab, fn):
        L.append(f"| {lab} | " + " | ".join(fn(S[c]) for c in cols) + " |")
    line("heads captured", lambda s: f"{100 * s['captured_frac']:.1f} %")
    line("runs capturing every head", lambda s: f"{s['runs_all_captured']} / {s['n_runs']}")
    line("T_c / pure-pursuit optimum", lambda s: f3(s["Tc_over_V_perp_captured"], 3))
    line("heads on the optimum (T_c ≤ 1.05 × optimum)", lambda s: f"{100 * s['capture_classes']['on_optimum_frac']:.1f} %")
    line("heads captured late", lambda s: f"{100 * s['capture_classes']['late_frac']:.1f} %, T_c / optimum {s['capture_classes']['late']['Tc_over_optimum'][0]:.2f}")
    line("late heads catching the initially nearest image", lambda s: f"{100 * s['capture_classes']['late']['catches_the_initially_nearest_image']:.0f} %")
    line("pursuit error (deg)", lambda s: f3(s["pursuit_error_deg"], 1))
    line("turn before capture (deg), analytic", lambda s: f"{s['abs_turn_deg_captured'][0]:.0f}, {s['abs_turn_analytic_deg'][0]:.0f}")
    for m, mlab in mf.METRICS:
        line(f"P: {mlab.replace('$', '')}, before capture", lambda s, m=m: f3(s[f"{m}_P_before_capture"]))
    line("E: mean speed before capture", lambda s: f3(s["evader_amplitude_abs_mean"]))
    line("E: heads switching sense before capture", lambda s: f"{100 * s['evader_heads_with_a_sense_switch_frac']:.0f} %")
    open(os.path.join(HERE, "summary_step_ratio.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
