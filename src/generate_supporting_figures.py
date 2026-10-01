"""
Generate supporting figures for the PMEAPI paper from saved artifacts.

Outputs (written to PLOTS_DIR/final/):
  - pmeapi_calibration_final.png       (Beta likelihood fits)
  - table2_final_comparison.png        (recovered + FPR bar chart)

Loads from:
  - CHECKPOINT_DIR/pmeapi_params.pt          (fitted Beta parameters)
  - RESULTS_DIR/results_final_seeded.pt      (seeded results table)

If either artifact is missing, this script raises FileNotFoundError with
instructions on how to regenerate it.
"""
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from src.config import CHECKPOINT_DIR, RESULTS_DIR, PLOTS_DIR  # noqa: E402

FINAL_DIR = os.path.join(PLOTS_DIR, "final")
os.makedirs(FINAL_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLOR_CLEAN = "#D32F2F"
COLOR_PATCH = "#1565C0"


# ── Loading helpers ──────────────────────────────────────────────────────────

def _load_calibration() -> dict:
    path = os.path.join(CHECKPOINT_DIR, "pmeapi_params.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "pmeapi_params.pt not found. Run calibrate() first to produce "
            "the fitted Beta parameters."
        )
    params = torch.load(path, map_location="cpu", weights_only=False)
    # Strip diagnostic raw-score vectors -- not needed for plotting
    params = {k: v for k, v in params.items() if not k.startswith("_")}
    missing = [s for s in ("orb", "fs", "gc") if s not in params]
    if missing:
        raise KeyError(f"Calibration file missing sensors: {missing}")
    return params


def _load_results() -> dict:
    """Prefer the seeded results file; fall back to results_final.pt only
    with a loud warning, since the unseeded run's numbers may differ."""
    seeded = os.path.join(RESULTS_DIR, "results_final_seeded.pt")
    unseeded = os.path.join(RESULTS_DIR, "results_final.pt")

    if os.path.exists(seeded):
        return torch.load(seeded, weights_only=False)

    if os.path.exists(unseeded):
        print(
            "[WARN] results_final_seeded.pt not found -- loading unseeded "
            "results_final.pt. Regenerate the seeded file before using this "
            "figure in the camera-ready."
        )
        return torch.load(unseeded, weights_only=False)

    raise FileNotFoundError(
        "Neither results_final_seeded.pt nor results_final.pt found. "
        "Run the results-verification step first."
    )


# ── Figure 1: calibration (real Beta fits) ──────────────────────────────────

def plot_calibration(params: dict):
    titles = {
        "orb": "ORB keypoint density",
        "fs":  "Feature squeezing",
        "gc":  "GradCAM concentration",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.linspace(0.001, 0.999, 400)

    for ax, sensor in zip(axes, ("orb", "fs", "gc")):
        p = params[sensor]

        pdf0 = beta_dist.pdf(x, p["alpha_0"], p["beta_0"])
        pdf1 = beta_dist.pdf(x, p["alpha_1"], p["beta_1"])

        ax.plot(x, pdf0, color=COLOR_CLEAN, linewidth=2,
                label=fr"Clean: Beta({p['alpha_0']:.2f}, {p['beta_0']:.2f})"
                      fr"  $\mu$={p['mean_clean']:.3f}")
        ax.fill_between(x, pdf0, color=COLOR_CLEAN, alpha=0.12)

        ax.plot(x, pdf1, color=COLOR_PATCH, linewidth=2,
                label=fr"Patched: Beta({p['alpha_1']:.2f}, {p['beta_1']:.2f})"
                      fr"  $\mu$={p['mean_patched']:.3f}")
        ax.fill_between(x, pdf1, color=COLOR_PATCH, alpha=0.12)

        ax.set_title(titles[sensor])
        ax.set_xlabel(r"Sensor score $s \in [0,1]$")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7.5, loc="upper center")
        ax.set_xlim(0, 1)

    fig.suptitle(
        "PMEAPI Sensor Calibration: Beta Likelihood Fits "
        "(clean vs. patched, 250-image calibration split)",
        fontsize=11.5, y=1.04,
    )
    plt.tight_layout()

    out = os.path.join(FINAL_DIR, "pmeapi_calibration_final.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("Calibration figure saved.")


# ── Figure 2: Table II comparison (real results) ────────────────────────────

# Display order: baseline -> certified -> empirical -> ours.
_DISPLAY_ORDER = [
    "no_defense",
    "jpeg",
    "feature_squeeze",
    "patchcleanser",
    "gradcam_only",
    "hybrid",
    "pmeapi",
]

_LABELS = {
    "no_defense":      "No defense",
    "jpeg":            "JPEG compression",
    "feature_squeeze": "Feature squeezing",
    "patchcleanser":   "PatchCleanser (k=2)",
    "gradcam_only":    "GradCAM only",
    "hybrid":          "Hybrid pipeline",
    "pmeapi":          "PMEAPI (ours)",
}


def plot_table2(results: dict):
    methods = [m for m in _DISPLAY_ORDER if m in results]
    if "pmeapi" not in methods:
        raise KeyError(
            "results dict is missing the 'pmeapi' entry -- regenerate "
            "results_final_seeded.pt."
        )

    labels = [_LABELS[m] for m in methods]

    rec     = [results[m]["recovered_acc"] for m in methods]
    rec_err = np.array([
        [results[m]["recovered_acc"] - results[m]["rec_ci_low"],
         results[m]["rec_ci_high"]    - results[m]["recovered_acc"]]
        for m in methods
    ]).T

    fpr     = [results[m]["fpr"] for m in methods]
    fpr_err = np.array([
        [results[m]["fpr"] - results[m]["fpr_ci_low"],
         results[m]["fpr_ci_high"] - results[m]["fpr"]]
        for m in methods
    ]).T

    colors = [
        "#9E9E9E" if m not in ("hybrid", "pmeapi")
        else ("#1565C0" if m == "hybrid" else "#EF6C00")
        for m in methods
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y = np.arange(len(methods))

    axes[0].barh(y, rec, xerr=rec_err, color=colors, capsize=3,
                 error_kw={"linewidth": 1.2, "ecolor": "black"})
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[0].set_xlabel("Recovered accuracy (%)")
    axes[0].set_title("Recovered Accuracy on Patched Images\n"
                       "(1,000-image final_eval, 95% bootstrap CI)")
    axes[0].set_xlim(0, 105)
    for i, v in enumerate(rec):
        axes[0].text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9)

    axes[1].barh(y, fpr, xerr=fpr_err, color=colors, capsize=3,
                 error_kw={"linewidth": 1.2, "ecolor": "black"})
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels, fontsize=9.5)
    axes[1].set_xlabel("False positive rate (%)")
    axes[1].set_title("False Positive Rate on Clean Images\n"
                       "(1,000-image final_eval, 95% bootstrap CI)")
    axes[1].set_xlim(0, max(fpr) + 4)
    for i, v in enumerate(fpr):
        axes[1].text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=9)

    plt.tight_layout()
    out = os.path.join(FINAL_DIR, "table2_final_comparison.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("Table II comparison figure saved.")


def main():
    print("Writing PMEAPI supporting figures...")

    params  = _load_calibration()
    results = _load_results()

    print("Beta parameters loaded:")
    for s in ("orb", "fs", "gc"):
        p = params[s]
        print(f"  {s.upper():5s}: clean Beta({p['alpha_0']:.2f},{p['beta_0']:.2f})  "
              f"patched Beta({p['alpha_1']:.2f},{p['beta_1']:.2f})")

    if "pmeapi" in results:
        print(f"PMEAPI result: recovered={results['pmeapi']['recovered_acc']:.2f}%  "
              f"FPR={results['pmeapi']['fpr']:.2f}%")
    else:
        print("[WARN] results dict has no 'pmeapi' entry.")

    plot_calibration(params)
    plot_table2(results)


if __name__ == "__main__":
    main()