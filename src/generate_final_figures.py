"""
Generate the PMEAPI decision-threshold analysis figure from computed
posteriors saved by tune_decision_threshold().

Output:
  - pmeapi_threshold_analysis_final.png  (written to PLOTS_DIR/final/)

Loads from:
  - CHECKPOINT_DIR/pmeapi_threshold_posteriors.pt

That file is written by probabilistic_fusion.tune_decision_threshold()
and contains:
  probs_clean, probs_patched   (posterior arrays on the 250-image
                                threshold-tuning split)
  best_thresh, best_det        (the tuned operating point)
  target_fpr, n_images
"""
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from src.config import CHECKPOINT_DIR, PLOTS_DIR  # noqa: E402

FINAL_DIR = os.path.join(PLOTS_DIR, "final")
os.makedirs(FINAL_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def _load_posteriors() -> dict:
    path = os.path.join(CHECKPOINT_DIR, "pmeapi_threshold_posteriors.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "pmeapi_threshold_posteriors.pt not found. Run "
            "tune_decision_threshold() first to produce the posterior "
            "arrays this figure needs."
        )
    post = torch.load(path, weights_only=False)
    required = {"probs_clean", "probs_patched", "best_thresh",
                "target_fpr", "n_images"}
    missing = required - set(post.keys())
    if missing:
        raise KeyError(
            f"pmeapi_threshold_posteriors.pt is missing required keys: "
            f"{missing}. Regenerate via tune_decision_threshold()."
        )
    return post


def plot_threshold_analysis(post: dict):
    from scipy.stats import gaussian_kde
    from scipy.special import logit

    probs_clean   = np.asarray(post["probs_clean"])
    probs_patched = np.asarray(post["probs_patched"])
    threshold     = float(post["best_thresh"])
    target_fpr    = float(post["target_fpr"])
    n             = int(post["n_images"])

    # Recover fused log-odds from posteriors (monotonic reparameterisation;
    # clip away from 0/1 to avoid +/-inf)
    eps = 1e-6
    log_odds_clean   = logit(np.clip(probs_clean,   eps, 1 - eps))
    log_odds_patched = logit(np.clip(probs_patched, eps, 1 - eps))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # ── Left: evidence distributions ──
    ax = axes[0]
    lo = min(log_odds_clean.min(), log_odds_patched.min())
    hi = max(log_odds_clean.max(), log_odds_patched.max())
    xs = np.linspace(lo, hi, 400)

    kde0 = gaussian_kde(log_odds_clean)
    kde1 = gaussian_kde(log_odds_patched)

    ax.plot(xs, 0.5 * kde0(xs), color="#D32F2F", linewidth=1.8,
            label=r"$P(H_0)\,p(\ell\,|\,H_0)$  [clean]")
    ax.fill_between(xs, 0.5 * kde0(xs), color="#D32F2F", alpha=0.15)

    ax.plot(xs, 0.5 * kde1(xs), color="#1565C0", linewidth=1.8,
            label=r"$P(H_1)\,p(\ell\,|\,H_1)$  [patched]")
    ax.fill_between(xs, 0.5 * kde1(xs), color="#1565C0", alpha=0.15)

    ax.set_xlabel(r"Fused log-odds  $\ell = \sum_i \mathrm{LLR}_i(s_i)$")
    ax.set_ylabel("Scaled probability density")
    ax.set_title("PMEAPI Fused Evidence Distributions (real posteriors)")
    ax.legend(fontsize=8.5, loc="upper left")

    # ── Right: probability vs threshold ──
    ax = axes[1]
    gammas = np.linspace(0.001, 0.999, 400)
    p_fa   = np.array([(probs_clean   >= g).mean() for g in gammas])
    p_miss = np.array([(probs_patched <  g).mean() for g in gammas])
    p_err  = 0.5 * p_fa + 0.5 * p_miss

    ax.plot(gammas, p_fa,   color="#D32F2F", linewidth=1.8,
            label=r"$P_{\mathrm{false\ acceptance}}(\gamma)$")
    ax.plot(gammas, p_miss, color="#1565C0", linewidth=1.8,
            label=r"$P_{\mathrm{miss}}(\gamma)$")
    ax.plot(gammas, p_err,  color="#2E7D32", linewidth=1.6, linestyle="--",
            label=r"$P_{\mathrm{error}}(\gamma)$")

    ax.axvline(threshold, color="#6A1B9A", linestyle=":", linewidth=2,
               label=fr"tuned $\gamma^*={threshold:.3f}$ "
                     fr"(FPR$\leq${100*target_fpr:.0f}%)")

    ax.set_xlabel(r"Decision threshold $\gamma$")
    ax.set_ylabel("Probability")
    ax.set_title(r"PMEAPI: Probabilities vs Threshold $\gamma$ (real posteriors)")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8, loc="center right")

    fig.suptitle(
        f"PMEAPI decision-threshold analysis (N={n} threshold-tuning images, "
        f"actual computed posteriors)",
        fontsize=10.5, y=1.02, color="dimgrey",
    )
    plt.tight_layout()

    out = os.path.join(FINAL_DIR, "pmeapi_threshold_analysis_final.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved PMEAPI threshold analysis figure.")


def main():
    post = _load_posteriors()
    print(f"Real posteriors loaded: N={post['n_images']}  "
          f"gamma*={post['best_thresh']:.3f}  "
          f"detection={100*post['best_det']:.1f}%  "
          f"target_fpr={100*post['target_fpr']:.1f}%")
    plot_threshold_analysis(post)


if __name__ == "__main__":
    main()