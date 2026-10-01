import os
import itertools
import numpy as np
import torch
from tqdm import tqdm
from scipy.special import expit as sigmoid

from src.config import DEVICE, CHECKPOINT_DIR, PLOTS_DIR, PMEAPI_TARGET_FPR
from src.probabilistic_fusion import compute_sensor_scores, _log_likelihood_ratio, load_calibration
from src.classical import detect_patch
from src.gradcam_defense import get_gradcam_bbox, mask_image, _intersect_bboxes

SENSOR_NAMES = ["orb", "fs", "gc"]

# All 7 non-empty subsets, ordered singles -> pairs -> full (used for
# display order and matches the size-then-lexicographic order tested).
ALL_SUBSETS = [
    subset
    for r in range(1, len(SENSOR_NAMES) + 1)
    for subset in itertools.combinations(SENSOR_NAMES, r)
]

_RAW_CACHE_TMPL = os.path.join(CHECKPOINT_DIR, "ablation_raw_{split}.pt")
_RESULTS_PATH = os.path.join(CHECKPOINT_DIR, "ablation_results.pt")


# Per-image sensor/bbox precomputation (paid once, reused by every subset)

def precompute_raw_data(model, gradcam, images_clean, images_patched, split_name, save=True):
    """Compute and cache per-image sensor scores + GradCAM/ORB bboxes for
    one data split (clean and patched images), so no sensor subset below
    needs to re-run the expensive extraction.

    Returns {"clean": {...}, "patched": {...}} where each side has
    parallel lists: orb, fs, gc (raw sensor scores), kp_bbox (ORB bbox
    used for mask intersection), gradcam_bbox, pred_before (argmax label
    before any masking).
    """
    path = _RAW_CACHE_TMPL.format(split=split_name)
    if os.path.exists(path):
        cached = torch.load(path, map_location="cpu", weights_only=False)
        if cached.get("_valid", False):
            print(f"[SKIP] cached raw sensor data for split '{split_name}' found -- loading.")
            return cached
        print(f"[STALE] cached raw sensor data for split '{split_name}' missing _valid flag -- recomputing.")

    print(f"[RUN] Precomputing raw sensor data for split '{split_name}' "
          f"({images_clean.size(0)} clean + {images_patched.size(0)} patched images)...")

    def _extract(images, desc):
        data = {"orb": [], "fs": [], "gc": [], "kp_bbox": [], "gradcam_bbox": [], "pred_before": []}
        for i in tqdm(range(images.size(0)), desc=desc):
            img = images[i].to(DEVICE)

            scores = compute_sensor_scores(model, gradcam, img)

            with torch.no_grad():
                pred = model(img.unsqueeze(0)).argmax(1).item()

            _, kp_bbox, _ = detect_patch(img, method="orb")

            try:
                _, gc_bbox = get_gradcam_bbox(gradcam, img, pred)
            except Exception:
                gc_bbox = None

            data["orb"].append(scores["orb"])
            data["fs"].append(scores["fs"])
            data["gc"].append(scores["gc"])
            data["kp_bbox"].append(kp_bbox)
            data["gradcam_bbox"].append(gc_bbox)
            data["pred_before"].append(pred)

            if DEVICE.type == "mps":
                torch.mps.empty_cache()
        return data

    result = {
        "clean":   _extract(images_clean,   f"  {split_name} (clean)"),
        "patched": _extract(images_patched, f"  {split_name} (patched)"),
        "_valid":  True,
    }

    if save:
        torch.save(result, path)
        print(f"Raw sensor data cached for split '{split_name}'.")

    return result


# Fusion over an arbitrary sensor subset

def fused_posterior(orb_s: float, fs_s: float, gc_s: float, params: dict, active_sensors) -> float:
    """Same additive log-odds fusion as probabilistic_fusion.posterior(),
    restricted to active_sensors. A sensor left out of the subset simply
    contributes zero log-likelihood-ratio -- equivalent to Eq. 3's sum
    running over a smaller index set, not a re-derived approximation.
    """
    scores = {"orb": orb_s, "fs": fs_s, "gc": gc_s}
    log_odds = params["prior_log_odds"]
    for sensor in active_sensors:
        p = params[sensor]
        log_odds += _log_likelihood_ratio(
            scores[sensor], p["alpha_0"], p["beta_0"], p["alpha_1"], p["beta_1"]
        )
    return float(sigmoid(log_odds))


def _posteriors_for_subset(raw_data: dict, params: dict, active_sensors) -> dict:
    out = {}
    for split in ["clean", "patched"]:
        d = raw_data[split]
        n = len(d["orb"])
        out[split] = [
            fused_posterior(d["orb"][i], d["fs"][i], d["gc"][i], params, active_sensors)
            for i in range(n)
        ]
    return out


def tune_threshold_from_posteriors(probs_clean, probs_patched, target_fpr: float = PMEAPI_TARGET_FPR):
    """Same corrected [0.01, 0.999] sweep as
    probabilistic_fusion.tune_decision_threshold, refactored to operate on
    already-computed posterior arrays so every subset can reuse it without
    recomputing sensor scores. Returns (threshold, detection_rate) or
    (None, min_achievable_fpr) if no threshold in range meets target_fpr.
    """
    probs_clean = np.asarray(probs_clean)
    probs_patched = np.asarray(probs_patched)

    candidates = np.concatenate([
        np.linspace(0.01, 0.90, 90, endpoint=False),
        np.linspace(0.90, 0.999, 200),
    ])
    best_thresh, best_det = None, 0.0
    swept_fprs = []
    for t in candidates:
        fpr = (probs_clean >= t).mean()
        det = (probs_patched >= t).mean()
        swept_fprs.append(fpr)
        if fpr <= target_fpr and det > best_det:
            best_det, best_thresh = det, t

    if best_thresh is None:
        return None, float(min(swept_fprs))
    return float(best_thresh), float(best_det)


# Full-pipeline evaluation for one subset (real masking decision, real reclassification)

def evaluate_subset_on_split(model, raw_data, images_clean, images_patched, labels,
                              params, active_sensors, threshold) -> dict:
    """Re-runs the actual soft-masking + reclassification decision (same
    logic as probabilistic_fusion.soft_mask_and_reclassify) for a given
    sensor subset and its tuned threshold. kp_bbox / gradcam_bbox are
    reused from the cache since mask geometry doesn't depend on which
    sensors are fused -- only the fused posterior (and therefore the
    masking decision + blend strength) differs per subset, so exactly one
    fresh classifier forward pass per image is needed here.
    """
    labels_cpu = labels.cpu().tolist()
    N = len(labels_cpu)

    def _run(split, images):
        d = raw_data[split]
        correct = 0
        probs = []
        for i in range(N):
            patch_prob = fused_posterior(d["orb"][i], d["fs"][i], d["gc"][i], params, active_sensors)
            probs.append(patch_prob)
            pred_before = d["pred_before"][i]
            label = labels_cpu[i]

            if patch_prob < threshold:
                pred_after = pred_before
            else:
                mask_bbox = _intersect_bboxes(d["gradcam_bbox"][i], d["kp_bbox"][i])
                if mask_bbox is None:
                    pred_after = pred_before
                else:
                    img = images[i].to(DEVICE)
                    x_masked = mask_image(img, mask_bbox)
                    alpha = 1.0 if patch_prob >= 0.9 else patch_prob
                    x_out = alpha * x_masked + (1 - alpha) * img
                    with torch.no_grad():
                        pred_after = model(x_out.unsqueeze(0)).argmax(1).item()
                    if DEVICE.type == "mps":
                        torch.mps.empty_cache()

            if pred_after == label:
                correct += 1
        return correct, probs

    patched_correct, probs_patched = _run("patched", images_patched)
    clean_correct, probs_clean = _run("clean", images_clean)
    fp = N - clean_correct

    from src.evaluate import bootstrap_ci_metric_pair
    ci = bootstrap_ci_metric_pair(
        clean_successes=clean_correct, patched_successes=patched_correct,
        fp_successes=fp, total=N,
    )
    return {
        "clean_acc":     ci["clean_acc"]["value"],
        "clean_ci_low":  ci["clean_acc"]["ci_low"],
        "clean_ci_high": ci["clean_acc"]["ci_high"],
        "recovered_acc": ci["recovered_acc"]["value"],
        "rec_ci_low":    ci["recovered_acc"]["ci_low"],
        "rec_ci_high":   ci["recovered_acc"]["ci_high"],
        "fpr":           ci["fpr"]["value"],
        "fpr_ci_low":    ci["fpr"]["ci_low"],
        "fpr_ci_high":   ci["fpr"]["ci_high"],
        "mean_posterior_patched": float(np.mean(probs_patched)),
        "mean_posterior_clean":   float(np.mean(probs_clean)),
        "n_images": N,
    }


# Top-level driver

def run_sensor_ablation(model, gradcam, partitions, patch, save=True) -> dict:
    """Full leave-one/pair-out ablation over PMEAPI's three sensors.

    Reuses the existing Beta calibration (fitting doesn't change across
    subsets -- only which LLR terms are summed does) and the SAME
    threshold-tuning split (fs_tuning second half) and final_eval split
    used for the headline PMEAPI result in Table 4, so the ORB+FS+GC row
    here is a like-for-like reproduction check, not a new setup.
    """
    from src.data_loader import get_partition
    from src.attack import apply_patch

    params = load_calibration()
    if "_raw_scores" in params:
        params = {k: v for k, v in params.items() if k != "_raw_scores"}

    thresh_clean_full, _ = get_partition("fs_tuning", partitions)
    half = thresh_clean_full.size(0) // 2
    thresh_clean = thresh_clean_full[half:]
    thresh_patched, _ = apply_patch(thresh_clean.clone(), patch, augment=False)

    final_clean, final_labels = get_partition("final_eval", partitions)
    final_patched, _ = apply_patch(final_clean.clone(), patch, augment=False)

    raw_thresh = precompute_raw_data(model, gradcam, thresh_clean, thresh_patched,
                                      "thresh_tuning", save=save)
    raw_final = precompute_raw_data(model, gradcam, final_clean, final_patched,
                                     "final_eval", save=save)

    results = {}
    print("\n" + "=" * 82)
    print(f"{'Sensors':<14} {'Threshold':>10} {'Recovered':>12} {'FPR':>10} {'MeanPost(patch)':>16}")
    print("-" * 82)

    for subset in ALL_SUBSETS:
        key = "+".join(s.upper() for s in subset)
        post = _posteriors_for_subset(raw_thresh, params, subset)
        thresh, det_or_fpr = tune_threshold_from_posteriors(
            post["clean"], post["patched"], target_fpr=PMEAPI_TARGET_FPR
        )
        note = ""
        if thresh is None:
            note = (f"  [no threshold in [0.01,0.999] met FPR<={PMEAPI_TARGET_FPR:.1%}; "
                    f"min achievable FPR={det_or_fpr:.3f} -- falling back to 0.999]")
            thresh = 0.999

        res = evaluate_subset_on_split(
            model, raw_final, final_clean, final_patched, final_labels,
            params, subset, thresh
        )
        res["active_sensors"] = subset
        res["threshold"] = thresh
        res["threshold_fallback"] = bool(note)
        results[key] = res

        print(f"{key:<14} {thresh:>10.3f} {res['recovered_acc']:>11.1f}% "
              f"{res['fpr']:>9.1f}% {res['mean_posterior_patched']:>16.3f}{note}")

    print("=" * 82)

    if save:
        results["_valid"] = True
        torch.save(results, _RESULTS_PATH)
        print("\nAblation results saved.")

    _plot_ablation({k: v for k, v in results.items() if k != "_valid"})
    return results


def load_ablation_results():
    if not os.path.exists(_RESULTS_PATH):
        raise FileNotFoundError("No ablation results found. Run run_sensor_ablation() first.")
    return torch.load(_RESULTS_PATH, map_location="cpu", weights_only=False)


def print_marginal_contributions(results: dict):
    """Prints, for each sensor, how much recovered accuracy the full
    3-sensor posterior gains over the best pair that excludes it -- i.e.
    each sensor's marginal contribution. Directly answers Reviewer B's
    'GradCAM is doing the heavy lifting' concern with numbers rather than
    assertion.
    """
    full = results["ORB+FS+GC"]["recovered_acc"]
    pair_missing = {
        "orb": results["FS+GC"]["recovered_acc"],
        "fs":  results["ORB+GC"]["recovered_acc"],
        "gc":  results["ORB+FS"]["recovered_acc"],
    }
    single = {
        "orb": results["ORB"]["recovered_acc"],
        "fs":  results["FS"]["recovered_acc"],
        "gc":  results["GC"]["recovered_acc"],
    }
    print("\nMarginal contribution of each sensor (recovered accuracy):")
    print(f"{'Sensor':<8} {'Alone':>10} {'Full - w/o it':>16}")
    print("-" * 38)
    for s in ["orb", "fs", "gc"]:
        marginal = full - pair_missing[s]
        print(f"{s.upper():<8} {single[s]:>9.1f}% {marginal:>+15.1f}pp")


def _plot_ablation(results: dict):
    import matplotlib.pyplot as plt

    order = ["ORB", "FS", "GC", "ORB+FS", "ORB+GC", "FS+GC", "ORB+FS+GC"]
    keys = [k for k in order if k in results]

    recov = [results[k]["recovered_acc"] for k in keys]
    recov_err = np.array([[results[k]["recovered_acc"] - results[k]["rec_ci_low"],
                            results[k]["rec_ci_high"] - results[k]["recovered_acc"]] for k in keys]).T
    fpr = [results[k]["fpr"] for k in keys]

    colors = ["#EF6C00" if k == "ORB+FS+GC" else "#9E9E9E" for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y = np.arange(len(keys))

    axes[0].barh(y, recov, xerr=recov_err, color=colors, capsize=3,
                 error_kw={"linewidth": 1.2, "ecolor": "black"})
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(keys)
    axes[0].set_xlabel("Recovered accuracy (%)")
    axes[0].set_title("Sensor-subset ablation: recovered accuracy\n"
                       "(final_eval, n=1000, threshold retuned per subset, FPR<=1% target)")
    axes[0].set_xlim(0, 105)
    axes[0].grid(axis="x", alpha=0.3)
    for i, v in enumerate(recov):
        axes[0].text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=9)

    axes[1].barh(y, fpr, color=colors)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(keys)
    axes[1].set_xlabel("False positive rate (%)")
    axes[1].set_title("Sensor-subset ablation: false positive rate")
    axes[1].grid(axis="x", alpha=0.3)
    max_fpr = max(fpr) if max(fpr) > 0 else 1.0
    for i, v in enumerate(fpr):
        axes[1].text(v + max_fpr * 0.02, i, f"{v:.2f}%", va="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "sensor_ablation.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("Ablation plot saved.")