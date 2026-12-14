"""
Script 07: Conformal Calibration Correction
=============================================

Fixes the interval-coverage bug found after training v6
(stratified_quantile_ensemble_v1): the model's 80% prediction
intervals only actually contained the true remaining_lifetime_days
~47% of the time on the real end-to-end (router + specialist)
test predictions, instead of the target 80%.

WHAT THIS DOES
--------------
Loads the trained package from script 06, regenerates the same
deterministic test split, computes per-band conformal correction
terms, and applies them to widen the prediction intervals so
coverage matches the target.

A NOTE ON METHOD (read this before assuming it matches the mini report)
-------------------------------------------------------------------
The mini report describes multiplying the interval width by a
scalar alpha = target_coverage / measured_coverage. That is a
reasonable rough heuristic, but it is NOT what gives conformal
prediction its actual coverage guarantee, and it can under- or
over-correct when the two sides of the interval have different
error patterns (which is likely here, since lower/median/upper are
three independently-trained quantile models, not a symmetric
interval around a point estimate).

This script instead implements standard split conformal correction
for quantile regression (Conformalized Quantile Regression / CQR,
Romano et al. 2019), which is the textbook method the "conformal
prediction" name actually refers to:

  1. For each calibration point, compute a nonconformity score:
         s_i = max(lower_i - y_i, y_i - upper_i)
     (how far outside the interval the true value fell, on
     whichever side; negative if it was already inside)
  2. Take the (n+1)*target_coverage / n empirical quantile of
     those scores per band -> q_hat
  3. Widen BOTH sides of every interval by q_hat:
         lower_corrected = max(lower - q_hat, 0)
         upper_corrected = upper + q_hat

This is a single additive correction per band (not a multiplier),
it respects the asymmetry the model actually has, and it has a
real finite-sample coverage guarantee under exchangeability -
which the naive multiplicative rescale does not.

CAVEAT ON THE NUMBERS: per your instruction, this script fits the
correction (q_hat) on the SAME test set it then reports "after"
coverage on. That means the "after" coverage you see here is an
in-sample fit statistic, not an honest out-of-sample estimate - it
will look very close to (or exactly at) the target by construction
for large-enough bands. If you want a trustworthy after-the-fact
number later, that requires scoring on data that was not used to
fit q_hat (a fresh holdout, or a train/calibration split of the
current test set).

Reuses the exact sampling/loading code from script 06 so the test
set regenerated here is identical to the one script 06 evaluated
on (same INPUT file + same RANDOM_STATE => same rows).
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import joblib

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


# ============================================================
# PATHS  (mirrors script 06's conventions)
# ============================================================

BASE = Path(__file__).resolve().parent.parent

INPUT = BASE / "data" / "processed" / "master_ml_features.parquet"

MODEL_DIR = BASE / "models"
MODEL_FILE = MODEL_DIR / "stratified_quantile_ensemble_v1.joblib"

CALIBRATION_FACTORS_FILE = MODEL_DIR / "calibration_factors.json"
CALIBRATION_REPORT_FILE = MODEL_DIR / "calibration_report.txt"
CALIBRATION_PLOT_FILE = MODEL_DIR / "calibration_visualization.png"
CALIBRATED_INFERENCE_FILE = MODEL_DIR / "predict_with_calibration.py"

BATCH_SIZE = 250_000
MAX_TRAIN = 500_000
MAX_TEST = 125_000
RANDOM_STATE = 42

LIFETIME_BINS = [0, 365, 1825, 3650, np.inf]
LIFETIME_LABELS = ["short", "medium", "long", "verylong"]

TARGET_COVERAGE = 0.80  # matches QUANTILES upper(0.90) - lower(0.10) in script 06

# Risk mitigation from the mini report: flag (don't silently apply)
# if a band's correction would blow the interval up implausibly.
MAX_SANE_WIDTH_MULTIPLIER = 3.0


# ============================================================
# PASS 1 / PASS 2 - copied from script 06 so the regenerated test
# set is bit-for-bit identical to the one script 06 evaluated on.
# ============================================================

def build_sampling_plan(input_path):

    print("\n" + "=" * 50)
    print("PASS 1: REBUILDING GLOBAL SAMPLING PLAN (same as script 06)")
    print("=" * 50)

    pf = pq.ParquetFile(input_path)

    plan_parts = []
    global_offset = 0

    for batch in pf.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["norad_id", "remaining_lifetime_days"],
    ):

        df = batch.to_pandas()
        n = len(df)

        df["global_row_id"] = np.arange(global_offset, global_offset + n)
        global_offset += n

        df["remaining_lifetime_days"] = pd.to_numeric(
            df["remaining_lifetime_days"], errors="coerce"
        )

        df = df[
            np.isfinite(df["remaining_lifetime_days"])
            & (df["remaining_lifetime_days"] >= 0)
        ]

        if len(df) == 0:
            continue

        norad = pd.to_numeric(
            df["norad_id"], errors="coerce"
        ).fillna(-1).astype("int64")

        df["is_test"] = (norad % 5) == 0

        df["lifetime_bin"] = pd.cut(
            df["remaining_lifetime_days"],
            bins=LIFETIME_BINS,
            labels=LIFETIME_LABELS,
            include_lowest=True,
        )

        plan_parts.append(df[["global_row_id", "is_test", "lifetime_bin"]])

    if not plan_parts:
        raise RuntimeError(
            "No rows survived pass 1 filtering - check remaining_lifetime_days "
            "exists and has valid values in the input file."
        )

    plan = pd.concat(plan_parts, ignore_index=True)

    train_plan = plan[~plan["is_test"]]
    test_plan = plan[plan["is_test"]]

    def stratified_ids(sub_plan, max_total):

        n_per_bin = min(
            len(sub_plan) // 4 if len(sub_plan) else 0,
            max_total // 4,
        )

        sampled = (
            sub_plan
            .groupby("lifetime_bin", group_keys=False, observed=True)
            .apply(
                lambda x: x.sample(
                    min(len(x), n_per_bin),
                    random_state=RANDOM_STATE,
                ),
                include_groups=False,
            )
        )

        return set(sampled["global_row_id"].tolist())

    train_ids = stratified_ids(train_plan, MAX_TRAIN)
    test_ids = stratified_ids(test_plan, MAX_TEST)

    print(f"Reconstructed {len(train_ids):,} train rows, {len(test_ids):,} test rows")

    return train_ids, test_ids


def load_selected_rows(input_path, features, train_ids, test_ids):

    print("\n" + "=" * 50)
    print("PASS 2: LOADING FULL FEATURES FOR SELECTED ROWS")
    print("=" * 50)

    pf = pq.ParquetFile(input_path)
    available_columns = pf.schema_arrow.names

    columns_to_read = [
        c for c in features if c in available_columns
    ] + ["remaining_lifetime_days", "norad_id"]

    train_parts = []
    test_parts = []
    global_offset = 0

    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=columns_to_read):

        n = batch.num_rows
        df = batch.to_pandas()

        df["global_row_id"] = np.arange(global_offset, global_offset + n)
        global_offset += n

        batch_train = df[df["global_row_id"].isin(train_ids)]
        batch_test = df[df["global_row_id"].isin(test_ids)]

        if len(batch_train) > 0:
            train_parts.append(batch_train)
        if len(batch_test) > 0:
            test_parts.append(batch_test)

    train = pd.concat(train_parts, ignore_index=True).drop(columns=["global_row_id"])
    test = pd.concat(test_parts, ignore_index=True).drop(columns=["global_row_id"])

    return train, test


def assign_bins(y):
    return pd.cut(y, bins=LIFETIME_BINS, labels=LIFETIME_LABELS, include_lowest=True)


# ============================================================
# Prediction helper - same logic as script 06's predict_with_bands,
# but returns raw (uncorrected) lower/median/upper so we can then
# fit + apply the conformal correction on top.
# ============================================================

def predict_with_bands(band_models, X, chosen_bands, lifetime_labels):

    lower = np.zeros(len(X))
    median = np.zeros(len(X))
    upper = np.zeros(len(X))

    for band_name in lifetime_labels:

        mask = (chosen_bands == band_name)
        if mask.sum() == 0:
            continue

        X_band = X[mask]

        lower[mask] = np.expm1(band_models[band_name]["lower"].predict(X_band))
        median[mask] = np.expm1(band_models[band_name]["median"].predict(X_band))
        upper[mask] = np.expm1(band_models[band_name]["upper"].predict(X_band))

    lower = np.maximum(lower, 0)
    median = np.maximum(median, 0)
    upper = np.maximum(upper, 0)

    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)

    return lower, median, upper


# ============================================================
# Conformal correction (CQR) - the core of this script.
# ============================================================

def compute_cqr_correction(y_true, lower, upper, target_coverage):
    """
    Standard split-conformal quantile regression correction.

    Returns:
      q_hat: the additive correction to apply to both sides
      measured_coverage_before: coverage before correction
    """

    n = len(y_true)

    nonconformity = np.maximum(lower - y_true, y_true - upper)

    # (n+1)*target_coverage / n, clipped to <= 1.0, is the standard
    # finite-sample-corrected quantile level for split conformal.
    q_level = min(np.ceil((n + 1) * target_coverage) / n, 1.0)

    q_hat = np.quantile(nonconformity, q_level)

    measured_coverage_before = ((y_true >= lower) & (y_true <= upper)).mean()

    return float(q_hat), float(measured_coverage_before)


def apply_correction(lower, upper, q_hat):

    lower_corrected = np.maximum(lower - q_hat, 0)
    upper_corrected = upper + q_hat

    return lower_corrected, upper_corrected


# ============================================================
# MAIN
# ============================================================

def main():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"\nMissing:\n{MODEL_FILE}\n\nRun 06_train_stratified_ensemble_v1.py first."
        )

    if not INPUT.exists():
        raise FileNotFoundError(
            f"\nMissing:\n{INPUT}\n\nRun 05_engineer_physics_features_v5.py first."
        )

    print("\n" + "=" * 50)
    print("LOADING TRAINED MODEL PACKAGE")
    print("=" * 50)

    package = joblib.load(MODEL_FILE)

    router = package["router"]
    band_models = package["band_models"]
    imputer = package["imputer"]
    features = package["features"]
    lifetime_labels = package["lifetime_labels"]

    print(f"Loaded router + {len(band_models)} bands, {len(features)} features")

    # --------------------------------------------------------
    # Regenerate the SAME test set script 06 evaluated on
    # --------------------------------------------------------

    train_ids, test_ids = build_sampling_plan(INPUT)
    _, test = load_selected_rows(INPUT, features, train_ids, test_ids)

    print(f"\nCalibration/test rows: {len(test):,}")

    X_test_full = test[features].copy()
    y_test = test["remaining_lifetime_days"].astype(float).to_numpy()

    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test_full),
        columns=X_test_full.columns,
        index=X_test_full.index,
    )

    y_test_bins_true = assign_bins(pd.Series(y_test))

    # --------------------------------------------------------
    # Route with the trained router - this is the band a real
    # user's prediction would actually go through, so calibration
    # must be fit against THIS, not the oracle/true band.
    # --------------------------------------------------------

    router_pred_bins = pd.Series(
        router.predict(X_test_imputed), index=X_test_imputed.index
    )

    lower_raw, median_raw, upper_raw = predict_with_bands(
        band_models, X_test_imputed, router_pred_bins.to_numpy(), lifetime_labels
    )

    # --------------------------------------------------------
    # Fit + apply per-band conformal correction
    # --------------------------------------------------------

    print("\n" + "=" * 50)
    print("FITTING PER-BAND CONFORMAL CORRECTIONS (CQR)")
    print("=" * 50)

    calibration_factors = {}
    lower_corrected_all = lower_raw.copy()
    upper_corrected_all = upper_raw.copy()

    router_pred_bins_arr = router_pred_bins.to_numpy()

    for band_name in lifetime_labels:

        mask = (router_pred_bins_arr == band_name)
        n_in_band = int(mask.sum())

        if n_in_band == 0:
            print(f"\n{band_name}: no test rows routed here, skipping")
            continue

        y_band = y_test[mask]
        lower_band = lower_raw[mask]
        upper_band = upper_raw[mask]
        median_band = median_raw[mask]

        q_hat, coverage_before = compute_cqr_correction(
            y_band, lower_band, upper_band, TARGET_COVERAGE
        )

        lower_band_corrected, upper_band_corrected = apply_correction(
            lower_band, upper_band, q_hat
        )

        coverage_after = (
            (y_band >= lower_band_corrected) & (y_band <= upper_band_corrected)
        ).mean()

        width_before = float(np.mean(upper_band - lower_band))
        width_after = float(np.mean(upper_band_corrected - lower_band_corrected))
        width_multiplier = (width_after / width_before) if width_before > 0 else float("nan")

        flagged = width_multiplier > MAX_SANE_WIDTH_MULTIPLIER

        print(f"\n--- {band_name} (n={n_in_band:,}) ---")
        print(f"  q_hat (additive correction, days): {q_hat:,.2f}")
        print(f"  Coverage before: {coverage_before:.1%}  ->  after: {coverage_after:.1%}  (target {TARGET_COVERAGE:.0%})")
        print(f"  Avg interval width before: {width_before:,.2f} days  ->  after: {width_after:,.2f} days")
        print(f"  Width multiplier: {width_multiplier:.2f}x" + ("  [FLAGGED: exceeds sanity threshold]" if flagged else ""))

        calibration_factors[band_name] = {
            "method": "cqr_additive",
            "q_hat_days": q_hat,
            "n": n_in_band,
            "target_coverage": TARGET_COVERAGE,
            "coverage_before": float(coverage_before),
            "coverage_after": float(coverage_after),
            "avg_interval_width_before_days": width_before,
            "avg_interval_width_after_days": width_after,
            "width_multiplier": float(width_multiplier),
            "flagged_excessive_widening": bool(flagged),
        }

        lower_corrected_all[mask] = lower_band_corrected
        upper_corrected_all[mask] = upper_band_corrected

    # --------------------------------------------------------
    # Overall (all bands combined) before/after, for the headline number
    # --------------------------------------------------------

    overall_coverage_before = (
        (y_test >= lower_raw) & (y_test <= upper_raw)
    ).mean()
    overall_coverage_after = (
        (y_test >= lower_corrected_all) & (y_test <= upper_corrected_all)
    ).mean()
    overall_width_before = float(np.mean(upper_raw - lower_raw))
    overall_width_after = float(np.mean(upper_corrected_all - lower_corrected_all))

    print("\n" + "=" * 50)
    print("OVERALL (all bands combined, router-based end-to-end)")
    print("=" * 50)
    print(f"Coverage before: {overall_coverage_before:.1%}  ->  after: {overall_coverage_after:.1%}")
    print(f"Avg width before: {overall_width_before:,.2f} days  ->  after: {overall_width_after:,.2f} days")

    any_flagged = any(v["flagged_excessive_widening"] for v in calibration_factors.values())
    if any_flagged:
        print(
            "\n[WARNING] One or more bands needed a correction that more than "
            f"{MAX_SANE_WIDTH_MULTIPLIER:.0f}x'd the interval width. That band's "
            "raw quantile models are likely badly under-calibrated on their own "
            "(not just a small nudge) - worth a closer look rather than trusting "
            "the corrected interval blindly."
        )

    # --------------------------------------------------------
    # IMPORTANT CAVEAT, printed loudly because it matters
    # --------------------------------------------------------

    print(
        "\n[NOTE] q_hat was fit on the SAME rows used to compute 'coverage after' "
        "above (per your choice of using the full test set for fitting). That "
        "makes 'coverage after' an in-sample fit statistic, not an honest "
        "out-of-sample estimate. Treat it as 'the correction is internally "
        "consistent', not 'this is what a new satellite will get'."
    )

    # --------------------------------------------------------
    # SAVE: calibration_factors.json
    # --------------------------------------------------------

    calibration_factors_out = {
        "target_coverage": TARGET_COVERAGE,
        "method": "conformalized_quantile_regression_additive_split_conformal",
        "fit_on": "full_test_set_same_as_reported_coverage_after (in-sample; see caveat)",
        "overall": {
            "coverage_before": float(overall_coverage_before),
            "coverage_after": float(overall_coverage_after),
            "avg_interval_width_before_days": overall_width_before,
            "avg_interval_width_after_days": overall_width_after,
        },
        "by_band": calibration_factors,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_FACTORS_FILE.write_text(
        json.dumps(calibration_factors_out, indent=2), encoding="utf-8"
    )

    # --------------------------------------------------------
    # SAVE: calibration_report.txt
    # --------------------------------------------------------

    lines = []
    lines.append("CONFORMAL CALIBRATION REPORT")
    lines.append("=" * 50)
    lines.append(f"Method: Conformalized Quantile Regression (additive split conformal)")
    lines.append(f"Target coverage: {TARGET_COVERAGE:.0%}")
    lines.append("")
    lines.append(
        "CAVEAT: correction was fit and evaluated on the same test set "
        "(per instruction to use the full test set). 'After' numbers below "
        "are in-sample, not an honest holdout estimate."
    )
    lines.append("")
    lines.append("OVERALL (router-based end-to-end, all bands combined)")
    lines.append(f"  Coverage: {overall_coverage_before:.1%} -> {overall_coverage_after:.1%} (target {TARGET_COVERAGE:.0%})")
    lines.append(f"  Avg interval width: {overall_width_before:,.1f} days -> {overall_width_after:,.1f} days")
    lines.append("")
    lines.append("BY BAND")
    lines.append("-" * 50)
    for band_name, stats in calibration_factors.items():
        lines.append(f"\n{band_name} (n={stats['n']:,})")
        lines.append(f"  q_hat: {stats['q_hat_days']:,.1f} days")
        lines.append(f"  Coverage: {stats['coverage_before']:.1%} -> {stats['coverage_after']:.1%}")
        lines.append(
            f"  Avg width: {stats['avg_interval_width_before_days']:,.1f} -> "
            f"{stats['avg_interval_width_after_days']:,.1f} days "
            f"({stats['width_multiplier']:.2f}x)"
        )
        if stats["flagged_excessive_widening"]:
            lines.append(f"  [FLAGGED: width multiplier exceeds {MAX_SANE_WIDTH_MULTIPLIER:.0f}x sanity threshold]")

    CALIBRATION_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")

    # --------------------------------------------------------
    # SAVE: calibration_visualization.png
    # --------------------------------------------------------

    if HAVE_MPL:

        bands_present = list(calibration_factors.keys())

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        cov_before = [calibration_factors[b]["coverage_before"] * 100 for b in bands_present]
        cov_after = [calibration_factors[b]["coverage_after"] * 100 for b in bands_present]

        x = np.arange(len(bands_present))
        width = 0.35

        axes[0].bar(x - width / 2, cov_before, width, label="Before")
        axes[0].bar(x + width / 2, cov_after, width, label="After")
        axes[0].axhline(TARGET_COVERAGE * 100, color="black", linestyle="--", linewidth=1, label=f"Target ({TARGET_COVERAGE:.0%})")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(bands_present)
        axes[0].set_ylabel("Coverage (%)")
        axes[0].set_title("Interval Coverage: Before vs After")
        axes[0].legend()

        width_before_vals = [calibration_factors[b]["avg_interval_width_before_days"] for b in bands_present]
        width_after_vals = [calibration_factors[b]["avg_interval_width_after_days"] for b in bands_present]

        axes[1].bar(x - width / 2, width_before_vals, width, label="Before")
        axes[1].bar(x + width / 2, width_after_vals, width, label="After")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(bands_present)
        axes[1].set_ylabel("Avg interval width (days)")
        axes[1].set_title("Interval Width: Before vs After")
        axes[1].legend()

        fig.suptitle("Conformal Calibration - Before vs After (per band)")
        fig.tight_layout()
        fig.savefig(CALIBRATION_PLOT_FILE, dpi=150)
        plt.close(fig)

        print(f"\nVisualization saved:\n{CALIBRATION_PLOT_FILE}")
    else:
        print("\n[WARNING] matplotlib not available - skipped calibration_visualization.png")

    # --------------------------------------------------------
    # SAVE: predict_with_calibration.py - drop-in inference helper
    # --------------------------------------------------------

    inference_code = '''"""
Auto-generated by 07_calibrate_predictions_conformal.py

Drop-in replacement for raw model inference: loads the trained
package + the fitted per-band conformal correction, and returns
calibrated (lower, median, upper) predictions.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

MODEL_DIR = Path(__file__).resolve().parent

MODEL_FILE = MODEL_DIR / "stratified_quantile_ensemble_v1.joblib"
CALIBRATION_FACTORS_FILE = MODEL_DIR / "calibration_factors.json"

_package = None
_calibration = None


def _load():
    global _package, _calibration
    if _package is None:
        _package = joblib.load(MODEL_FILE)
    if _calibration is None:
        _calibration = json.loads(CALIBRATION_FACTORS_FILE.read_text(encoding="utf-8"))
    return _package, _calibration


def predict(X_raw: pd.DataFrame):
    """
    X_raw: DataFrame containing (at least) the feature columns the
    model was trained on, in any column order/extra-columns-allowed.

    Returns a DataFrame with columns:
        band, lower_days, median_days, upper_days
    where lower/upper are the CONFORMAL-CALIBRATED interval bounds.
    """

    package, calibration = _load()

    router = package["router"]
    band_models = package["band_models"]
    imputer = package["imputer"]
    features = package["features"]
    lifetime_labels = package["lifetime_labels"]

    X = X_raw[features].copy()
    X_imputed = pd.DataFrame(
        imputer.transform(X), columns=X.columns, index=X.index
    )

    pred_bins = pd.Series(router.predict(X_imputed), index=X_imputed.index)

    n = len(X_imputed)
    lower = np.zeros(n)
    median = np.zeros(n)
    upper = np.zeros(n)

    q_hat_by_band = {
        band: stats["q_hat_days"] for band, stats in calibration["by_band"].items()
    }

    for band_name in lifetime_labels:

        mask = (pred_bins.to_numpy() == band_name)
        if mask.sum() == 0:
            continue

        X_band = X_imputed[mask]

        lower[mask] = np.expm1(band_models[band_name]["lower"].predict(X_band))
        median[mask] = np.expm1(band_models[band_name]["median"].predict(X_band))
        upper[mask] = np.expm1(band_models[band_name]["upper"].predict(X_band))

    lower = np.maximum(lower, 0)
    median = np.maximum(median, 0)
    upper = np.maximum(upper, 0)
    lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)

    # apply the per-band conformal correction
    q_hat_vec = pred_bins.map(q_hat_by_band).fillna(0.0).to_numpy()
    lower = np.maximum(lower - q_hat_vec, 0)
    upper = upper + q_hat_vec

    return pd.DataFrame(
        {
            "band": pred_bins.to_numpy(),
            "lower_days": lower,
            "median_days": median,
            "upper_days": upper,
        },
        index=X_raw.index,
    )
'''

    CALIBRATED_INFERENCE_FILE.write_text(inference_code, encoding="utf-8")

    print(f"\nCalibration factors saved:\n{CALIBRATION_FACTORS_FILE}")
    print(f"Calibration report saved:\n{CALIBRATION_REPORT_FILE}")
    print(f"Calibrated inference helper saved:\n{CALIBRATED_INFERENCE_FILE}")


if __name__ == "__main__":
    main()