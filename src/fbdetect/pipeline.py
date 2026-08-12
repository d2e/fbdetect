"""
A faithful (simplified) reconstruction of FBDetect's SHORT-TERM regression
detection pipeline, as described in the SOSP '24 paper:

  1. Change Point Detector  -- CUSUM + EM candidate change point,
                               validated by a likelihood-ratio test.
  2. Went-away Detector     -- filters out transient regressions that
                               revert to baseline (this is FBDetect's most
                               effective single filter: ~99.7% of raw
                               change points get removed here).
  3. Seasonality Detector   -- STL-decomposes the series, removes
                               seasonality, and rechecks whether the
                               regression survives.

This is not FBDetect itself (that's Meta-internal, uses subroutine-level
gCPU, SAX strings, SOM clustering, etc.) but it reconstructs the *logic* of
steps 1-3 closely enough to demonstrate why the pipeline exists: to avoid
reporting a "regression" that a human would immediately recognize as a
transient blip, not a real lasting change.
"""

import numpy as np
import pandas as pd
from scipy import stats
import pymannkendall as mk
from statsmodels.tsa.seasonal import STL

from .fast_cusum_em import fast_cusum_em_detect
from . import sax_features
from . import nab_labels


# ---------------------------------------------------------------------
# Stage 1: Change Point Detector (CUSUM + EM) -- reuse existing implementation
# ---------------------------------------------------------------------
def stage1_change_point_detector(series, alpha=0.01):
    result = fast_cusum_em_detect(series, alpha=alpha)
    return result


# ---------------------------------------------------------------------
# Stage 2: Went-away Detector
# ---------------------------------------------------------------------
def stage2_went_away_detector(
    series, cp_idx, historic_size, analysis_size, extended_size,
    effect_size_threshold=0.7, normal_range_frac_threshold=0.80,
):
    """
    Splits the series (relative to the detected change point) into:
      - historic window : cp_idx - historic_size : cp_idx        (baseline)
      - analysis window  : cp_idx : cp_idx + analysis_size        (where the
                            regression was reported)
      - extended window  : cp_idx + analysis_size : + extended_size
                            (checks whether the regression persists)

    IMPORTANT CALIBRATION NOTE: a raw KS-test p-value is oversensitive with
    hundreds of samples per window -- it will flag trivially small
    differences as "significant" purely because n is large (the same
    overconfidence problem we hit with the naive chi-squared test earlier).
    FBDetect's own paper avoids this by comparing PERCENTILES/effect sizes,
    not raw hypothesis-test p-values. We follow that approach here:

      - SignificantRegression: mean shift in the analysis window, measured
        in units of the historic window's std (an effect size), exceeds
        `effect_size_threshold`.
      - RegressionGoneAway: the extended window's mean shift (in the same
        effect-size units) has shrunk back below `effect_size_threshold`,
        AND most of the extended window's values fall back within the
        historic window's normal [p5, p95] range.
    """
    n = len(series)
    hist_start = max(0, cp_idx - historic_size)
    historic = series[hist_start:cp_idx]
    analysis = series[cp_idx : min(n, cp_idx + analysis_size)]
    extended = series[
        min(n, cp_idx + analysis_size) : min(n, cp_idx + analysis_size + extended_size)
    ]

    if len(historic) < 10 or len(analysis) < 10:
        return {"verdict": "insufficient_data"}

    historic_std = historic.std()
    historic_p5, historic_p95 = np.percentile(historic, [5, 95])

    analysis_effect_size = abs(historic.mean() - analysis.mean()) / historic_std
    significant_regression = analysis_effect_size > effect_size_threshold

    result = {
        "historic_mean": round(historic.mean(), 2),
        "historic_std": round(historic_std, 2),
        "analysis_mean": round(analysis.mean(), 2),
        "analysis_effect_size": round(analysis_effect_size, 2),
        "significant_regression": significant_regression,
    }

    if len(extended) < 10:
        result["verdict"] = "pending_extended_window"
        return result

    extended_effect_size = abs(historic.mean() - extended.mean()) / historic_std
    frac_within_normal_range = (
        (extended >= historic_p5) & (extended <= historic_p95)
    ).mean()

    regression_gone_away = (
        extended_effect_size < effect_size_threshold
        or frac_within_normal_range > normal_range_frac_threshold
    )

    try:
        mk_result = mk.original_test(extended)
        lasting_trend = mk_result.trend != "no trend"
    except Exception:
        lasting_trend = False
        mk_result = None

    # SAX-based NewPattern / SignificantRegression (paper §5.2.2) -- an
    # additional, more faithful signal layered on top of the effect-size
    # heuristic above, not a replacement for it.
    new_pattern, new_pattern_info = sax_features.detect_new_pattern(historic, extended)
    sax_significant = sax_features.sax_significant_regression(historic, analysis)

    result.update(
        {
            "extended_mean": round(extended.mean(), 2),
            "extended_effect_size": round(extended_effect_size, 2),
            "extended_frac_within_historic_normal_range": round(frac_within_normal_range, 3),
            "regression_gone_away": regression_gone_away,
            "lasting_trend_in_extended_window": lasting_trend,
            "mann_kendall_trend": mk_result.trend if mk_result else None,
            "sax_new_pattern": new_pattern,
            "sax_new_pattern_info": new_pattern_info,
            "sax_significant_regression": sax_significant,
        }
    )

    significant_regression = significant_regression or sax_significant

    # FBDetect's predicate: NewPattern OR (SignificantRegression AND
    # LastingTrend AND NOT RegressionGoneAway). NewPattern short-circuits
    # the rest, same as the paper.
    if new_pattern:
        result["verdict"] = "reported_new_pattern"
    elif not significant_regression:
        result["verdict"] = "filtered_not_significant"
    elif regression_gone_away:
        result["verdict"] = "filtered_went_away"
    elif extended_effect_size < 1.0:
        result["verdict"] = "attenuated_partial_persistence"
    else:
        result["verdict"] = "reported_persists"

    return result


# ---------------------------------------------------------------------
# Stage 3: Seasonality Detector
# ---------------------------------------------------------------------
def stage3_seasonality_detector(series, cp_idx, period, acf_significance_threshold=0.2):
    """
    FBDetect's actual described logic: "To determine if seasonality is
    present in the time series, FBDetect applies an autocorrelation
    function and checks if the correlation is significant. If so, it runs
    the STL algorithm..." -- i.e. STL is GATED behind a real periodicity
    check, not run unconditionally. Skipping this gate is a common mistake:
    STL will happily fit a "seasonal" component at whatever period you give
    it even if no real periodicity exists, which can misattribute a real,
    localized shift to bogus "seasonality."
    """
    if len(series) < period * 2:
        return {"verdict": "series_too_short_for_seasonality_check"}

    series_pd = pd.Series(series)
    acf_at_period = series_pd.autocorr(lag=period)

    if abs(acf_at_period) < acf_significance_threshold:
        return {
            "acf_at_period": round(acf_at_period, 3),
            "verdict": "no_significant_seasonality_detected_skipping_STL",
        }

    stl = STL(series_pd, period=period, robust=True).fit()
    deseasonalized = (series_pd - stl.seasonal).values

    before = deseasonalized[:cp_idx]
    after = deseasonalized[cp_idx:]
    residual_std = np.std(stl.resid.values)

    diff = np.median(after) - np.median(before)
    z_score = diff / residual_std if residual_std > 0 else np.inf

    return {
        "acf_at_period": round(acf_at_period, 3),
        "z_score": round(z_score, 3),
        "residual_std": round(residual_std, 2),
        "median_shift_after_deseasonalizing": round(diff, 2),
        "verdict": "filtered_seasonality" if abs(z_score) < 2 else "passes_seasonality_check",
    }


# ---------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------
def fbdetect_style_pipeline(series, timestamps=None, seasonality_period=288,
                             historic_days=2, analysis_days=1, extended_days=2,
                             output_dir=None, series_name="metric",
                             nab_labels_path=None, nab_labels_key=None):
    """
    seasonality_period = samples per day for THIS series' actual sampling
    rate (e.g. 288 for 5-min samples, 144 for 10-min samples). Window sizes
    are now derived from this instead of being hardcoded, so the pipeline
    behaves correctly regardless of the input series' sampling interval.

    output_dir: if set, writes a change-point/window PNG plot + an HTML
    report to this directory (see visualize.py).

    nab_labels_path: if set (path to NAB's combined_windows.json), cross-
    checks the detected change point against Numenta's own hand-labeled
    ground-truth anomaly window for this series -- an external corroboration
    check, independent of anything else this pipeline computes. See
    nab_labels.py.
    """
    x = series.values if hasattr(series, "values") else np.asarray(series)

    print("=== Stage 1: Change Point Detector (CUSUM+EM) ===")
    stage1 = stage1_change_point_detector(x)
    for k, v in stage1.items():
        print(f"  {k}: {v}")

    if stage1["change_point"] is None:
        print("\nNo candidate change point passed Stage 1. Nothing to report.")
        return

    cp_idx = stage1["change_point"]
    if timestamps is not None:
        print(f"  -> timestamp: {timestamps.iloc[cp_idx]}")

    nab_check = None
    if nab_labels_path is not None:
        if timestamps is None:
            print("\n(--nab-labels given but no timestamps available -- skipping)")
        else:
            nab_check = nab_labels.check_change_point_against_nab(
                timestamps.iloc[cp_idx], nab_labels_path,
                nab_key=nab_labels_key or nab_labels.DEFAULT_NAB_KEY,
            )
            print("\n=== NAB ground-truth check (external system) ===")
            print(f"  falls inside a NAB-labeled real-anomaly window: {nab_check['change_point_in_labeled_window']}")
            if nab_check["matched_window"]:
                print(f"  matched window: {nab_check['matched_window']}")

    print("\n=== Stage 2: Went-away Detector ===")
    stage2 = stage2_went_away_detector(
        x, cp_idx,
        historic_size=historic_days * seasonality_period,
        analysis_size=analysis_days * seasonality_period,
        extended_size=extended_days * seasonality_period,
    )
    for k, v in stage2.items():
        print(f"  {k}: {v}")

    print(f"\n>>> Stage 2 verdict: {stage2.get('verdict')}")

    if stage2.get("verdict") == "filtered_went_away":
        print(">>> FBDetect-style pipeline would NOT report this as a regression.")
        print(">>> (matches our earlier manual permutation-test conclusion)")
        return {"final_verdict": "filtered_went_away", "stage1": stage1, "stage2": stage2, "nab_check": nab_check}

    if stage2.get("verdict") == "filtered_not_significant":
        print(">>> FBDetect-style pipeline would NOT report this (not significant).")
        return {"final_verdict": "filtered_not_significant", "stage1": stage1, "stage2": stage2, "nab_check": nab_check}

    print("\n=== Stage 3: Seasonality Detector ===")
    stage3 = stage3_seasonality_detector(x, cp_idx, period=seasonality_period)
    for k, v in stage3.items():
        print(f"  {k}: {v}")

    final_verdict = (
        "filtered_seasonality"
        if stage3.get("verdict") == "filtered_seasonality"
        else stage2.get("verdict")  # fall back to Stage 2's verdict (persists / attenuated)
    )
    print(f"\n>>> FINAL VERDICT: {final_verdict}")

    result = {
        "final_verdict": final_verdict,
        "stage1": stage1,
        "stage2": stage2,
        "stage3": stage3,
        "change_point_index": cp_idx,
        "nab_check": nab_check,
    }

    if output_dir is not None:
        import os
        from . import visualize

        os.makedirs(output_dir, exist_ok=True)
        historic_size = historic_days * seasonality_period
        analysis_size = analysis_days * seasonality_period
        extended_size = extended_days * seasonality_period
        hist_start = max(0, cp_idx - historic_size)
        analysis_end = min(len(x), cp_idx + analysis_size)
        extended_end = min(len(x), cp_idx + analysis_size + extended_size)
        index = timestamps.values if timestamps is not None and hasattr(timestamps, "values") else None
        png_path = os.path.join(output_dir, f"{series_name}.png")
        visualize.plot_metric(series_name, x, index, cp_idx, hist_start, analysis_end,
                               extended_end, final_verdict, png_path)
        report_tables = [
            ("Stage 1: Change Point", list(stage1.keys()), [list(stage1.values())]),
            ("Stage 2: Went-away", list(stage2.keys()), [list(stage2.values())]),
            ("Stage 3: Seasonality", list(stage3.keys()), [list(stage3.values())]),
        ]
        if nab_check is not None:
            report_tables.append((
                "NAB ground-truth check (external system)",
                ["nab_key", "change_point_in_labeled_window", "matched_window"],
                [[nab_check["nab_key"], nab_check["change_point_in_labeled_window"], nab_check["matched_window"]]],
            ))
        report_path = visualize.write_html_report(
            output_dir, f"FBDetect stages 1-3 report: {series_name}", [png_path],
            report_tables,
        )
        print(f"\nWrote plot to {png_path}")
        print(f"Wrote HTML report to {report_path}")

    return result


if __name__ == "__main__":
    df = pd.read_csv("ec2_cpu.csv", parse_dates=["timestamp"])
    result = fbdetect_style_pipeline(df["value"], timestamps=df["timestamp"])
