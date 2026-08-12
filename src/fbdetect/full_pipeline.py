"""
Full 7-stage reconstruction of FBDetect's regression detection pipeline
(SOSP '24), extending the earlier 3-stage version (change point -> went-away
-> seasonality) with the remaining 4 stages:

  4. SOMDedup            -- fast first-pass clustering of regressions likely
                             caused by the same root cause (same analysis
                             window, similar metrics).
  5. Cost-shift Detector -- filters out "regressions" that are really just
                             cost moving between correlated metrics (e.g. a
                             metric rose only because volume rose, not
                             because per-unit cost rose).
  6. PairwiseDedup       -- slower, higher-accuracy second clustering pass,
                             merging remaining regressions across different
                             metrics and time windows using correlation and
                             text similarity.
  7. Root Cause Analysis -- ranks candidate deploys/config changes by
                             relevance to a detected regression.

IMPORTANT HONESTY NOTE: stages 4-7 only produce meaningful output when you
have (a) MULTIPLE metrics that might share a root cause, and (b) a real
changelog of deploys/config changes to rank against. A single metric like
our EC2 CPU series has neither, so this file demonstrates stages 4-7 on a
realistic SYNTHETIC multi-metric scenario with a synthetic changelog --
stages 1-3 are the ones we validated on real production data earlier.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from minisom import MiniSom
from tsfresh.feature_extraction.feature_calculators import variance, fft_coefficient

from .pipeline import (
    stage1_change_point_detector,
    stage2_went_away_detector,
    stage3_seasonality_detector,
)


# ---------------------------------------------------------------------
# Stage 4: SOMDedup
# ---------------------------------------------------------------------
def stage4_som_dedup(regressions, grid_size=None):
    """
    regressions: list of dicts, each with at least:
        {"metric_name": str, "change_point_time": pd.Timestamp,
         "effect_size": float, "direction": +1/-1}

    Clusters regressions using a Self-Organizing Map over a small feature
    set (normalized time, effect size, direction), the way FBDetect uses
    SOM for a fast first dedup pass. FBDetect's own heuristic for grid
    size: L x L where L = ceil(n^0.25).
    """
    n = len(regressions)
    if n == 0:
        return []
    if n == 1:
        return [{"cluster_id": 0, "members": [regressions[0]], "representative": regressions[0]}]

    times = np.array([r["change_point_time"].timestamp() for r in regressions])
    times_norm = (times - times.min()) / (times.max() - times.min() + 1e-9)
    effect_sizes = np.array([r["effect_size"] for r in regressions])
    effect_norm = effect_sizes / (effect_sizes.max() + 1e-9)
    directions = np.array([r["direction"] for r in regressions])

    # "typical time-series metrics like Fourier frequencies, variance, and
    # change points" (paper §5.5.1) -- change point/effect/direction were
    # already here; variance and the two dominant FFT coefficient
    # magnitudes (via tsfresh) are the pieces the original reconstruction
    # was missing.
    variances = np.array([variance(r["_series"]) for r in regressions])
    variance_norm = variances / (variances.max() + 1e-9)
    fft_mags = np.array([
        [v for _, v in fft_coefficient(r["_series"], [{"coeff": 1, "attr": "abs"}, {"coeff": 2, "attr": "abs"}])]
        for r in regressions
    ])
    fft_norm = fft_mags / (fft_mags.max(axis=0) + 1e-9)

    features = np.column_stack([times_norm, effect_norm, directions, variance_norm, fft_norm])

    L = grid_size or max(2, int(np.ceil(n ** 0.25)) + 1)
    som = MiniSom(L, L, features.shape[1], sigma=0.8, learning_rate=0.5, random_seed=42)
    som.random_weights_init(features)
    som.train_random(features, 500)

    winners = [som.winner(f) for f in features]
    clusters = {}
    for i, w in enumerate(winners):
        clusters.setdefault(w, []).append(regressions[i])

    result = []
    for cid, (winner, members) in enumerate(clusters.items()):
        # ImportanceScore-style pick of representative (simplified: highest effect size)
        representative = max(members, key=lambda r: r["effect_size"])
        result.append({"cluster_id": cid, "members": members, "representative": representative})
    return result


# ---------------------------------------------------------------------
# Stage 5: Cost-shift Detector
# ---------------------------------------------------------------------
def stage5_cost_shift_detector(regression, related_series, cp_idx, window=100):
    """
    Checks whether a metric's apparent regression is just a byproduct of a
    correlated "cost domain" metric changing (e.g. CPU rose only because
    request volume rose -- not because per-request cost rose).

    related_series: the cost-domain metric (e.g. request count) as a numpy
    array aligned to the same index as the regressed metric.

    Returns updated regression dict with `is_cost_shift` and the
    volume-normalized effect size.
    """
    x = regression["_series"]
    before_metric = x[max(0, cp_idx - window):cp_idx].mean()
    after_metric = x[cp_idx:cp_idx + window].mean()

    before_related = related_series[max(0, cp_idx - window):cp_idx].mean()
    after_related = related_series[cp_idx:cp_idx + window].mean()

    # normalize metric by the related "cost domain" metric to get a
    # per-unit rate, then compare per-unit rates before/after
    eps = 1e-9
    rate_before = before_metric / (before_related + eps)
    rate_after = after_metric / (after_related + eps)
    rate_change = abs(rate_after - rate_before) / (rate_before + eps)

    raw_change = abs(after_metric - before_metric) / (before_metric + eps)

    # if the raw change is large but the per-unit rate barely moved, this is
    # a cost shift (volume changed, not actual per-unit performance)
    is_cost_shift = raw_change > 0.15 and rate_change < 0.05

    regression = dict(regression)
    regression.update({
        "raw_change_pct": round(raw_change * 100, 2),
        "rate_change_pct": round(rate_change * 100, 2),
        "is_cost_shift": is_cost_shift,
    })
    return regression


# ---------------------------------------------------------------------
# Stage 6: PairwiseDedup
# ---------------------------------------------------------------------
def stage6_pairwise_dedup(cluster_representatives, series_corr_threshold=0.7, name_sim_threshold=0.5):
    """
    Merges cluster representatives (output of Stage 4, post cost-shift
    filtering) across different metrics/time windows.

    FBDetect's own paper is explicit that this should NOT be a single
    blended similarity score: "Users can define the metrics to consider
    for merge... the similarity threshold for each feature, and how to
    combine multiple features... the merge may require all or a SUBSET
    of feature scores to exceed certain thresholds." We follow that:
    merge if EITHER the series correlation OR the name similarity clears
    its own threshold, rather than averaging the two into one number
    (averaging punishes a strong signal on one feature if the other
    feature happens to be weak/irrelevant, e.g. two metrics with
    completely different names but a near-identical shared root cause).
    """
    n = len(cluster_representatives)
    if n <= 1:
        return [{"group_id": 0, "members": cluster_representatives}] if cluster_representatives else []

    names = [r["metric_name"] for r in cluster_representatives]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
    name_vecs = vectorizer.fit_transform(names)
    name_sim = cosine_similarity(name_vecs)

    series_sim = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = cluster_representatives[i]["_series"], cluster_representatives[j]["_series"]
            min_len = min(len(s1), len(s2))
            if min_len > 5:
                corr = np.corrcoef(s1[:min_len], s2[:min_len])[0, 1]
                corr = 0 if np.isnan(corr) else corr
            else:
                corr = 0
            series_sim[i, j] = series_sim[j, i] = corr

    should_merge = (series_sim > series_corr_threshold) | (name_sim > name_sim_threshold)

    visited = set()
    groups = []
    for i in range(n):
        if i in visited:
            continue
        group = [i]
        visited.add(i)
        for j in range(i + 1, n):
            if j not in visited and should_merge[i, j]:
                group.append(j)
                visited.add(j)
        groups.append({
            "group_id": len(groups),
            "members": [cluster_representatives[k] for k in group],
            "max_series_corr": round(float(series_sim[np.ix_(group, group)].max()), 3),
        })
    return groups


# ---------------------------------------------------------------------
# Stage 7: Root Cause Analysis
# ---------------------------------------------------------------------
def stage7_root_cause_analysis(regression_group, changelog, lookback_hours=6, top_k=3):
    """
    changelog: list of dicts {"timestamp": pd.Timestamp, "description": str,
                               "change_id": str}

    Ranks candidate changes by:
      - time proximity to the regression's change point (closer = higher score)
      - text similarity between the change description and the metric name(s)
        involved in the regression group
    """
    representative = regression_group["members"][0]
    cp_time = representative["change_point_time"]
    metric_names_text = " ".join(m["metric_name"] for m in regression_group["members"])

    candidates = [
        c for c in changelog
        if 0 <= (cp_time - c["timestamp"]).total_seconds() <= lookback_hours * 3600
    ]
    if not candidates:
        return {"root_cause_candidates": [], "note": "no changes found in lookback window"}

    vectorizer = TfidfVectorizer(analyzer="word", stop_words="english")
    texts = [metric_names_text] + [c["description"] for c in candidates]
    try:
        tfidf = vectorizer.fit_transform(texts)
        text_sims = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
    except ValueError:
        text_sims = np.zeros(len(candidates))

    scored = []
    for c, text_sim in zip(candidates, text_sims):
        time_gap_hours = (cp_time - c["timestamp"]).total_seconds() / 3600
        time_score = 1 - (time_gap_hours / lookback_hours)  # closer = higher
        combined_score = 0.6 * time_score + 0.4 * text_sim
        scored.append({**c, "time_score": round(time_score, 3),
                        "text_sim": round(float(text_sim), 3),
                        "combined_score": round(float(combined_score), 3)})

    scored.sort(key=lambda c: -c["combined_score"])
    return {"root_cause_candidates": scored[:top_k]}


# ---------------------------------------------------------------------
# Full pipeline orchestration
# ---------------------------------------------------------------------
def run_full_pipeline(metrics_dict, changelog, seasonality_period=288,
                       historic_days=2, analysis_days=1, extended_days=2,
                       cost_domain_metrics=frozenset(), output_dir=None):
    """
    metrics_dict: {metric_name: pandas Series of values} -- multiple metrics
                  observed over the SAME time index.
    changelog: list of {"timestamp", "description", "change_id"}
    cost_domain_metrics: set of metric names that are ADDITIVE/summable
        (e.g. "total_bytes_served") and should therefore be checked against
        a volume-type reference metric for cost-shift false positives.
        Metrics not in this set (e.g. percentiles, percentages, rates) skip
        the cost-shift check entirely, since it wouldn't be meaningful.
    output_dir: if set, writes a per-metric change-point plot, a Stage 7
        root-cause score chart, and an HTML report to this directory.
    """
    import os
    if output_dir is not None:
        from . import visualize
        os.makedirs(output_dir, exist_ok=True)

    plot_paths = []
    raw_regressions = []

    print("=" * 70)
    print("STAGES 1-3: per-metric change point / went-away / seasonality")
    print("=" * 70)
    for name, series in metrics_dict.items():
        x = series.values
        s1 = stage1_change_point_detector(x)
        if s1["change_point"] is None:
            print(f"[{name}] no change point detected")
            continue
        cp_idx = s1["change_point"]
        s2 = stage2_went_away_detector(
            x, cp_idx, historic_size=historic_days * seasonality_period,
            analysis_size=analysis_days * seasonality_period,
            extended_size=extended_days * seasonality_period,
        )
        if s2.get("verdict") in ("filtered_went_away", "filtered_not_significant"):
            print(f"[{name}] filtered at Stage 2: {s2.get('verdict')}")
            continue
        s3 = stage3_seasonality_detector(x, cp_idx, period=seasonality_period)
        if s3.get("verdict") == "filtered_seasonality":
            print(f"[{name}] filtered at Stage 3: seasonality")
            continue

        direction = 1 if x[cp_idx:].mean() > x[:cp_idx].mean() else -1
        effect_size = s2.get("analysis_effect_size", 1.0)
        print(f"[{name}] SURVIVES stages 1-3: cp_idx={cp_idx}, effect_size={effect_size}, direction={direction}")

        if output_dir is not None:
            historic_size = historic_days * seasonality_period
            analysis_size = analysis_days * seasonality_period
            extended_size = extended_days * seasonality_period
            hist_start = max(0, cp_idx - historic_size)
            analysis_end = min(len(x), cp_idx + analysis_size)
            extended_end = min(len(x), cp_idx + analysis_size + extended_size)
            index = series.index.values if hasattr(series.index, "values") else None
            png_path = os.path.join(output_dir, f"{name}.png")
            visualize.plot_metric(name, x, index, cp_idx, hist_start, analysis_end,
                                   extended_end, s2.get("verdict"), png_path)
            plot_paths.append(png_path)

        raw_regressions.append({
            "metric_name": name,
            "change_point_index": cp_idx,
            "change_point_time": series.index[cp_idx] if hasattr(series.index, "__getitem__") else pd.Timestamp.now(),
            "effect_size": effect_size,
            "direction": direction,
            "_series": x,
        })

    if not raw_regressions:
        print("\nNo regressions survived stages 1-3. Nothing to dedup or root-cause.")
        return []

    print("\n" + "=" * 70)
    print("STAGE 4: SOMDedup (fast first-pass clustering)")
    print("=" * 70)
    som_clusters = stage4_som_dedup(raw_regressions)
    for c in som_clusters:
        member_names = [m["metric_name"] for m in c["members"]]
        print(f"cluster {c['cluster_id']}: {member_names} -> representative: {c['representative']['metric_name']}")

    print("\n" + "=" * 70)
    print("STAGE 5: Cost-shift Detector")
    print("=" * 70)
    # Check EVERY member of every cluster that's in cost_domain_metrics --
    # not just the cluster's chosen representative -- since a cost-shift
    # metric can get merged into a cluster alongside a real one (as
    # total_bytes_served merges with request_volume here) and would
    # otherwise never actually get checked.
    filtered_clusters = []
    for cluster in som_clusters:
        surviving_members = []
        for member in cluster["members"]:
            if member["metric_name"] in cost_domain_metrics and "request_volume" in metrics_dict \
               and member["metric_name"] != "request_volume":
                related = metrics_dict["request_volume"].values
                checked = stage5_cost_shift_detector(member, related, member["change_point_index"])
                status = "COST SHIFT (filtered)" if checked["is_cost_shift"] else "real change"
                print(f"[{member['metric_name']}] raw_change={checked['raw_change_pct']}%, "
                      f"rate_change={checked['rate_change_pct']}% -> {status}")
                if not checked["is_cost_shift"]:
                    surviving_members.append(checked)
            else:
                if member["metric_name"] in cost_domain_metrics:
                    print(f"[{member['metric_name']}] no request_volume reference available, keeping as-is")
                else:
                    print(f"[{member['metric_name']}] not a summable cost-domain metric, skipping normalization check")
                surviving_members.append(member)

        if surviving_members:
            new_rep = max(surviving_members, key=lambda r: r["effect_size"])
            filtered_clusters.append({**cluster, "members": surviving_members, "representative": new_rep})
        else:
            print(f"  (cluster {cluster['cluster_id']} fully filtered out as cost shift)")

    representatives = [c["representative"] for c in filtered_clusters]
    survivors = representatives

    if not survivors:
        print("\nAll candidates filtered as cost shifts.")
        return []

    print("\n" + "=" * 70)
    print("STAGE 6: PairwiseDedup (cross-metric merge)")
    print("=" * 70)
    pairwise_groups = stage6_pairwise_dedup(survivors)
    for g in pairwise_groups:
        names = [m["metric_name"] for m in g["members"]]
        corr_info = f" (max_series_corr={g.get('max_series_corr')})" if "max_series_corr" in g else ""
        print(f"group {g['group_id']}: {names}{corr_info}")

    print("\n" + "=" * 70)
    print("STAGE 7: Root Cause Analysis")
    print("=" * 70)
    final_results = []
    for g in pairwise_groups:
        rca = stage7_root_cause_analysis(g, changelog)
        names = [m["metric_name"] for m in g["members"]]
        print(f"\nRegression group: {names}")
        if rca["root_cause_candidates"]:
            for cand in rca["root_cause_candidates"]:
                print(f"  candidate: {cand['change_id']} \"{cand['description']}\" "
                      f"(score={cand['combined_score']}, time_score={cand['time_score']}, text_sim={cand['text_sim']})")
        else:
            print(f"  {rca.get('note')}")
        final_results.append({"group": g, "root_cause": rca})

    if output_dir is not None:
        score_chart = visualize.plot_root_cause_scores(
            final_results, os.path.join(output_dir, "root_cause_scores.png"))
        cluster_scatter = os.path.join(output_dir, "cluster_scatter.png")
        visualize.plot_cluster_scatter(raw_regressions, pairwise_groups, cluster_scatter)
        overlay_paths = []
        for g in pairwise_groups:
            p = visualize.plot_group_overlay(g, os.path.join(output_dir, f"group_{g['group_id']}_overlay.png"))
            if p:
                overlay_paths.append(p)

        cluster_rows = [
            (c["cluster_id"], ", ".join(m["metric_name"] for m in c["members"]), c["representative"]["metric_name"])
            for c in som_clusters
        ]
        group_rows = [
            (g["group_id"], ", ".join(m["metric_name"] for m in g["members"]), g.get("max_series_corr"))
            for g in pairwise_groups
        ]
        rca_rows = []
        for r in final_results:
            names = ", ".join(m["metric_name"] for m in r["group"]["members"])
            for cand in r["root_cause"].get("root_cause_candidates") or []:
                rca_rows.append((names, cand["change_id"], cand["description"],
                                  cand["combined_score"], cand["time_score"], cand["text_sim"]))

        images = [cluster_scatter] + overlay_paths + ([score_chart] if score_chart else []) + plot_paths
        report_path = visualize.write_html_report(
            output_dir, "FBDetect full pipeline report", images,
            [("Stage 4: SOMDedup clusters", ["cluster_id", "members", "representative"], cluster_rows),
             ("Stage 6: PairwiseDedup groups", ["group_id", "members", "max_series_corr"], group_rows),
             ("Stage 7: Root cause candidates", ["group", "change_id", "description", "combined_score", "time_score", "text_sim"], rca_rows)],
        )
        print(f"\nWrote {len(images)} plot(s) and HTML report to {report_path}")

    return final_results
