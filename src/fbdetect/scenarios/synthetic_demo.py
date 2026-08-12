"""
A realistic synthetic scenario built specifically to exercise all 7 stages:

  - `cpu_pct` and `p99_latency_ms` both regress at the SAME time, from the
    SAME root cause (a bad deploy) -> should get merged by SOMDedup /
    PairwiseDedup and correctly root-caused to "deploy_4521".
  - `total_bytes_served` also jumps at the same time, but ONLY because
    `request_volume` jumped too (a traffic spike, not a real regression) ->
    should be caught and filtered by the Cost-shift Detector.
  - `disk_io_ms` has its own, unrelated, earlier regression from a
    different deploy -> should NOT be merged with the CPU/latency group,
    and should be root-caused to a DIFFERENT change.
  - A changelog with several irrelevant entries plus the two real causal
    deploys, to test whether Stage 7 finds the right ones.
"""

import numpy as np
import pandas as pd
from ..full_pipeline import run_full_pipeline


def build_demo_scenario():
    np.random.seed(7)

    n = 2000
    freq = "5min"
    index = pd.date_range("2025-01-01", periods=n, freq=freq)

    # --- Shared root cause: deploy_4521 at index 1200, degrades CPU + latency together ---
    cpu = np.concatenate([
        np.random.normal(30, 3, 1200),
        np.random.normal(42, 3, n - 1200),   # real regression
    ])
    p99_latency = np.concatenate([
        np.random.normal(120, 15, 1200),
        np.random.normal(210, 20, n - 1200),  # real, correlated regression
    ])

    # --- Traffic spike at the same time: volume-driven, NOT a real per-request regression ---
    request_volume = np.concatenate([
        np.random.normal(1000, 100, 1200),
        np.random.normal(1800, 150, n - 1200),   # volume nearly doubles
    ])
    total_bytes_served = request_volume * 500 + np.random.normal(0, 5000, n)  # scales with volume -> cost shift

    # --- Unrelated, earlier regression from a DIFFERENT deploy ---
    disk_io_ms = np.concatenate([
        np.random.normal(8, 1, 600),
        np.random.normal(14, 1.5, n - 600),   # real, but unrelated regression
    ])

    metrics = {
        "cpu_pct": pd.Series(cpu, index=index),
        "p99_latency_ms": pd.Series(p99_latency, index=index),
        "total_bytes_served": pd.Series(total_bytes_served, index=index),
        "request_volume": pd.Series(request_volume, index=index),
        "disk_io_ms": pd.Series(disk_io_ms, index=index),
    }

    # --- Changelog: mix of relevant and irrelevant changes ---
    changelog = [
        {"timestamp": index[600] - pd.Timedelta(minutes=10), "description": "bump disk IO queue depth config for storage layer",
         "change_id": "config_9981"},
        {"timestamp": index[1200] - pd.Timedelta(minutes=15), "description": "deploy new request handler with added CPU-heavy validation logic",
         "change_id": "deploy_4521"},
        {"timestamp": index[1200] - pd.Timedelta(hours=3), "description": "update internal documentation for onboarding",
         "change_id": "docs_1123"},
        {"timestamp": index[300], "description": "unrelated feature flag rollout for mobile app",
         "change_id": "flag_2210"},
    ]

    return metrics, changelog


if __name__ == "__main__":
    metrics, changelog = build_demo_scenario()
    results = run_full_pipeline(
        metrics, changelog,
        seasonality_period=288,  # 5-min samples -> 288/day
        historic_days=2, analysis_days=1, extended_days=2,
        cost_domain_metrics={"total_bytes_served"},  # only this metric is additive/summable
    )
