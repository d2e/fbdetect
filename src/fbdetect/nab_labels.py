"""
Optional external ground-truth check against NAB's own hand-labeled anomaly
windows (https://github.com/numenta/NAB), for the same ec2_cpu.csv series
used in --mode stages1-3. NAB ships `labels/combined_windows.json`, a JSON
object mapping each benchmark file's relative path to a list of
[start, end] ISO-timestamp windows that Numenta's own team manually
verified as real anomalies -- independent of anything this pipeline
computes itself.

This is a different kind of external corroboration than the changelog
correlation used in --mode full-real (stage 7): NAB's datasets have no
deploy log, so the question here is narrower -- "does our detected change
point fall inside the window Numenta's own team labeled as a real
anomaly?" That's not fetched automatically (the container has no network
access at runtime); download it once from NAB's repo and mount it
alongside data/, same as the CSVs themselves were fetched with curl.
"""
import json

import pandas as pd

DEFAULT_NAB_KEY = "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"


def load_nab_windows(labels_path, nab_key=DEFAULT_NAB_KEY):
    with open(labels_path) as f:
        labels = json.load(f)
    if nab_key not in labels:
        candidates = [k for k in labels if "ec2_cpu" in k]
        raise KeyError(
            f"{nab_key!r} not found in {labels_path}. Similar keys present: {candidates}"
        )
    return [(pd.Timestamp(start), pd.Timestamp(end)) for start, end in labels[nab_key]]


def check_change_point_against_nab(cp_timestamp, labels_path, nab_key=DEFAULT_NAB_KEY):
    windows = load_nab_windows(labels_path, nab_key)
    cp_timestamp = pd.Timestamp(cp_timestamp)

    matched = next(
        ((start, end) for start, end in windows if start <= cp_timestamp <= end),
        None,
    )

    return {
        "nab_key": nab_key,
        "nab_labeled_windows": [(str(s), str(e)) for s, e in windows],
        "change_point_in_labeled_window": matched is not None,
        "matched_window": (str(matched[0]), str(matched[1])) if matched else None,
    }
