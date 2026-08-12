#!/usr/bin/env python3
import argparse
import os
import sys

import pandas as pd

from .pipeline import fbdetect_style_pipeline


def run_stages_1_3(args):
    df = pd.read_csv(args.input, parse_dates=["timestamp"])
    fbdetect_style_pipeline(
        df["value"],
        timestamps=df["timestamp"],
        seasonality_period=args.seasonality_period,
        historic_days=args.historic_days,
        analysis_days=args.analysis_days,
        extended_days=args.extended_days,
        output_dir=args.output_dir,
        series_name=os.path.splitext(os.path.basename(args.input))[0],
        nab_labels_path=args.nab_labels,
        nab_labels_key=args.nab_key,
    )


def run_full_synthetic(args):
    # Stages 4-7 (dedup / cost-shift / root cause) need MULTIPLE metrics that
    # share a root cause plus a changelog -- this mode uses the synthetic
    # multi-metric scenario built for exactly that purpose.
    from .scenarios.synthetic_demo import build_demo_scenario
    from .full_pipeline import run_full_pipeline

    metrics, changelog = build_demo_scenario()
    run_full_pipeline(
        metrics, changelog,
        seasonality_period=288, historic_days=2, analysis_days=1, extended_days=2,
        cost_domain_metrics={"total_bytes_served"},
        output_dir=args.output_dir,
    )


def run_full_real(args):
    # Real multi-service microservice telemetry (BARO/RCAEval sample) with a
    # documented (not independently-verified) fault changelog entry -- see
    # real_rca.py's module docstring for exactly what's real vs not.
    from .scenarios.real_rca import run

    run(args.input, output_dir=args.output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Run the FBDetect-style pipeline. 'stages1-3' runs the real "
                    "change-point/went-away/seasonality detectors against a real "
                    "single-metric CSV. 'full-synthetic' runs all 7 stages against "
                    "a synthetic multi-metric scenario. 'full-real' runs all 7 "
                    "stages against real multi-service microservice telemetry."
    )
    parser.add_argument("--mode", choices=["stages1-3", "full-synthetic", "full-real"], default="stages1-3")
    parser.add_argument("--input", help="CSV path (required for stages1-3 and full-real)")
    parser.add_argument("--output-dir", help="if set, writes PNG plots + an HTML report here (mount a host volume to this path)")
    parser.add_argument("--seasonality-period", type=int, default=288, help="samples per day (default 288 = 5-min samples); only used by stages1-3")
    parser.add_argument("--historic-days", type=int, default=2)
    parser.add_argument("--analysis-days", type=int, default=1)
    parser.add_argument("--extended-days", type=int, default=2)
    parser.add_argument("--nab-labels", help="path to NAB's combined_windows.json (fetch from https://github.com/numenta/NAB/blob/master/labels/combined_windows.json); if set, cross-checks the stages1-3 change point against Numenta's own labeled ground truth. Only used by stages1-3")
    parser.add_argument("--nab-key", default=None, help="key within the NAB labels file for this series (default: realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv, matching data/ec2_cpu.csv)")
    args = parser.parse_args()

    if args.mode == "stages1-3":
        if not args.input:
            parser.error("--input is required for --mode stages1-3")
        run_stages_1_3(args)
    elif args.mode == "full-real":
        if not args.input:
            parser.error("--input is required for --mode full-real")
        run_full_real(args)
    else:
        run_full_synthetic(args)

    sys.exit(0)


if __name__ == "__main__":
    main()
