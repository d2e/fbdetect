"""
Runs the full 7-stage FBDetect-style pipeline against REAL microservice
telemetry: the sample release published with BARO (FSE'24), real
Prometheus-scraped CPU / memory / workload / error / latency-p50 / 
latency-p90 metrics for every service in Google's "Online Boutique" demo
microservice app, captured during an actual injected resource-stress
fault (not synthetic data).

Honesty note (same spirit as fbdetect.py's own docstring): the METRICS are
real. The CHANGELOG is not independently verified -- BARO's own published
tutorial on this exact released sample reports (via its RCA algorithm's
output, not a separate ground-truth file) that cartservice_mem,
cartservice_latency and cartservice_cpu are consistently its top-ranked
root causes, and that anomalies are detected at timestep 243 of 721. We
encode that one documented finding as a single changelog entry so Stage 7
has something concrete to rank against, but it is reconstructed from the
paper's reported result, not a separately-verified deploy record.
"""
import pandas as pd

from ..full_pipeline import run_full_pipeline

REAL_FAULT_CHANGELOG_ENTRY = {
    "description": (
        "chaos resource-stress fault injected into cartservice (Online "
        "Boutique microservice demo) -- per BARO (FSE'24)'s published "
        "tutorial on this exact sample, which ranks cartservice_mem, "
        "cartservice_latency, cartservice_cpu as top root causes"
    ),
    "change_id": "baro_sample_cartservice_fault",
}

# BARO's own tutorial reports "Anomalies are detected at timestep: 243" for
# this exact released sample (721 rows total, 1-second sampling).
BARO_ANOMALY_TIMESTEP = 243


def build_real_scenario(csv_path):
    df = pd.read_csv(csv_path)
    index = pd.DatetimeIndex(pd.to_datetime(df["time"], unit="s"))

    metrics = {
        col: pd.Series(df[col].values, index=index)
        for col in df.columns if col != "time"
    }

    anomaly_ts = index[BARO_ANOMALY_TIMESTEP]
    changelog = [{
        "timestamp": anomaly_ts - pd.Timedelta(seconds=30),
        **REAL_FAULT_CHANGELOG_ENTRY,
    }]

    return metrics, changelog


def run(csv_path, output_dir=None):
    metrics, changelog = build_real_scenario(csv_path)
    # 1-second sampling over a 12-minute incident window -- no real daily
    # seasonality is expected here, so seasonality_period is just a scale
    # knob (60 samples = 1 minute), not a claim of real periodicity.
    return run_full_pipeline(
        metrics, changelog,
        seasonality_period=60,
        historic_days=3, analysis_days=2, extended_days=2,
        cost_domain_metrics=frozenset(),  # none of these metrics are additive/summable
        output_dir=output_dir,
    )


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "rca_simple_data.csv")
