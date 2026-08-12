# CLAUDE.md / AGENTS.md

This file provides guidance to Antigravity (`agy`) and Claude Code when working with code in this repository.

## What this is

A containerized, CLI-driven reconstruction of Meta's **FBDetect** regression-detection
pipeline (SOSP '24, Best Paper Award). It reconstructs the algorithm's *shape* (same 7
stages, same ordering, several details pulled directly from the paper) at a
teaching scale — it is **not** a reimplementation of FBDetect itself, since the real
system is inseparable from Meta's fleet-wide stack-trace/gCPU infrastructure, which
this project has no access to. Before assuming any stage matches the paper exactly,
check the stage-by-stage fidelity table in `docs/ARCHITECTURE.md` §4 — several
stages are deliberately simplified or use a principled substitute.

## Commands

Build the image:
```bash
docker build -t fbdetect:latest .
```

Run (three mutually exclusive `--mode` values):
```bash
# stages 1-3 only; needs a real single-metric CSV with timestamp,value columns
docker run --rm -v "$(pwd)/data:/data:ro" fbdetect:latest --mode stages1-3 --input /data/ec2_cpu.csv

# all 7 stages, synthetic multi-metric scenario generated in code -- no --input
docker run --rm fbdetect:latest --mode full-synthetic

# all 7 stages, real multi-service telemetry
docker run --rm -v "$(pwd)/data:/data:ro" fbdetect:latest --mode full-real --input /data/rca_simple_data.csv
```

Add `--output-dir /out` (with a matching volume mount) to any mode to also emit PNG
plots + a static `report.html`.

There is no automated test suite. The regression check used throughout this
project's history is: rebuild the image and run all three modes above, confirming
the printed verdicts/scores are unchanged (in particular, `full-real`'s root-cause
winner should stay the `cartservice` group at combined_score ≈ 0.638 — that's the
validated-against-ground-truth result; see `docs/ARCHITECTURE.md` §3).

Dependencies are declared once, in `pyproject.toml`'s `[project] dependencies` —
there is no `requirements.txt`. `Dockerfile` builds by running `pip install .`
against the package in `src/fbdetect/`.

## Architecture

### Package layout
`src/fbdetect/` is a real installable package (`pip install .`), not a flat scripts
folder. The Docker `ENTRYPOINT` is the installed `fbdetect` console script
(`fbdetect.cli:main`), not a bare `python cli.py`. Internal imports are
package-relative (`from .fast_cusum_em import ...` inside the package root, `from
..full_pipeline import ...` inside `scenarios/`, which is one level deeper).

### Two orchestrators share the same stage 1-3 building blocks
- `pipeline.py` (`fbdetect_style_pipeline`) — stages 1-3 only, single metric. Used
  by `--mode stages1-3`.
- `full_pipeline.py` (`run_full_pipeline`) — all 7 stages, multiple metrics + a
  changelog. Used by `--mode full-synthetic` and `--mode full-real`. It calls
  `pipeline.py`'s stage 1-3 functions once per metric before running stages 4-7 on
  whatever survives.

### Stage-to-file map (full detail in `docs/ARCHITECTURE.md` §2)
1. Change point — `fast_cusum_em.py` (vectorized CUSUM+EM, O(n) via prefix sums)
2. Went-away — `sax_features.py` (real SAX discretization via `pyts`, `NewPattern`
   check) combined with an effect-size/percentile heuristic in `pipeline.py`
3. Seasonality — STL inside `pipeline.py`, gated on autocorrelation significance
4. SOMDedup — `full_pipeline.py`, MiniSom over (time, effect, direction, variance,
   FFT); variance/FFT features come from `tsfresh`
5. Cost-shift — `full_pipeline.py`, normalizes a metric against one reference
   metric (e.g. `request_volume`) — a substitute for the paper's subroutine
   call-graph "cost domains", which this project has no data for
6. PairwiseDedup — `full_pipeline.py`, merges on Pearson correlation OR TF-IDF
   name-similarity — deliberately OR, not averaged (see the function's docstring
   for why)
7. Root cause — `full_pipeline.py`, ranks a changelog by time-proximity + TF-IDF
   text-similarity

`visualize.py` is stage-agnostic: given `--output-dir`, both orchestrators call into
it to emit per-metric change-point PNGs, a Stage 6 cluster scatter + group-overlay
PNGs, a Stage 7 score chart, and the `report.html` that embeds all of them plus
data tables.

### The two full-pipeline scenarios differ in what's real
- `scenarios/synthetic_demo.py` — entirely synthetic (metrics + changelog both
  generated in code). This is the only scenario that exercises the cost-shift
  filter, since no real dataset here has a genuinely additive/summable metric.
- `scenarios/real_rca.py` — real per-service telemetry (`data/rca_simple_data.csv`),
  but its changelog is a single reconstructed entry, not an independently-verified
  deploy record — read the module's own docstring before treating its root-cause
  changelog as ground truth.

### Data
Both CSVs in `data/` are real, pulled from public benchmarks (NAB for
`ec2_cpu.csv`, BARO/RCAEval for `rca_simple_data.csv`) — neither is synthetic, and
neither should be regenerated or "fixed" if a number looks odd. Exact provenance/
license is in `README.md`; the real service topology `rca_simple_data.csv` came
from (Google's Online Boutique microservice demo) is diagrammed in
`docs/service_architecture_healthy.png` / `docs/service_architecture_incident.png`
and explained in `docs/ARCHITECTURE.md` §3.

### Docs
- `docs/EXPLAINED.md` — plain-English, no-algorithm rationale for why each stage exists
- `docs/ARCHITECTURE.md` — stage-by-stage code map + the fidelity comparison
  against the actual FBDetect paper (SOSP '24)
