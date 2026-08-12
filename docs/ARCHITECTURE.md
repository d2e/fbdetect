# Architecture

## 1. Pipeline stages

```
Servers/Profilers          Change Point   Went-away     Seasonality
(real: aggregate    -->    Detector   --> Detector  --> Detector
 metrics, not         (1)  CUSUM+EM      SAX NewPattern   STL, gated on
 stack traces)                           + effect size    autocorrelation
                                              |
                                              v
                                        SOMDedup (4)
                                   MiniSom on (time, effect,
                                   direction, variance, FFT)
                                              |
                                              v
                                     Cost-shift Detector (5)
                                   normalize by a reference
                                    metric (e.g. request_volume)
                                              |
                                              v
                                     PairwiseDedup (6)
                                merge if series-correlation OR
                                   name-similarity clears threshold
                                              |
                                              v
                                  Root Cause Analysis (7)
                              rank changelog candidates by time
                                 proximity + text similarity
```

This matches Figure 6 of the FBDetect paper (SOSP '24): Change Point → Went-away →
Seasonality → SOMDedup → Cost-shift → PairwiseDedup → Root Cause, in that order,
faster/cheaper filters first to cut compute in the later, more expensive steps.

## 2. Code map

| File | Stage(s) | Notes |
|---|---|---|
| `src/fbdetect/fast_cusum_em.py` | 1 | Vectorized two-segment Gaussian log-likelihood scan + likelihood-ratio test |
| `src/fbdetect/sax_features.py` | 2 | SAX discretization (`pyts`), `NewPattern` / `sax_significant_regression` |
| `src/fbdetect/pipeline.py` | 1-3 | Single-metric orchestration (`fbdetect_style_pipeline`) |
| `src/fbdetect/full_pipeline.py` | 4-7 | Multi-metric orchestration (`run_full_pipeline`), tsfresh-enriched SOM features |
| `src/fbdetect/scenarios/synthetic_demo.py` | — | Synthetic multi-metric + changelog scenario (`full-synthetic` mode) |
| `src/fbdetect/scenarios/real_rca.py` | — | Real BARO/RCAEval scenario + reconstructed changelog entry (`full-real` mode) |
| `src/fbdetect/visualize.py` | — | Matplotlib PNGs + static HTML report |
| `src/fbdetect/cli.py` | — | `--mode {stages1-3,full-synthetic,full-real}` dispatch, installed as the `fbdetect` console script |

## 3. Source-system architecture (the `full-real` data)

`data/rca_simple_data.csv` is real telemetry from Google's **Online Boutique**
microservice demo, captured during an actual injected resource-stress fault
(BARO/RCAEval, FSE'24). Below is that real system in both states:

**Healthy baseline** (no regression detected anywhere):

![Online Boutique topology, healthy baseline](service_architecture_healthy.png)

**During the injected fault**, with the pipeline's actual Stage 6/7 finding overlaid:

![Online Boutique topology with pipeline finding overlaid](service_architecture_incident.png)

`cartservice` (ringed red) is the confirmed root cause — both the pipeline's Stage 7
ranking and BARO's own published tutorial on this exact sample agree. `checkoutservice`
(ringed orange) is the downstream service whose latency regression got correctly
merged into the same group by Stage 6. `main` isn't a call-graph node (it's a
host-level aggregate metric) but its `main_mem` series also landed in the winning
group.

To see this reproduced end-to-end — every stage's actual output, not just the
diagram above — generate the run's own HTML report instead of reading logs:

```bash
docker run --rm \
  -v "$(pwd)/data:/data:ro" \
  -v "$(pwd)/output/full-real:/out" \
  fbdetect:latest --mode full-real --input /data/rca_simple_data.csv --output-dir /out
```

Open `output/full-real/report.html`. It embeds all per-metric change-point PNGs,
the Stage 6 cluster scatter + group-overlay PNGs, the Stage 7 score chart, and data
tables for every stage — the same run whose winning group is
`['cartservice_cpu', 'cartservice_mem', 'main_mem', 'checkoutservice_latency-50']`
at `combined_score = 0.638` (§0 regression-check baseline in the root `CLAUDE.md`).

## 4. Fidelity vs. the FBDetect paper

Full comparison in the paper: [FBDetect, SOSP '24 (PDF)](https://tangchq74.github.io/FBDetect-SOSP24.pdf) · [ACM DL](https://dl.acm.org/doi/10.1145/3694715.3695977) · [ACM TOCS journal version](https://doi.org/10.1145/3785504)

| Stage | Paper | This repo | Verdict |
|---|---|---|---|
| Pipeline ordering | 7 stages, cheap-first | Same 7 stages, same order | ✅ exact |
| 1. Change point | CUSUM + EM, iterative, LR test | Vectorized two-segment MLE + LR test | close (different implementation, same core idea) |
| 2. Went-away | SAX-based `NewPattern OR (SignificantRegression AND LastingTrend AND NOT RegressionGoneAway)`, N=20 buckets, 3% validity | Same predicate, SAX via `pyts`; Mann-Kendall for `LastingTrend` (matches); `RegressionGoneAway` uses a percentile-range heuristic, not SAX | close, one sub-check simplified |
| 3. Seasonality | ACF gate → STL → z-score vs. residual std, both analysis+extended windows must clear | Same, but only checks one combined window | close, minor simplification |
| 4. SOMDedup | SOM, grid `L=⌈n^0.25⌉`, features: Fourier, variance, change point, root-cause bitmap, TF-IDF metric-ID | SOM, grid `⌈n^0.25⌉+1`, features: time/effect/direction + `tsfresh` variance + FFT coefficients | partial — root-cause bitmap and metric-ID TF-IDF not implemented at this stage |
| Representative pick | Weighted `ImportanceScore` (tuned weights) | Max effect size | simplified |
| 5. Cost-shift | "Cost domain" = subroutine graph (callers, class, commit) | Single reference metric normalization (e.g. `request_volume`) | conceptually parallel, mechanically different — no call-graph data available |
| 6. PairwiseDedup | Incremental streaming merge; Pearson correlation + stack-trace overlap; explicit "subset of features" OR logic | Batch pairwise merge; Pearson correlation + TF-IDF name-similarity (substitute for stack-trace overlap); same OR logic (quoted directly from the paper) | close on merge philosophy, different on one feature and batch-vs-streaming |
| 7. Root cause | gCPU attribution fraction, text similarity, time-series correlation | Time-proximity score (invented stand-in for gCPU attribution) + text similarity | text similarity matches; gCPU attribution structurally unavailable |
| Long-term detection path | Present (STL-decompose → regress on trend → change point) | Not implemented | missing |
| Signal source | Subroutine-level **gCPU** from continuous stack-trace sampling (PyPerf) | Ordinary aggregate metrics (CPU%, latency percentiles, etc.) | fundamentally different — cannot reproduce the paper's 0.005%-regression sensitivity claim |
| Evaluation scale | 800K time series, 99.7%/22%/72%/34%/49% filtering funnel, 217 regressions/month | Dozens of metrics, one real fault case | this is a pedagogical demo, not a hyperscale reproduction |

**Bottom line:** correct stage boundaries and intent, a few details pulled verbatim
from the paper (SAX parameters, SOM grid formula, PairwiseDedup's OR-not-average
rule), but every place the real system depends on Meta-internal stack-trace/gCPU
infrastructure is a principled substitute, not a reconstruction.
