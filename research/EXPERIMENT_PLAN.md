# Experiment plan

## Goal

Turn the scaffold into one clean empirical result with enough rigor for a faculty conversation.

## RQ1 — Does a per-client resource-aware ZO budget beat one fixed global budget?

Compare:

1. No personalization.
2. Fixed sparse ZO fraction for every client.
3. Fixed local-step budget for every client.
4. **BudgetSelect (ours / initial heuristic):** per-client sparse fraction + local steps based on measured headroom and latency.

Keep aggregation and data split identical.

## RQ2 — How does quantization interact with ZO adaptation?

Sweep model precision / quantization and sparse fraction. Report whether the best ZO budget shifts as model memory shrinks.

## RQ3 — What happens under Non-IID personalization?

Construct clients with distinct label/style/domain preferences. Vary heterogeneity severity. Measure global score and personalized client score.

## Required metrics

Quality:
- task accuracy / F1 / exact match, depending on task;
- personalization gain over no-adaptation baseline;
- worst-client score and variance across clients.

Systems:
- peak RSS / peak CUDA allocated memory;
- local adaptation wall time;
- p50 / p95 forward-evaluation latency;
- communicated bytes per round;
- objective evaluations per client;
- client participation rate under memory constraints.

## Suggested model ladder

Start small so every experiment is reproducible. Then scale only after the pipeline is stable.

- tiny/small transformer sanity model;
- sub-1B open instruct model;
- 1–3B open instruct model;
- quantized 3–8B if hardware allows.

Do not make the paper/story depend on owning a specific device. Record exact hardware metadata and make CPU/GPU paths explicit.

## Device heterogeneity

At minimum use three resource classes. Prefer real devices if available. Otherwise enforce software memory/compute caps and clearly label them as emulated constraints.

## Baselines to reproduce or interface with

- FedBPT / black-box prompt tuning;
- standard dense ZO / MeZO-style baseline;
- sparse ZO / Meerkat-style baseline;
- quantized ZO if practical;
- fixed resource allocation.

CATS is best treated as an inference-system reference/integration target rather than as a training baseline.

## Figures worth putting in the README

1. **Quality vs. peak memory** Pareto scatter.
2. **Worst-client quality vs. communicated MB**.
3. **Participation rate vs. memory budget**.
4. Heatmap: quantization bits × sparse fraction → score.
5. Ablation: fixed vs. budget-aware local steps.

## Reproducibility checklist

- Seed every run.
- Save raw JSONL/CSV results.
- Save git commit hash.
- Save model identifier + revision.
- Save package versions.
- Save hardware name, RAM/VRAM and OS.
- Regenerate all plots from scripts.
- Never hand-copy numbers into figures.
- Separate simulated-resource experiments from real-device experiments.

## What would count as a meaningful result?

A useful first result is not "our scheduler wins every metric." A credible result could be:

> Under heterogeneous memory caps, a per-client sparse-ZO schedule increases client participation and improves worst-client personalization at the same communication budget, while matching average quality within a small margin.

That is concrete, measurable, and directly connected to Edge AI systems research.
