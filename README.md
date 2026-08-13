# EdgeZO-Lab

**Resource-aware, backpropagation-free personalization for heterogeneous edge clients.**

EdgeZO-Lab is a CPU-first research prototype for studying a practical edge-AI systems question:

> **When clients have different memory, compute, and communication budgets, should each client receive a different zeroth-order (ZO) personalization budget instead of using one fixed adaptation policy for everyone?**

The project combines forward-only sparse optimization, heterogeneous federated simulation, resource-aware scheduling, and systems measurements in one reproducible experiment harness.

---

## Research motivation

Modern federated and edge-AI systems often assume a shared adaptation configuration across clients, even though real devices can differ substantially in:

- available memory;
- compute capability and latency;
- network bandwidth;
- communication budget;
- feasible local optimization work.

EdgeZO-Lab investigates whether **per-client adaptation budgets** can improve the quality/resource tradeoff for backpropagation-free personalization.

The initial hypothesis is:

> **H1:** A resource-aware scheduler that assigns each client its own sparse-ZO budget can increase participation of constrained clients and improve worst-client personalization at a comparable communication budget relative to a fixed global ZO configuration.

This is an experimental hypothesis, not a claim of state-of-the-art performance.

---

## Current status

**v0.1 is a working research prototype.**

Implemented:

- sparse two-point zeroth-order optimization;
- forward-only adaptation with no gradient/backpropagation requirement;
- heterogeneous federated-client simulation;
- transformer memory-footprint estimation;
- per-client resource profiles;
- heuristic scheduling of sparsity and local work;
- wall-clock and process-memory profiling;
- optional CUDA-memory profiling when CUDA is available;
- CPU-only toy federated experiments;
- an optional Hugging Face forward-only sanity experiment;
- unit tests for the optimizer, scheduler, memory model, and federated aggregation.

The current scheduler is intentionally simple and transparent. The immediate research goal is to determine whether **resource-adaptive allocation matters empirically** before introducing a more sophisticated policy.

---

## CPU-first by design

The core project does **not require a GPU**.

The initial experiment path is designed to run on a normal CPU so that correctness, baselines, result collection, and plotting remain reproducible without specialized hardware.

Larger-model and real-device experiments are treated as a second stage rather than a requirement for using the repository.

The project distinguishes clearly between:

1. **measured local CPU results**;
2. **software-emulated client resource constraints**; and
3. **future real GPU / edge-device measurements**.

Simulated resource limits are never presented as physical-device measurements.

---

## Research questions

### RQ1 — Adaptive vs. fixed ZO budgets

Under heterogeneous client constraints, does a per-client sparse-ZO schedule outperform one fixed global adaptation configuration on the quality/resource frontier?

### RQ2 — Resource allocation

How do sparse parameter fraction and local ZO steps affect:

- personalized task quality;
- worst-client quality;
- runtime;
- memory use;
- objective evaluations;
- communication cost;
- client participation?

### RQ3 — Non-IID personalization

Does resource-aware allocation remain useful as client data becomes increasingly non-IID?

### RQ4 — Quantization

How does model precision interact with the amount of ZO adaptation that can fit within a client memory budget?

---

## Planned baselines

The experiment harness is intended to compare:

| Baseline | Description |
|---|---|
| **No personalization** | Shared model, no client-specific adaptation |
| **Fixed ZO** | Same ZO configuration for every client |
| **Fixed sparse ZO** | Same sparse update fraction for every client |
| **EdgeZO adaptive** | Per-client sparse fraction and local work chosen from resource constraints |

Published systems such as FedBPT and Meerkat are currently treated as **related work and inspiration**, not claimed reproductions unless their algorithms are implemented faithfully.

---

## Architecture

```text
configs/
    device and resource profiles

examples/
    CPU and Hugging Face demonstrations

research/
    experiment plan and research alignment notes

src/edgezo_lab/
    budget.py       transformer memory approximation
    scheduler.py    resource-aware adaptation policy
    zo.py           sparse two-point zeroth-order optimizer
    federated.py    heterogeneous federated simulation
    profiler.py     wall-time / RSS / optional CUDA measurements
    cli.py          command-line tools

tests/
    optimizer, scheduler, memory-model and federated tests
```

At a high level:

```text
                 Resource profiles
                        |
                        v
                +---------------+
                |   Scheduler   |
                +---------------+
                   /     |     \
                  /      |      \
                 v       v       v
             Client A Client B Client C
              high     medium     low
             budget    budget    budget
                 \       |       /
                  \      |      /
                   v     v     v
                Federated aggregation
                        |
                        v
                  Results + metrics
```

---

## Quick start

### Linux / WSL2

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]

pytest -q
python examples/toy_federated.py
```

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]

pytest -q
python examples/toy_federated.py
```

---

## CLI examples

Estimate a transformer footprint:

```bash
edgezo budget \
  --params 7000000000 \
  --bits 4 \
  --context 2048 \
  --hidden-size 4096 \
  --layers 32
```

Ask the scheduler for a client-specific adaptation budget:

```bash
edgezo schedule \
  --profile configs/edge_profiles.yaml \
  --profile-name generic_phone \
  --params 7000000000 \
  --bits 4
```

---

## Optional Hugging Face sanity experiment

The Hugging Face example is intentionally small. It verifies that the ZO machinery can wrap a real pretrained Transformer using **forward evaluations only**.

```bash
pip install -e .[hf]
python examples/hf_zo_classifier.py --steps 8 --max-coords 128
```

This example is a functional sanity check, **not an LLM benchmark and not a paper result**.

The next stage is to replace the sanity task with a controlled small-model experiment containing all required baselines and saved metrics.

---

## Metrics

The full experiment harness is intended to record:

### Quality

- global validation score;
- per-client validation score;
- mean personalized score;
- worst-client score;
- personalization gain over no adaptation.

### Systems

- wall-clock adaptation time;
- peak process RSS;
- optional CUDA peak memory;
- number of objective / forward evaluations;
- active parameter count and percentage;
- communicated bytes;
- client participation rate.

Every result should be tied to the exact configuration, random seed, software environment, and hardware metadata.

---

## Target figures

The first professor-ready empirical result should generate figures directly from saved raw results:

1. **quality vs. peak memory**;
2. **quality vs. runtime**;
3. **quality vs. communication**;
4. **worst-client performance across methods**;
5. **client participation vs. resource budget**.

No figure should contain manually entered or fabricated numbers.

---

## Relationship to prior research

EdgeZO-Lab is motivated by several research directions in efficient and federated edge AI, including work by Prof. Jingwei Sun and collaborators:

- **FedBPT** — black-box / gradient-free federated prompt tuning;
- **FedSEA, Hermes, LotteryFL, FedMask** — heterogeneous and personalized federated learning;
- **Meerkat (ICLR 2026)** — sparse zeroth-order federated LLM fine-tuning under non-IID data;
- **CATS (2026)** — memory-budget-aware LLM inference;
- **UF/NVIDIA 2026 project** — personalized backpropagation-free federated learning for LLMs on the edge.

Primary references:

- Prof. Jingwei Sun: https://jingwei-sun.com/
- FedBPT: https://jingwei-sun.com/FedBPT/
- NVIDIA FLARE FedBPT implementation: https://github.com/NVIDIA/NVFlare/tree/main/research/fed-bpt
- Meerkat: https://openreview.net/forum?id=2DuMBKVbX2
- CATS: https://arxiv.org/abs/2605.11186
- CATS code: https://github.com/ElizaFuLan/CATS

---

## What EdgeZO-Lab is — and is not

EdgeZO-Lab currently **is**:

- a working algorithmic prototype;
- a reproducible CPU-first research harness;
- a framework for testing resource-aware ZO personalization;
- an attempt to turn a research question into measurable experiments.

It is currently **not**:

- a published method;
- a reproduction of FedBPT, Meerkat, or CATS;
- evidence that adaptive scheduling is always better;
- a substitute for real-device evaluation.

A stronger research contribution will require controlled baselines, repeated seeds, uncertainty analysis, larger-model evaluation, and real-device or GPU measurements where appropriate.

---

## Immediate next milestone

The next milestone is one complete CPU-reproducible experiment that:

1. runs all four baselines;
2. evaluates IID and non-IID client partitions;
3. saves raw JSON/CSV metrics;
4. regenerates all plots from those saved results;
5. reports mean and worst-client performance;
6. clearly separates emulated resource constraints from measured hardware data.

If that experiment shows a meaningful quality/resource tradeoff, the next step is scaling the same harness to larger models and real edge/GPU hardware.

---

## License

MIT. See [`LICENSE`](LICENSE).
