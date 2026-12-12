# ⚡ NWF — Neural Weight Fields

*[Русская версия](README.ru.md) · Russian version*

**Memory for AI agents that stores knowledge not as text, but as "charges" in a field —
and remembers how confident it is in every fact.**

> Created by TEREK AI. Lead author of the paper — **Belousov Roman Sergeevich**,
> project lead — **Lom-Ali Khachukaev**.

---

## Introduction

Imagine an agent — an AI assistant that works with you day after day. It answers your
questions, adapts to your habits, remembers that you prefer dark mode and hate being asked
the same thing twice.

But here's the problem: **it has no memory.** Every new conversation starts from a blank
slate. Everything you discussed yesterday, every decision you made, everything it learned —
gone. The model can't remember: its knowledge is baked into its weights at training time,
and that's it.

Today there are two ways to give it memory, and both are flawed:

- **Fine-tuning** — "bake" new knowledge straight into the model. Expensive, slow, and worse:
  the model risks *forgetting* what it already knew.
- **A vector database** — store texts and search by cosine similarity. Simple, but it's
  "bare" search: no confidence measure, duplicates pile up, no connections between facts.

**NWF offers a third way.** Memory as a **field of charges**: every piece of knowledge is a
point in a field with a measure of confidence. Memory grows, crystallizes, and doesn't bloat
the model's context. How it works — below.

## What it is

Usually "memory" for a neural network is a database: store text, encode it to a vector,
find the most similar. NWF works differently.

Picture a field (like an electric field). Each unit of knowledge is a **charge**: a point in
the field plus a "spread" — how confident the system is in that knowledge.

- **Certain knowledge** ("Paris is the capital of France") — a narrow charge: confident, crisp.
- **A guess** ("I think the user likes coffee") — a wide charge: fuzzy, uncertain.

When the agent "recalls", it doesn't search by words — it finds the nearest charge **accounting
for uncertainty** (that's the Mahalanobis distance, explained below). Repeatedly-confirmed
knowledge **merges** and becomes sharper — memory "crystallizes" instead of accumulating copies.

## Why this matters

Three things a plain vector database doesn't give you:

**1. Experience accumulates instead of being lost.** Memory persists across sessions and gets
sharper over time: a guess, confirmed a few times, merges and turns into a fact.

**2. The context window stays small.** Instead of stuffing the whole history into the model's
prompt (expensive and limited), the agent keeps knowledge in memory and retrieves only the few
most relevant items for the current query.

**3. The agent knows where it's confident.** Every fact carries a confidence measure. The agent
can rely only on confident knowledge and honestly say "I'm not sure about this".

This isn't about "the fastest search" — it's about giving an agent **experience and honest
confidence** without bloating its context.

## Quick start (2 minutes)

```bash
pip install nwf          # library only (numpy dependency)
# or the full server:
pip install -e ".[server]"
```

```python
from nwf import Charge, Field

# a charge: where the knowledge is (z) + how confident we are (sigma)
c = Charge(z=[0.0, 1.0], sigma=[0.1, 0.1])

field = Field()
field.add([c], labels=["fact"], ids=["id1"])
dists, idx, labels = field.search(c, k=1)   # find the nearest charge
```

A ready server (HTTP + MCP) starts with one command:

```bash
docker compose up -d        # server on port 8001
```

## How it works (terms in plain words)

- **Charge `(z, σ)`** — a unit of memory. `z` is a 128-number vector ("where" the meaning is),
  `σ` is the "width" of the knowledge ("how confident"). Narrow σ = certain, wide σ = fuzzy.

- **Mahalanobis distance** — a way to measure closeness of two charges accounting for their
  uncertainty. Simply: fuzzy charges "match" more often, sharp ones match rarely but precisely.

- **Consolidation** — merging nearby charges by inverse-variance. After merging, the knowledge
  becomes **sharper** (σ shrinks). Memory condenses instead of duplicating.

- **Associative graph** — a second layer: besides "what is similar", it stores "what is related
  to what".

- **Calibration** — checking the claimed confidence against real correctness, so "90% confident"
  really means 90% correct answers.

Where does σ come from? Text is encoded by an ensemble of **5 independent "heads"**: `z` is
their mean, `σ` is their spread. Heads agree → σ is small; they diverge → σ is large. This is
**epistemic uncertainty** — an honest measure of "we ourselves aren't sure".

## A live example

1. User: *"I switched to dark mode"* → the agent stores a narrow charge "prefers dark mode"
   (stated directly — small σ).
2. User: *"I guess I like minimalism"* → the agent stores a wide charge "maybe likes minimalism"
   (a guess — large σ).
3. A week later: *"How do I set up the look?"* → the agent retrieves both charges, but honestly
   distinguishes: "definitely dark mode, maybe minimalism".
4. The user confirms minimalism → the two "minimalism" charges merge, σ narrows: the guess
   became a fact.

## Installation

**Library:** `pip install nwf` (numpy only). **Server:** `pip install -e ".[server]"` or
`docker compose up -d`.

Endpoints: `POST /remember` (store), `POST /recall` (recall),
`POST /consolidate` (merge duplicates), `POST /forget`, `GET /stats`, `GET /health`.
Full reference — [`docs/api.md`](docs/api.md).

## Integrating with an LLM agent

```python
# the agent stores a fact
POST /remember  {"text": "user prefers dark mode", "namespace": "user"}
# the agent recalls before answering
POST /recall    {"query": "user's display preferences", "k": 3}
# periodically — merge duplicates
POST /consolidate {"namespace": "user"}
```

The same server is available as MCP tools (`remember`/`recall`/`consolidate`).

## Where the ideas come from

The model is inspired by physics and biology: the Eigen error threshold from virology, matched
filtering from radar, Green's functions from electrodynamics, memory consolidation from
neuroscience. Details — [`docs/theory.md`](docs/theory.md).

## Authors

**TEREK AI** — a Russian research lab.

- **Lead author of the paper** — Belousov Roman Sergeevich.
- **Project lead** — Lom-Ali Khachukaev.

### Publication

"Neural Weight Fields: A Theory of the Semantic Continuum for Storing and Processing
Information" — R. S. Belousov, 2026.
DOI: [10.24108/preprints-3113697](https://doi.org/10.24108/preprints-3113697)

## License

Private/non-commercial use is free. Commercial use requires attribution; a full commercial
license can be purchased. Full text — [`LICENSE`](LICENSE).

## Status

v0.4.0 — core + consolidation + graph + server, covered by tests (22 unit + smoke).
Theory — [`docs/theory.md`](docs/theory.md) · Format — [`docs/format.md`](docs/format.md).
