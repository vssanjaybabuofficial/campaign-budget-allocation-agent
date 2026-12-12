# Implementation Plan: Campaign Budget Planning Agent + Evaluator

Source spec: [SPEC.md](../SPEC.md) (V1)
Task list: [tasks/todo.md](todo.md)

## Overview
We build a hybrid agent that turns each marketing request into one `output.csv` row, and an
evaluator that runs alongside it. Code handles retrieval, metrics, derived math, allocation and
verification. A local Ollama model (`gemma4`) parses the question, describes creatives once
(cached) and writes the narrative. The work is sliced vertically:
**one Starbucks case end to end → all three Starbucks cases → all 37 samples → all 30 campaigns and 500 cases.**
The evaluator grows with each slice, and its trap suite runs at every checkpoint.

## Architecture Decisions
- **The budget guardrail is deterministic.** `allocator.py` computes the amounts and `verifier.py` enforces budget, caps, eligibility and the secondary limit. The LLM never sees or edits allocation numbers, only describes them.
- **The `as_of` cutoff lives in one place** (`data.py`), so a leak can only come from there and is tested once.
- **Primary metrics use the `success_event` only.** Decoy events appear only as funnel context.
- **Derived asks run through a closed calculator** (`derived.py`). The LLM selects an operation and Python computes it.
- **The evaluator is independent.** It recomputes metrics from raw SQLite without importing `agent/`, so a shared bug can't hide.
- **Traps start on day one.** Tagged sample cases plus mutated fixture DBs. Each phase adds the traps its new feature must catch.
- **The LLM is optional at runtime.** `--no-llm` (regex intent plus templated prose) always works, which makes the core testable without Ollama and gives a fallback.
- **Caching and traces.** LLM calls are cached by prompt hash and token counts are logged per call. Each case writes a trace to `code/traces/`, which feeds the usage report and `code.zip`.

## Dependency Graph
```
data.py (cutoff, success_event filter) ──► metrics.py ──► derived.py
        │                                     │
        │                                     ▼
        ├──► comparisons.py           allocator.py (guardrail)
        │                                     │
        ├──► creative.py (cards: ffmpeg + llm.py vision)
        │                                     ▼
intent.py (regex → llm.py) ─────────► plan assembly ──► writer.py (llm.py) ──► verifier.py ──► emit (csv + trace)
                                                                                     │
evaluation/ (independent recompute, golden diff, traps, verdicts, usage) ◄───────────┘
```

## Phases (vertical slices)

| Phase | Slice | Cases | Tasks | Ends with |
|---|---|---|---|---|
| 1 | Walking skeleton, no LLM | case_01 (Starbucks) | T1–T3 | **Checkpoint 1** |
| 2 | Complete client: comparisons, intent, creative, prose | case_01, 04, 34 | T4–T7 | **Checkpoint 2** |
| 3 | Breadth: derived math, trap logic, objectives | all 37 samples | T8–T10 | **Checkpoint 3** |
| 4 | Scale | all 30 campaigns, 500 cases | T11–T12 | **Checkpoint 4** |
| 5 | Submission package (no upload) | — | T13 | **Checkpoint 5** |

The detailed tasks, acceptance criteria and verification steps are in [todo.md](todo.md).

## Parallelization
- T6 (the creative cards) depends only on T1, so it can run alongside T4 and T5.
- T11's batch of creative cards can start as soon as T6 has proved the vision path works.
- All other work is sequential: each slice builds on the guardrail from the slice before.

## Risks and Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| `gemma4` can't take images, or reads them poorly | High | It's checked in T6, inside phase 2. If it fails, **ask** before pulling `qwen2.5vl`. Until then, run on metadata plus segment metrics. |
| The local LLM misreads the question (exclusions, which calculation) | High | Regex rules come first. The LLM output is schema-validated, and the intent is checked on all 37 samples in T10. A wrong intent can't break the guardrail. |
| The free-text questions have a long tail of tricks | High | The trap catalog grows each phase. Any WARN cluster in the T12 full run goes back to the derived and intent rules. |
| The 500-case runtime on local hardware | Med | Cache LLM calls, keep prompts compact (fact sheet only), run `--workers`, resume from traces, and measure on the 37 samples first. |
| Overfitting to the 37 samples | Med | Mutated fixtures test behavior, not answers. The independent recompute checks all 500. |
| `partial_window` and `projected` semantics | Low | Calibrate on the samples in T10 and document the rule in SPEC. |

## Open Questions
- `gemma4` vision support (resolved in T6).
- The `partial_window` and `projected` rule (resolved in T10).
