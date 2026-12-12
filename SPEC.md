# Spec: Campaign Budget Planning Agent + Evaluator — V1

Status: proposed (awaiting approval)

## Objective

For each of the 500 rows in `dataset/marketing_requests.csv`, produce one campaign plan
(a row in root `output.csv`). Each plan says which ads to fund, in which scopes, how much to
put in each, what to keep or change in the creative, and which A/B tests are done or proposed.
Every number must come from records available by `as_of`. The plan must respect eligibility,
spend caps, the budget and the secondary-metric limit. A separate evaluator scores every case
and writes `evaluation/evaluation.md`. A usage report covers the final full run.

**Users:** HackerRank graders (scored output) and agency reviewers (the rationale and evidence).

**Design principle: hybrid, deterministic first.** Python does all retrieval, arithmetic,
eligibility checks and allocation. A local LLM (Ollama) does only three jobs:
(a) turn the free-text `question` into structured intent,
(b) describe the creatives once and cache the result,
(c) write the narrative fields from a fact sheet the code has already checked.
Before anything is written, a verifier rejects or repairs any plan that breaks a hard constraint.

### Decisions already made (with the user)
- **No paid API.** Models run locally through Ollama (`gemma4:latest`, which is already installed). Cost is $0. Token counts come from Ollama's `prompt_eval_count`/`eval_count`.
- **Hybrid architecture** (see above).
- **Media is described once and cached.** Each of the 88 files (60 jpg, 28 mp4) gets one creative card in JSON. For videos, ffmpeg pulls timestamped keyframes.

## Data model (verified from the SQLite schemas)

```
marketing_requests.csv ─case_id─► case_scopes (client: eligible, max_spend_usd; peer: case_id NULL)
        │campaign_id                     │scope_id
        ▼                                ▼
campaign_briefs/*.md          delivery_report (delivery_id, ad_id, date, impressions, clicks, spend)
(match "Campaign ID")                    │delivery_id                         │ad_id
                                         ├─► outcome_reports  (count | pending: settles_on, reported_on)
                                         ├─► secondary_reports(numerator/denominator, window, settles_on)
                                         ├─► ab_tests         (comparison_id, arm_id, changed_element, held_fixed)
                                         └─► video_segment_metrics (ms ranges, playbacks, cta_clicks)
ads.sqlite (ad_copy, cta, media_path, ad_source campaign|peer) ◄─ad_id
ad_limits.sqlite (scope_id+ad_id: max_spend_usd | remaining_capacity, effective_on, reported_on)
```

Request columns: `as_of`, `decision_deadline`, `budget_usd`, `objective`
(cost_per_outcome 418 · net_value 52 · max_confirmed_outcomes 30), `success_event`,
`outcome_value_usd`, `incentive_cost_usd`, `secondary_metric/operator/limit_pct`.

## Pipeline (per case)

| # | Module | Kind | Responsibility |
|---|---|---|---|
| 1 | `retrieval` | deterministic | Tools: `get_request`, `get_brief`, `get_scopes`, `get_deliveries`, `get_outcomes`, `get_secondary`, `get_ab_tests`, `get_ad_limits`, `get_ads`, `get_segments`, `get_creative_card`. **Cutoff filter in one place:** keep only `reported_on <= as_of` (and `delivery_date`, `effective_on`). For each (delivery, event), use the latest snapshot. If the latest snapshot has a NULL count with `settles_on`, mark it `pending`. |
| 2 | `intent` | LLM + regex fallback | From `question`, extract JSON: markets in focus or excluded ("Boston is closed"), which ads are named, whether a test proposal is asked for, test prices, fees, delivery and reporting days, the date the result is needed, and any special calculation (e.g. "max late orders tolerable"). The schema is validated; if the JSON is invalid, rules take over. |
| 3 | `metrics` | deterministic | Only outcome rows whose `event == success_event` count toward the primary metric. Decoy events (`guide_form_submitted`, `outbound_click`, `featured_units_ordered`, …) are reported only as funnel context. For each (ad, scope), pooling its deliveries: CPO = spend / confirmed outcomes; rate = num/den×100; net_value = outcomes×value − spend − incentives; projected outcomes per $. Status is `confirmed / pending / unavailable / partial_window / projected`; `meets_limit` is `true/false/null`. The secondary operator is applied literally (`<=` passes at exactly the limit). Every metric entry also carries `spend_usd` and `qualifying_outcomes`, as the worked output does. |
| 3b | `derived` | deterministic | A closed library of question-specific calculations: outcomes per $100 of spend, percentage-point cushion or gap to the limit, the rate after N extra failures (stress test), the max numerator still within the limit, net contribution per $, funnel share (outcome / start), and remaining room under a cap. The intent picks an operation and its inputs; Python computes the result. Results go into extra JSON fields (in `decision_metrics_json` or `comparisons_json`) together with their source IDs. |
| 4 | `allocator` | deterministic | **The budget guardrail lives only here and in the verifier, never in the LLM.** Candidates are eligible client scopes that the intent doesn't exclude, with confirmed primary data and `meets_limit == true`. Rank them by objective. Fill greedily with min(remaining budget, scope `max_spend_usd`, ad-limit `max_spend_usd`, `remaining_capacity` × unit cost). Each amount is rounded **down to whole dollars**. Unsupported money stays unallocated. `unallocated = budget − Σ allocations`. Test costs are **not** subtracted. |
| 5 | `comparisons` | deterministic + LLM wording | Analyzed: every `ab_tests` comparison reported by `as_of` that touches the case. For each arm: pooled primary and secondary values, pass/fail, what's pending. Credit goes to one element only if `changed_element` isolates it. Proposed: arms, what varies, what's held fixed, `decision_rule`. If prices are given: `estimated_cost_usd` (both arms plus fees), `available_for_test_usd` (budget minus rollout), `fits_budget`. If a date is given: `fits_deadline` (as_of + delivery + reporting ≤ date). |
| 6 | `creative` | cached LLM vision + deterministic | Offline `build_creative_cards`: an image card (subjects, background, on-image text, offer) and a video card (keyframes every 1 s with `mm:ss`, opening scene, when the product or demo appears, on-screen text). Recommendations combine the card with segment drop-off from `video_segment_metrics` and the A/B results. Timestamps are measured from the start of the original video. Peer ads serve as a benchmark only when the goal, audience and window are comparable. |
| 7 | `writer` | LLM | Writes the rationale, `finding`, `reason`, `detail` and new-creative briefs. Its input is the fact sheet only, and it is told not to introduce new numbers. |
| 8 | `verifier` | deterministic | Hard checks (listed below). On failure: the allocator's result wins and the writer is re-asked once. If it fails again, a templated rationale is used. Every number in the prose must appear in the fact sheet. |
| 9 | `emit` | deterministic | Writes compact JSON cells in the exact `output.csv` header order. Each case gets a trace in `code/traces/<case_id>.json` with tool calls, records used, intent, fact sheet, LLM I/O tokens and verifier results. |

**Hard constraints the verifier enforces:**
- Every allocated scope belongs to the case, has `eligible=1` and isn't excluded by the intent.
- Each allocation stays within the scope cap, the ad limit and the capacity.
- Total allocations ≤ budget, and unallocated = budget − total (rounded to cents).
- Every funded (ad, scope) has `secondary.meets_limit == true` from confirmed data.
- No cited `source_id` has `reported_on > as_of`.
- Each JSON cell is an array that matches `output_json.md`.

## Tech Stack
- Python 3.14 (system), stdlib `sqlite3`, `csv`, `json`, `concurrent.futures`.
- Ollama over HTTP via `urllib`, so there is no SDK dependency. Model: `gemma4:latest`, with `format: json`, temperature 0, seed 0 and `think: false` (measured on a warm call: 1 s and 8 output tokens with it off, 15 s and 155 tokens with it on).
- The intent can only remove options and name the test element. LLM market exclusions apply only when the request's own sentence carries a closure phrase; procedural or metric wording, and any echo of the prompt's examples, is rejected in favor of the regex fallback.
- `ffmpeg` (already installed) for keyframes.
- `pytest` for unit tests (dev only).
- Cache: `code/cache/` holds creative cards and LLM responses keyed by sha256(prompt), so reruns are free and repeatable.

## Commands
```
Setup:        python3 -m venv .venv && .venv/bin/pip install pytest
Creatives:    .venv/bin/python code/main.py build-creatives          # one-time, cached
Sample run:   .venv/bin/python code/main.py run --input dataset/sample_marketing_requests.csv --out code/out/sample_output.csv
Full run:     .venv/bin/python code/main.py run --input dataset/marketing_requests.csv --out output.csv --workers 1 --resume --traces-dir code/traces
No-LLM run:   .venv/bin/python code/main.py run ... --no-llm         # templates only (fallback / CI)
Evaluate:     .venv/bin/python code/evaluation/main.py evaluate --pred output.csv --requests dataset/marketing_requests.csv \
                 [--gold dataset/sample_output.csv] [--out code/evaluation/evaluation.md]
Usage report: .venv/bin/python code/evaluation/main.py usage --traces code/traces \
                 --preprocessing code/cache/creatives/_usage.json --out code/evaluation/usage_report.md
Tests:        .venv/bin/python -m pytest code/tests -q
```

## Project Structure
```
code/
  main.py                 CLI: build-creatives | run
  agent/
    data.py               SQLite access + as_of cutoff (one place)
    tools.py              Retrieval tools (functions with typed returns, logged to the trace)
    intent.py             Question → intent JSON (LLM + regex fallback)
    metrics.py            Primary/secondary/net value/status computation, pooling
    derived.py            Closed calculator library for question-specific math
    allocator.py          Constraint-aware budget split (budget guardrail)
    comparisons.py        Analyzed A/B + proposed test design, cost/timing feasibility
    creative.py           Creative cards (build + lookup), recommendations
    writer.py             LLM narrative from fact sheet
    verifier.py           Hard constraint checks + numeric-grounding check
    llm.py                Ollama client, cache, token accounting
    schema.py             Output dataclasses → JSON cells
  evaluation/
    main.py               Evaluator CLI (scores + usage report)
    evaluation.md         One verdict per scored case_id (generated)
    usage_report.md       Token/cost report of final full run (generated)
  tests/                  pytest unit tests (metrics, allocator, cutoff, verifier)
  cache/  traces/  out/   generated (traces are shipped in code.zip)
output.csv                final submission (repo root)
```

## Code Style
Small, pure functions with type hints and dataclasses. No hidden globals. Every number carries
its source IDs with it.

```python
@dataclass(frozen=True)
class Metric:
    name: str
    value: float | None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    sources: tuple[str, ...]

def cost_per_outcome(spend: float, outcomes: Snapshot) -> Metric:
    if outcomes.count is None:
        return Metric("cost_per_outcome", None, "USD", "pending", outcomes.ids)
    if outcomes.count == 0:
        return Metric("cost_per_outcome", None, "USD", "unavailable", outcomes.ids)
    return Metric("cost_per_outcome", round(spend / outcomes.count, 2), "USD", "confirmed", outcomes.ids)
```
Conventions: snake_case, rounding to 2 dp happens only at output, money is in USD floats, and dates are ISO strings compared as `date`.

## Testing Strategy
- **Unit tests (pytest):** the cutoff filter (latest snapshot ≤ as_of, pending detection), the metric formulas and statuses, allocator caps (scope, ad-limit, capacity, budget), test cost and deadline math, and the verifier catching each kind of violation.
- **Golden tests:** run the 37 sample requests and compare with `dataset/sample_output.csv`: exact allocations and unallocated amount (±$0.01), metric values (±0.01), `meets_limit`, comparison IDs, and recall of `evidence_refs` source IDs.
- **Evaluator over all 500** (the deliverable). For each case it checks three things.
  - **Evidence:** the right brief, scopes from this case, and no source after `as_of`.
  - **Reasoning:** metrics recomputed independently from the raw tables match the output, claims in prose are grounded, and the proposed test has arms, what varies, what's held fixed and a decision rule, plus cost and timing when the question gives prices or a date.
  - **Decision:** the objective is followed, scopes are eligible, totals fit the budget and caps, and funded ads meet the secondary limit.

  Each case gets **PASS / WARN / FAIL** with reasons in `evaluation.md`. The independent recomputation shares no code with `agent/`, so the same bug can't make both sides agree.
  - **FAIL:** a broken guardrail (budget, cap, eligibility, secondary limit on a funded row), evidence reported after `as_of`, a decoy event used as the primary metric, a metric that disagrees with the independent recomputation, or an invalid JSON contract.
  - **WARN:** a question's ask left unanswered (a derived calculation or a requested test), an ungrounded number in prose, a proposed test missing cost or timing when the question gives them, or a timestamp that isn't cited.
  - **PASS:** everything else.
- **Trap suite (runs from phase 1 on and grows each phase):**
  1. Sample cases tagged by trap type: post-cutoff evidence, a look-alike ineligible scope, a decoy event, a pending result, exactly at the limit, zero versus blank denominator, an ad cap or capacity, a non-comparable peer, a unit mismatch (lines vs. households), a historic delivery, and excluded markets.
  2. Mutated fixtures: copies of the real DBs with one targeted change, such as a report moved to after `as_of`, a scope flipped to ineligible, a cap lowered, or a rate nudged over the limit. Each mutation proves that the agent changes its plan and that the evaluator flags the old plan.

## Boundaries
- **Always:** apply the `as_of` cutoff in `data.py` only. Cite a source_id for every claim. Rerun the solution to fix output; never hand-edit `output.csv`. Append to `log.txt` every turn, as AGENTS.md requires. Run unit tests and the sample golden check before a full run.
- **Ask first:** adding pip dependencies beyond pytest, pulling or switching Ollama models, changing the output schema beyond the documented optional fields, uploading or submitting anything.
- **Never:** modify `dataset/`. Use evidence reported after `as_of` for today's allocation. Let the LLM change allocation numbers. Commit `log.txt`, traces or submission artifacts. Put secrets in any file.

## Success Criteria
1. `output.csv` has the exact header and 500 rows, one per case_id, and every `_json` cell parses as an array.
2. The verifier finds no hard-constraint violation in any of the 500 rows.
3. Sample golden run: allocations and unallocated amount match `sample_output.csv` in ≥ 90% of the 37 cases, and every mismatch is explained in the eval report.
4. `evaluation/evaluation.md` gives one verdict per scored case_id (500), with reasons.
5. `evaluation/usage_report.md` covers the final run: provider and model, number of calls, input and output tokens, totals, average per request, and cost (local, $0, stated as such).
6. The full run finishes locally in under ~2 h on an M4 with 24 GB, with resumable caching.

## Out of Scope (Deferred)
- Audio transcription of videos (no whisper installed). For now, keyframes and on-screen text only. V2 could add whisper.cpp.
- Statistical significance testing and Bayesian uplift: V1 reports the raw counts behind each rate.
- Paid or cloud LLMs, and an LLM-as-judge in the evaluator, because the user has no paid API.
- Any UI. This is CLI only.

## Resolved Decisions (planning review, 2026-12-12)
- First vertical slice: **Starbucks `campaign_03`** (sample cases 01, 04, 34), then all 37 samples, then all 30 campaigns and 500 cases.
- Question-specific math goes through the **fixed calculator library** (`derived.py`).
- Trap suite: **tagged samples plus mutated fixtures**.
- Verdict policy: **FAIL for hard breaks, WARN for soft gaps** (see Testing Strategy).

## Open Questions
1. ~~`gemma4:latest` and images~~ — **settled in T6:** gemma4 reads images through Ollama (GO); no other model is needed.
2. ~~Treatment of `partial_window` and `projected`~~ — **settled in T10.** The 37 worked samples only ever use `confirmed` and `pending`. The agent uses `projected` for one thing: a pending cohort whose request states its unresolved items and their maximum effect ("each can add at most one"). That cohort is judged on its worst case. `partial_window` is not emitted: no visible report covers only part of its stated review window at the cutoff (checked: 0 of 2,116 settled secondary reports were filed before delivery date + `window_days`; pending ones carry `settles_on`).
