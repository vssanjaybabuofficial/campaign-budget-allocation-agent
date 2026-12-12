# Task List: Campaign Budget Planning Agent + Evaluator

Plan: [plan.md](plan.md) · Spec: [SPEC.md](../SPEC.md)
Test command used everywhere: `.venv/bin/python -m pytest code/tests -q`

---

## Phase 1: Walking skeleton (Starbucks case_01, no LLM)

### - [x] T1: Cutoff-safe data layer + first trap fixtures
**Description:** Read-only access to all the SQLite files and briefs. Apply the `as_of` cutoff, pick the latest snapshot, detect pending results and filter on `success_event`. Build the fixture mutator (copy a DB, apply one change) and the first traps.
**Acceptance criteria:**
- [ ] For case_01, retrieval returns only the scopes for `case_01` and the brief `starbucks.md`, and no row has `reported_on`, `delivery_date` or `effective_on` later than `as_of`.
- [ ] Moving a report to `as_of + 1` (mutated fixture) removes it. A latest snapshot with a NULL count and a `settles_on` date is marked `pending`.
- [ ] Decoy outcome events are excluded from primary counts.
**Verification:** `pytest code/tests/test_data.py`; manual: print case_01's evidence bundle and compare it with the evidence_refs in `sample_output.csv`.
**Dependencies:** None
**Files:** `code/agent/data.py`, `code/agent/tools.py`, `code/tests/fixtures/mutate.py`, `code/tests/test_data.py`
**Scope:** M

### - [x] T2: Metrics + allocator guardrail + verifier → first output row
**Description:** Combine results per (ad, scope) and compute CPO, the secondary rate, status and `meets_limit` (with `spend_usd` and `qualifying_outcomes`). Run the deterministic greedy allocator (whole dollars) and the hard-constraint verifier. `main.py run --no-llm` emits allocations, unallocated and decision_metrics, with empty or templated values in the other columns.
**Acceptance criteria:**
- [ ] case_01 output: ad_12/scope_110 $55, ad_13/scope_29 $110, unallocated $15, and the metric values match the gold row (±0.01).
- [ ] The verifier rejects plans that are over budget, over a cap, use an ineligible scope, fund a row that fails the limit, or cite a source after the cutoff (one unit test each).
- [ ] The header and JSON cells match the `output.csv` contract.
**Verification:** `pytest code/tests/test_metrics.py code/tests/test_allocator.py code/tests/test_verifier.py`; `main.py run --input <case_01 only> --no-llm`.
**Dependencies:** T1
**Files:** `code/agent/metrics.py`, `code/agent/allocator.py`, `code/agent/verifier.py`, `code/agent/schema.py`, `code/main.py`
**Scope:** M

### - [x] T3: Evaluator v0 (independent recompute, golden diff, verdicts, guardrail traps)
**Description:** `evaluation/main.py` recomputes the metrics with its own SQL (no import of `agent/`), compares against gold where it exists, and writes PASS, WARN or FAIL with reasons to `evaluation.md`. A trap runner feeds it known-bad plans.
**Acceptance criteria:**
- [ ] case_01 → PASS. Bad plans (over budget, ineligible scope, leaked source, failing secondary funded, decoy event as primary) each → FAIL with the right reason.
- [ ] A mutated fixture (scope 29 flipped to ineligible) changes the agent's plan, and the evaluator FAILs the old plan against the new data.
**Verification:** `pytest code/tests/test_evaluator_traps.py`; read the generated `evaluation.md`.
**Dependencies:** T2
**Files:** `code/evaluation/main.py`, `code/evaluation/recompute.py`, `code/evaluation/verdicts.py`, `code/tests/test_evaluator_traps.py`
**Scope:** M

### Checkpoint 1: your review
- [ ] All tests pass. case_01 matches gold on allocation and metrics, with no LLM involved.
- [ ] Every guardrail trap is caught by both the verifier and the evaluator.
- [ ] **Review with human:** the data layer, how the guardrail is placed, and the verdict format.

---

## Phase 2: Complete one client (Starbucks cases 01, 04, 34)

### - [x] T4: Comparisons: analyzed A/B + proposed test with feasibility
**Description:** Load the `ab_tests` reported by the cutoff, combine results per arm, and give credit to an element only when the test isolates it. Build the proposed-test object (arms, varied, held_fixed, decision_rule) and, when given, the cost, `available_for_test_usd`, `fits_budget` and `fits_deadline`. Add the evidence_refs collector.
**Acceptance criteria:**
- [ ] For case_01, `ab-test_01` is analyzed with both arms' CPO and uninstall rate, matching gold.
- [ ] Unit tests for the cost and timing math: both arms plus fees; as_of + delivery + reporting compared with the needed-by date.
- [ ] The evaluator adds checks that a proposed test has all its required fields and that the arm values match the recompute.
**Verification:** `pytest code/tests/test_comparisons.py`; run case_01 and diff its comparisons and evidence against gold.
**Dependencies:** T2, T3
**Files:** `code/agent/comparisons.py`, `code/agent/evidence.py`, `code/evaluation/recompute.py`, `code/tests/test_comparisons.py`
**Scope:** M

### - [x] T5: Intent (regex first, then Ollama) + LLM client with cache and token accounting
**Description:** `llm.py`: an Ollama HTTP client in JSON mode with temperature 0, a sha256 response cache and per-call token logging. `intent.py`: regex rules for markets, exclusions, prices and dates, then the LLM fills the remaining fields, validated against a schema.
**Acceptance criteria:**
- [ ] case_04: "Boston is closed" → Boston scopes excluded. The intent says today's evidence only, and the pending variant is reported but not funded.
- [ ] If the LLM is down or returns invalid JSON, the regex intent is used and the run still completes.
- [ ] Trap: injecting an intent that tries to add an excluded or ineligible scope → the verifier still blocks it.
**Verification:** `pytest code/tests/test_intent.py`; run case_04 with and without `--no-llm`.
- [x] (from T4) The LLM names the element to test from the question (e.g. "earlier prompt", "dresser model check"). Today the regex falls back to "creative element named in the request" (case_50, case_138).
**Dependencies:** T2
**Files:** `code/agent/llm.py`, `code/agent/intent.py`, `code/tests/test_intent.py`
**Scope:** M

### - [x] T6: Creative cards (ffmpeg + gemma4 vision) for Starbucks media + segment-based recs
**Description:** `build-creatives` for the campaign_03 media: keyframes once a second, stamped `mm:ss`, sent to gemma4 (images too), with cards cached as JSON. Combine with `video_segment_metrics` to compute CTA clicks per 100 playbacks per window and produce the creative recommendations.
**Acceptance criteria:**
- [ ] **Early risk check:** gemma4 returns a sensible description for one image and one frame. If not, stop and ask about pulling a vision model.
- [ ] case_34: CTA clicks per 100 playbacks for the opening and the pickup-time selector windows, the window bounds cited, and one opening edit with a timestamp.
- [ ] The evaluator checks that every `reference` timestamp falls inside the video's length and that its source is in the evidence.
**Verification:** `main.py build-creatives --campaign campaign_03`; check the cards by eye against the media; `pytest code/tests/test_creative.py`.
**Dependencies:** T1 (can run alongside T4 and T5)
**Files:** `code/agent/creative.py`, `code/main.py`, `code/tests/test_creative.py`
**Scope:** M

### - [x] T7: Writer + numeric-grounding verifier + traces
**Description:** The LLM writes the rationale, finding, reason and detail from the fact sheet. The verifier extracts every number from the prose and requires each to appear in the fact sheet, with one retry and then a template. Every case writes its trace to `code/traces/<case_id>.json`.
**Acceptance criteria:**
- [ ] All three Starbucks cases produce complete rows, and every prose number is grounded.
- [ ] Trap: a writer output with an invented number → rejected, then the template is used.
- [ ] Each trace has the tool calls, source IDs, intent, fact sheet, LLM tokens and verifier result.
**Verification:** `pytest code/tests/test_writer_grounding.py`; run the three Starbucks cases, then the evaluator.
- [x] (from T6) Pick the copy sentence a test should change by meaning, not word overlap (case_636: "the sentence about verification" is "…check the result…"); the writer has the ad copy and writes the replacement line.
**Dependencies:** T4, T5, T6
**Files:** `code/agent/writer.py`, `code/agent/verifier.py`, `code/agent/trace.py`, `code/main.py`
**Scope:** M

### Checkpoint 2: your review
- [ ] Starbucks cases 01, 04 and 34 are PASS against gold. The trap suite (phases 1 and 2) is green.
- [ ] The gemma4 vision decision is recorded, and the token counts per case are visible in the traces.
- [ ] **Review with human:** the output quality of one complete client, and the prose tone. Approve scaling.

---

## Phase 2b: Fixes from the independent branch review (ordered by severity)

Source: a code-review subagent read main..feat/campaign-agent before Checkpoint 2; findings 1–3 were reproduced independently. Every fix adds a failing test first, and the evaluator gets its own independent check so it can catch the issue without sharing the agent's assumptions.

### - [x] T7a (critical): Enforce shared caps stated in the question
**Description:** 18 questions state "The shared cap covers ad_X and ad_Y together", with dated cap values. Use the latest value effective on or before `as_of`, and enforce it in the allocator, the verifier (`OVER_SHARED_CAP`) and the evaluator (independent parser, FAIL).
**Acceptance criteria:**
- [ ] case_82 allocates at most $110 across ad_135 and ad_136 (it was $125). No row in the full preview exceeds a stated shared cap.
- [ ] A cap effective after `as_of` is ignored.
- [ ] The verifier rejects, and the evaluator FAILs, the old $125 row.
**Files:** `code/agent/constraints.py`, `allocator.py`, `verifier.py`, `pipeline.py`, `code/evaluation/recompute.py`, `verdicts.py`, `code/tests/test_constraints.py`

### - [x] T7b (critical): Never fund a non-positive or unknown net value
**Description:** 16 net_value requests leave `outcome_value_usd` blank. Resolve the per-unit value from (1) the request column, (2) dated per-ad terms in the question, or (3) signed "Contribution is $X per qualifying order" ad-limit terms. If none applies, the metric is unavailable. Never fund net value ≤ 0. The evaluator FAILs a funded net value ≤ 0 or one computed from a missing value.
**Acceptance criteria:**
- [ ] case_36 uses $22 (ad_09) and $25 (ad_11); case_282 leaves the money open when no option has positive value.
- [ ] No funded row in the full preview has net value ≤ 0. The net_value samples (12, 27) still match gold.
**Files:** `code/agent/constraints.py`, `metrics.py`, `allocator.py`, `code/evaluation/recompute.py`, `verdicts.py`, tests

### - [x] T7c (important): Compare A/B arms by delivery and scope
**Description:** Arms were pooled across scopes, including an ineligible one (case_219), and "varied" came from the first ad and scope only. Diff all deliveries, report results per delivery, pool only matching scope and audience, flag arms with ineligible-scope deliveries, and never claim isolation then.
**Acceptance criteria:**
- [ ] case_219 reports delivery_540 (eligible) and delivery_541 (ineligible) separately, with no "isolates" claim. The finding says the copy lift does not hold in the eligible audience.
- [ ] The evaluator FAILs an "isolates" claim when arms differ in scope or eligibility.
**Files:** `code/agent/comparisons.py`, `code/evaluation/verdicts.py`, `recompute.py`, tests

### - [x] T7d (important): Evaluator decision check independent of the agent
**Description:** The evaluator re-derives the best plan itself (eligible, confirmed, within limit, objective-ranked, all caps including question caps). It FAILs when budget is left while a qualifying candidate has room (`MISSED_CANDIDATE`), when a funded pair ranks below an unfunded qualifying one (`OBJECTIVE_ORDER`), or when an excluded market is funded.
**Acceptance criteria:**
- [ ] (found in T7a) Calculation-coverage answer patterns are satisfied by generic template wording: full-preview calculation WARNs fell from 29 to 0 when the template changed. Require the asked-for figure itself (e.g. a structured derived field, or the specific phrase plus a number), not any percentage.
- [ ] A synthetic "fund nothing" row FAILs wherever a qualifying candidate exists. The gold sample rows still PASS (0 FAIL).
**Files:** `code/evaluation/recompute.py`, `verdicts.py`, tests

### - [x] T7e (important): The rationale must agree with the plan
**Description:** Grounding checked numbers only. Every ad id in the prose must be in the plan. A funded ad must not be described as unfunded, failing or excluded, and an unfunded ad must not be described as funded. This applies in the verifier (writer retry, then template) and in the evaluator (WARN).
**Acceptance criteria:**
- [ ] The reviewer's contradicting rationale for case_01 is rejected and the template is used.
**Files:** `code/agent/writer.py`, `verifier.py`, `code/evaluation/verdicts.py`, tests

### - [x] T7f (important): Proposed tests follow the question
**Description:** Prefer the ad the question names. Never vary an element the question says to keep. Replace the placeholder "creative element named in the request" with a concrete element taken from the question or the catalog. Evaluate stated conditions such as "only if the current cohort has a settled count of zero".
**Acceptance criteria:**
- [ ] case_433 does not vary the CTA. The template cases (55, 83, 109, 124, 232) test the named ad or explain why no test applies. No placeholder remains in the full preview.
**Files:** `code/agent/comparisons.py`, `intent.py`, tests

### - [x] T7g (minor): Robustness fixes
**Description:**
- A row the verifier blocks is emitted as a safe zero-allocation row instead of being dropped, so there is still one row per case.
- The usage summary reports cached-call tokens separately.
- Negative money is formatted as "-$1,004.22".
- Feb 29 date resolution no longer crashes.
- The evaluator's `ATTACH` path is passed safely.
**Files:** `code/main.py`, `llm.py`, `pipeline.py`, `comparisons.py`, `code/evaluation/recompute.py`, tests

### Checkpoint 2 (re-run): your review
- [ ] Run the 37 samples with the LLM and show the Checkpoint 2 table again.
- [ ] Full no-LLM preview: 0 FAIL under the stricter evaluator.

---

## Phase 3: Breadth (all 37 samples)

### - [x] T8: Derived calculator library + intent operation selection
**Description:** `derived.py` operations: per_100_spend, pp_cushion and gap, rate_after_extra_failures, max_numerator_within_limit, net_contribution and per-dollar, funnel_share, remaining_cap_room. The intent maps the ask to an operation and its inputs, and the results go into extra JSON fields with source IDs.
**Acceptance criteria:**
- [ ] Unit tests for each operation, including edge cases (zero denominator, exactly at the limit with `<=`).
- [ ] Sample cases 03, 05, 08, 11, 12, 21, 25, 27 and 28 produce the requested derived value, matching gold.
- [ ] The evaluator WARNs when a question asks for a calculation and the output doesn't contain it.
**Verification:** `pytest code/tests/test_derived.py`; run those sample cases, then the evaluator.
**Dependencies:** T7
**Files:** `code/agent/derived.py`, `code/agent/intent.py`, `code/evaluation/verdicts.py`, `code/tests/test_derived.py`
**Scope:** M

### - [x] T9: Scope and evidence trap logic + the net_value / max_confirmed_outcomes objectives
**Description:** Handle the traps found in the samples: tracing a delivery from a count (02), historic versus bookable audiences (15, 29), non-comparable peers (33), units versus households (07), zero versus blank (24), and look-alike install leaders (14, 22, 31). Add the ranking and allocation for the two remaining objectives (03, 12, 27).
**Acceptance criteria:**
- [x] Each listed sample matches gold on allocations and unallocated.
- [x] A tag file (`code/tests/traps.json`, JSON to avoid a YAML dependency) maps each sample to its trap types, and each trap type has at least one mutated-fixture test.
- [x] (from T8) Minimum-evidence rule (40 scored questions): "Require at least N confirmed outcomes before funding an unproven option". Do not fund a pair below N confirmed outcomes (define "unproven" from the data). Enforce in the allocator, the verifier and the evaluator.
- [x] (from T8) Worst-case bounds (2 questions, e.g. case_642): unresolved items that "can add at most one" adverse event, a worst-case rate that must meet the limit, best- and worst-case rates, and the most additional adverse events tolerable.
- [x] (from review) Full-budget reservation alternatives ("use at most one"; project whole outcomes = floor(price × historical outcomes per historical dollar); net = outcomes × (contribution − incentive) − price). T7b supplies the per-unit values; this item implements the reservation rule.
- [x] (from T4) Indivisible block bookings: 20 `ad_limits` reasons say "Signed indivisible booking … full block price … No partial placement". Book whole blocks or nothing, and use the projected-count rule stated in the question ("divide its quoted budget by the historical spend … round down").
- [x] (from T4) Multi-slot test quotes: mutually exclusive Standard and Accelerated slots, provisional or late quotes, and roster refreshes. Choose the largest feasible slot with a settled result by the date (case_433, the last MISSING_TEST_TIMING in the full preview).
**Verification:** `pytest code/tests/test_traps.py`; evaluator golden diff on those cases.
**Dependencies:** T8
**Files:** `code/agent/allocator.py`, `code/agent/tools.py`, `code/agent/intent.py`, `code/tests/traps.yaml`, `code/tests/test_traps.py`
**Scope:** M

### - [x] T10: Run all samples + calibrate
**Description:** Run all 37 samples and go through the golden report. Fix the clusters. Settle the `partial_window` and `projected` rule and record it in SPEC.
**Acceptance criteria:**
- [ ] Allocations and unallocated match gold in at least 90% of the 37 samples (SPEC criterion 3), and each mismatch is explained in the eval report.
- [ ] No FAIL verdicts on the samples, and the trap suite is green.
**Verification:** `main.py run --input dataset/sample_marketing_requests.csv`, then the evaluator golden report.
**Dependencies:** T9
**Files:** small edits across `code/agent/*`, plus `SPEC.md` (the calibration rule)
**Scope:** M

### Checkpoint 3: your review
- [ ] At least 90% of the samples match gold, with zero FAILs, and the trap suite is green.
- [ ] Per-case runtime and tokens on the samples are measured, with a projection for 500 cases.
- [ ] **Review with human:** the mismatch list, and approval of the full run.

---

## Phase 4: Scale to all 30 campaigns and 500 cases

### - [x] T11: Batch creative cards + a parallel, resumable runner
**Description:** Build cards for all 88 media files (cached). Add `--workers` and resume (skip cases that already have a valid trace). Keep the prompts compact.
**Acceptance criteria:**
- [x] 88 cards are cached, and a second run makes no LLM calls. (646 vision calls, 188,985 + 31,026 tokens; carousels split into files; one progressive JPEG re-encoded after an HTTP 400.)
- [x] Interrupting and resuming a run gives an identical `output.csv`. (Killed live after 1 case; the resume reused 1 and planned 5; byte-identical to a clean run.)
- [ ] (from T7) Fits the time budget: T7 measured about 15 s per case with the LLM (writer prompt about 2.3k tokens, mostly the evidence list), roughly 2.2 h for 500 cases. Trim the fact sheet and run cases in parallel (Ollama `OLLAMA_NUM_PARALLEL`) so the full run comes in under 2 h.
  - [x] Measured on 24 random uncached scored cases: 1 worker 246 s (10.25 s/case, about 1.42 h for 500); 2 workers 363 s (the local server splits generation throughput, about 10.8 tok/s). Generation dominates (prompt eval about 0.2 s). Use `--workers 1`. Same output either way.
**Verification:** run `build-creatives`; run on 50 cases, kill the run, resume, and diff the output.
**Dependencies:** T10
**Files:** `code/main.py`, `code/agent/creative.py`, `code/agent/runner.py`
**Scope:** S

### - [ ] T12: Full run + evaluation.md + usage_report.md
**Description:** Run all 500 cases to write root `output.csv`. Run the evaluator to get 500 verdicts, and generate the usage report from the final run's traces.
**Acceptance criteria:**
- [ ] 500 rows with the exact header, every JSON cell parses, and the verifier finds zero hard violations.
- [ ] `evaluation.md` has 500 verdicts, and the FAIL count is reported along with its root causes.
- [ ] `usage_report.md` lists the provider and model, number of calls, input and output tokens, totals, averages per request and cost ($0 locally, stated).
**Verification:** run the evaluator; a contract check script; spot-check 10 random cases by hand.
**Dependencies:** T11
**Files:** `output.csv`, `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`
**Scope:** S

### Checkpoint 4: your review
- [ ] All SPEC success criteria 1–6 are met.
- [ ] **Review with human:** the verdict distribution and any WARN clusters. Decide whether to iterate or freeze.

---

## Phase 5: Package (no upload without your explicit OK)

### - [ ] T13: Build code.zip per SUBMISSION.md
**Description:** Follow `SUBMISSION.md` and `agent_trace_instructions.md`: code, `evaluation/` (`evaluation.md`, `usage_report.md`) and the scored agent traces. Scan for secrets. Keep `log.txt`, the traces and artifacts out of git.
**Acceptance criteria:**
- [ ] The zip matches the layout in SUBMISSION.md, and no keys or credentials are in any file.
- [ ] `output.csv` is regenerated by the solution, not edited by hand.
**Verification:** list the zip contents; run a secret grep.
**Dependencies:** T12
**Files:** packaging only
**Scope:** S

### Checkpoint 5: your review
- [ ] **Review with human:** the artifacts are ready. Upload or submit only on your explicit instruction.
