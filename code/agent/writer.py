"""Narrative writer: the LLM turns a verified fact sheet into prose; code checks every number.

- The fact sheet is the plan's own verified output (allocations, metrics, comparisons,
  creative recommendations) plus the request. The LLM never sees raw tables and never
  produces numbers the code did not compute.
- Grounding: every number in the prose must appear in the verified row or the request
  (record ids like ad_13 are ignored). One retry with the offending numbers named,
  then the deterministic template.
- Copy edits: the LLM picks WHICH sentence of the served copy a test should change (by
  meaning, from a numbered list) and drafts the replacement; code validates both.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

from agent.data import Request
from agent.llm import LLMClient

_ID = re.compile(r"\b[a-z]+(?:-[a-z]+)*_\d+\b")
_MONTHS = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
# Dates and video timestamps are validated elsewhere; their parts are not quantities.
_NOT_QUANTITY = re.compile(rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b{_MONTHS}\s+\d{{1,2}}(?:,\s*\d{{4}})?\b"
                           r"|\b\d{1,2}:\d{2}(?:\.\d+)?\b")
_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def extract_numbers(text: str) -> set[float]:
    text = _NOT_QUANTITY.sub(" ", _ID.sub(" ", text or ""))
    return {round(float(m.replace(",", "")), 2) for m in _NUM.findall(text)}


def _request_text(req: Request) -> str:
    d = asdict(req)
    return " ".join(str(v) for v in d.values() if v is not None)


def allowed_numbers(row: dict[str, str], req: Request) -> set[float]:
    """Numbers already verified in the row, plus those stated in the request."""
    text = " ".join(v for k, v in row.items() if k != "rationale") + " " + _request_text(req)
    base = extract_numbers(text) | {0.0}          # "nothing committed" is always a safe quantity
    return base | {round(n, 1) for n in base} | {float(round(n)) for n in base if n == round(n, 1) and n >= 1}


def ungrounded_numbers(prose: str, row: dict[str, str], req: Request) -> set[float]:
    allowed = allowed_numbers(row, req)
    return {n for n in extract_numbers(prose) if n not in allowed}


# --- rationale ---------------------------------------------------------------------

WRITER_SYSTEM = (
    "You write the rationale for an advertising budget plan for a client. Use only the facts provided. "
    "Every number you write must appear in the facts exactly as given; never compute new numbers. "
    "Lead with the decision, then the reason, then what would change the plan. At most 3 sentences and 70 words. "
    "Plain business English: write metric names in words (cost per fulfilled order, uninstall rate), never "
    "field names with underscores; money as $9; dates like Jun 8; ad ids such as ad_12 are fine, scope ids are not. "
    'No markdown. Return JSON: {"rationale": "..."}.'
)
MAX_WORDS = 90
_FIELD_NAME = re.compile(r"\b[a-z]+_[a-z_]+\b")      # snake_case like cost_per_outcome (ids carry digits)
_SCOPE_ID = re.compile(r"\bscope_\d+\b")


def style_problems(text: str) -> list[str]:
    problems = []
    if len(text.split()) > MAX_WORDS:
        problems.append(f"it has {len(text.split())} words; use at most 70")
    names = sorted(set(_FIELD_NAME.findall(_ID.sub(" ", text))) | set(_SCOPE_ID.findall(text)))
    if names:
        problems.append(f"it uses internal names ({', '.join(names)}); write them in plain words")
    return problems


_MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_SNAKE = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


def short_date(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{_MONTH_ABBR[int(m) - 1]} {int(d)}"


def plainify(value: Any, labels: dict[str, str]) -> Any:
    """Values in reader language: scope ids → market names, ISO dates → 'Jun 8', snake_case → words."""
    if isinstance(value, dict):
        return {k: plainify(v, labels) for k, v in value.items()}
    if isinstance(value, list):
        return [plainify(v, labels) for v in value]
    if not isinstance(value, str):
        return value
    text = re.sub(r"\bscope_\d+\b", lambda m: labels.get(m.group(0), "that market"), value)
    text = _ISO.sub(lambda m: short_date(m.group(0)), text)
    return _SNAKE.sub(lambda m: m.group(0).replace("_", " "), text)


def fact_sheet(row: dict[str, str], req: Request, notes: list[str],
               labels: dict[str, str] | None = None) -> dict[str, Any]:
    cells = {k: json.loads(v) for k, v in row.items() if k.endswith("_json")}
    for c in cells["comparisons_json"]:
        c.pop("arm_results", None)          # the finding already states the arm numbers
    return plainify({
        "request": {"question": req.question, "budget_usd": req.budget_usd, "objective": req.objective,
                    "qualifying_outcome": req.success_event.replace("_", " "),
                    "secondary_limit": f"{req.secondary_metric.replace('_', ' ')} {req.secondary_operator} {req.secondary_limit_pct:g}%",
                    "as_of": str(req.as_of), "decision_deadline": str(req.decision_deadline)},
        "allocations": cells["allocations_json"], "unallocated_budget_usd": row["unallocated_budget_usd"],
        "metrics": cells["decision_metrics_json"], "comparisons": cells["comparisons_json"],
        "creative_recommendations": cells["creative_recommendations_json"],
        "evidence": [f"{e['source_id']}: {e['detail']}" for e in cells["evidence_refs_json"]],
        "planner_notes": notes,
    }, labels or {})


def _figures_part(template: str) -> str:
    """The template's 'Figures: ...' sentence (a decimal point like 4.12 does not end it)."""
    start = template.find("Figures: ")
    if start < 0:
        return ""
    rest = template[start:]
    end = re.search(r"\.(?=\s+[A-Z$]|$)", rest)
    return rest[: end.end()] if end else rest


def _states_figures(text: str, figures: str) -> bool:
    """Every figure already appears in the LLM text: its quantities, or its own words when it has none."""
    have = extract_numbers(text)
    for part in figures.removeprefix("Figures: ").rstrip(".").split("; "):
        nums = extract_numbers(part)
        if nums and not nums <= have:
            return False
        if not nums and re.sub(r"^\S+ in [^ ]+(?: [A-Z][\w-]*)* ", "", part).lower() not in text.lower():
            return False
    return True


def write_rationale(client: LLMClient | None, row: dict[str, str], req: Request, template: str,
                    notes: list[str], labels: dict[str, str] | None = None) -> tuple[str, dict[str, Any]]:
    """LLM prose that must be grounded, plainly worded and consistent with the plan; else the template."""
    meta: dict[str, Any] = {"source": "template", "attempts": 0, "rejected": []}
    if client is None:
        return template, meta
    facts = json.dumps(fact_sheet(row, req, notes, labels), ensure_ascii=False, separators=(",", ":"))
    prompt = f"Facts:\n{facts}\n\nWrite the rationale that answers the request's question with these facts."
    for attempt in (1, 2):
        meta["attempts"] = attempt
        r = client.chat_json(WRITER_SYSTEM, prompt, purpose="writer")
        text = (r.data or {}).get("rationale") if r.data else None
        if not isinstance(text, str) or not text.strip():
            meta["rejected"].append({"attempt": attempt, "error": r.error or "no rationale"})
            if r.data is None:
                break                        # model unavailable: no point retrying
            continue
        text = " ".join(text.split())
        bad = ungrounded_numbers(text, row, req)
        style = style_problems(text) + consistency_problems(text, row, labels or {})
        if not bad and not style:
            meta["source"] = "llm"
            figures = _figures_part(template)
            if figures and not _states_figures(text, figures):
                text = f"{text} {figures}"          # the asked-for figures are not optional
                meta["figures_appended"] = True
            return text, meta
        meta["rejected"].append({"attempt": attempt, "ungrounded": sorted(bad), "style": style})
        feedback = []
        if bad:
            feedback.append("it used numbers that are not in the facts: " + ", ".join(f"{n:g}" for n in sorted(bad))
                            + " (use only numbers that appear in the facts)")
        feedback += style
        prompt += "\n\nRewrite your previous answer: " + "; ".join(feedback) + "."
    return template, meta


# --- copy edits ---------------------------------------------------------------------

COPY_SYSTEM = (
    "You edit advertising copy for an A/B test. Pick the ONE sentence of the served copy that the request "
    "is about, by meaning, and draft its replacement. Do not invent prices, discounts or numbers. "
    'Return JSON: {"sentence_index": <0-based index>, "replacement": "<one sentence>"}.'
)


def _sentences(text: str | None) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]


def refine_copy_edit(client: LLMClient | None, rec: dict[str, Any], ad_copy: str | None,
                     question: str) -> tuple[dict[str, Any], dict[str, Any]]:
    meta: dict[str, Any] = {"applied": False}
    sentences = _sentences(ad_copy)
    if client is None or len(sentences) < 2:
        return rec, meta
    numbered = "\n".join(f"{i}: {s}" for i, s in enumerate(sentences))
    r = client.chat_json(COPY_SYSTEM, f"Request: {question}\nElement to change: {rec.get('element')}\n"
                                      f"Served copy, one sentence per line:\n{numbered}", purpose="copy_edit")
    d = r.data or {}
    idx, repl = d.get("sentence_index"), d.get("replacement")
    if not isinstance(idx, int) or not 0 <= idx < len(sentences):
        meta["rejected"] = f"bad index {idx!r}"
        return rec, meta
    if not isinstance(repl, str) or not 0 < len(repl.strip()) <= 200 or repl.strip() == sentences[idx]:
        meta["rejected"] = "bad replacement"
        return rec, meta
    if extract_numbers(repl) - extract_numbers(f"{ad_copy} {question}"):
        meta["rejected"] = "replacement introduces numbers"
        return rec, meta
    repl = " ".join(repl.split())
    meta.update({"applied": True, "sentence_index": idx})
    return {**rec, "reference": sentences[idx], "proposed_change": f"Replace it with “{repl}”",
            "reason": f"The served {rec['ad_variant_id']} copy reads “{sentences[idx]}”; the test changes only this sentence."}, meta


# --- the rationale must agree with the plan --------------------------------------------------

_AD = re.compile(r"\bad_\d+\b", re.I)
_CLAUSE = re.compile(r"(?<=[.;!?])\s+|\s+but\s+|\s+while\s+|\s+whereas\s+", re.I)
_NEGATIVE = re.compile(r"\bnot funded\b|\bmiss(?:es|ed)?\b|\bfails?\b|\bexcluded\b|\bclosed\b|\bnothing goes\b"
                       r"|\bno budget\b|\bpending\b|\brejected\b|\bineligible\b|\bskip\w*", re.I)
_BOOKING = re.compile(r"\b(?:fund|allocate|book|put|use|keep|commit|reserve)\b", re.I)
_HEDGE = re.compile(r"\b(?:if|would|could|test\w*|revisit|later|until|not|instead|rather than|over)\b", re.I)


def _subject(mentions: list[tuple[int, str]], pos: int) -> str | None:
    """The ad a negative word is about: the nearest mention before it, else the nearest after it."""
    before = [ad for at, ad in mentions if at < pos]
    if before:
        return before[-1]
    after = [ad for at, ad in mentions if at > pos]
    return after[0] if after else None


def consistency_problems(text: str, row: dict[str, str], scope_regions: dict[str, str]) -> list[str]:
    """Claims about ads in the prose that contradict the plan in the same row."""
    allocations = json.loads(row["allocations_json"])
    funded: dict[str, set[str]] = {}
    for a in allocations:
        funded.setdefault(a["ad_variant_id"], set()).add(a["scope"]["scope_id"])
    known = {m.lower() for k, v in row.items() if k != "rationale" for m in _AD.findall(v)}
    unfunded_regions: dict[str, set[str]] = {}
    for m in json.loads(row["decision_metrics_json"]):
        ad, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        if sid not in funded.get(ad, set()) and sid in scope_regions:
            unfunded_regions.setdefault(ad, set()).add(scope_regions[sid].lower())

    problems = []
    for ad in sorted({m.lower() for m in _AD.findall(text or "")} - known):
        problems.append(f"{ad} is not part of this plan")
    for clause in _CLAUSE.split(text or ""):
        low = clause.lower()
        mentions = [(m.start(), m.group(0).lower()) for m in _AD.finditer(clause)]
        negated = {_subject(mentions, neg.start()) for neg in _NEGATIVE.finditer(clause)} - {None}
        for ad in negated:
            if ad in funded and not any(r in low for r in unfunded_regions.get(ad, ())):
                problems.append(f"{ad} is funded, but the text says it is not ({clause.strip()!r})")
        for ad in {a for _, a in mentions}:
            if ad not in funded and ad in known and _BOOKING.search(clause) and not _HEDGE.search(clause) \
                    and not _NEGATIVE.search(clause):
                problems.append(f"{ad} is not funded, but the text books it ({clause.strip()!r})")
    return problems
