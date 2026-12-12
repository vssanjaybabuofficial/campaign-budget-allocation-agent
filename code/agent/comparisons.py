"""A/B comparisons: analyze completed tests, propose new ones, check cost and timing.

Analyzed tests
- Every comparison visible at the cutoff is analyzed (matches the worked samples).
- `varied` is verified against the ad catalog and the scopes ("use the ad catalog
  ... to verify the treatment"), not taken from the prose alone. A stated second
  change ("also reports a CTA difference", "both X and Y") is a confound.
- A single element gets credit only when exactly one thing differs.

Proposed tests
- Built when the question asks for one. Cost = both arms + one-time fees, compared
  with the budget left after the rollout. Timing = start (day zero) + full delivery
  days + review days, compared with the date the result is needed by.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import PurePosixPath
from typing import Any

from agent.allocator import AllocationResult
from agent.creative import playback_window
from agent.data import Ad, Scope
from agent.metrics import Metric, PairMetrics, SecondaryMetric, metrics_for_deliveries
from agent.tools import CaseEvidence

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], start=1)}
WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                                     "nine", "ten", "eleven", "twelve"])}
OP_WORDS = {"<=": "at or below", "<": "below", ">=": "at or above", ">": "above", "==": "at"}

# --- formatting ------------------------------------------------------------------

def _num(x: float | None) -> float | int | None:
    if x is None:
        return None
    return int(x) if float(x).is_integer() else round(float(x), 2)


def _money(x: float) -> str:
    sign, v = ("-" if x < 0 else ""), _num(abs(x))
    return f"{sign}${v:,}" if isinstance(v, int) else f"{sign}${v:,.2f}"


def _pct(x: float) -> str:
    return f"{_num(x)}%"


def _primary_text(m: Metric, outcome_phrase: str) -> str:
    if m.value is None:
        return f"{m.name.replace('_', ' ')} {m.status}"
    if m.name == "cost_per_outcome":
        return f"{_money(m.value)} per {outcome_phrase}"
    if m.name == "net_value":
        return f"{_money(m.value)} net value"
    return f"{_num(m.value)} {outcome_phrase}s"


def _secondary_text(s: SecondaryMetric) -> str:
    name = s.name.replace("_", " ")
    if s.value is None:
        return f"{name} {s.status}"
    verdict = "meets" if s.meets_limit else "misses"
    return f"{name} {_pct(s.value)} ({s.numerator}/{s.denominator}) {verdict} the {s.operator} {_pct(s.limit)} limit"


def _metric_dict(m: Metric) -> dict[str, Any]:
    return {"name": m.name, "value": m.value, "unit": m.unit, "status": m.status}


def _secondary_dict(s: SecondaryMetric) -> dict[str, Any]:
    return {**_metric_dict(s), "operator": s.operator, "limit": _num(s.limit), "meets_limit": s.meets_limit,
            "numerator": s.numerator, "denominator": s.denominator}


# --- analyzed comparisons ---------------------------------------------------------

def _script(text: str) -> str | None:
    counts: dict[str, int] = defaultdict(int)
    for ch in text or "":
        if ch.isalpha():
            counts[unicodedata.name(ch, "UNKNOWN").split(" ")[0]] += 1
    return max(counts, key=counts.get).title() if counts else None


def _media_kind(path: str) -> str:
    first = next((p.strip() for p in (path or "").split("\n") if p.strip()), "")
    suffix = PurePosixPath(first).suffix.lower()
    return "video" if suffix in {".mp4", ".mov", ".webm"} else "image" if suffix in {".jpg", ".jpeg", ".png", ".webp"} else "none"


def _first_sentence(text: str | None) -> str:
    return re.split(r"(?<=[.!?])\s+", (text or "").strip())[0]


def catalog_diff(a: Ad, b: Ad, sa: Scope | None, sb: Scope | None) -> list[str]:
    """What actually differs between two arms' ads and audiences."""
    diffs = []
    if (a.media_path or "") != (b.media_path or ""):
        ka, kb = _media_kind(a.media_path), _media_kind(b.media_path)
        if {ka, kb} == {"video", "none"}:
            diffs.append("video attached versus text only")
        elif ka == kb:
            diffs.append(f"{ka} asset ({PurePosixPath(a.media_path).name} vs {PurePosixPath(b.media_path).name})")
        else:
            diffs.append(f"media format ({ka} vs {kb})")
    if (a.cta or None) != (b.cta or None):
        diffs.append(f"CTA label (“{a.cta or 'no label'}” vs “{b.cta or 'no label'}”)")
    if (a.ad_copy or "") != (b.ad_copy or ""):
        la, lb = _script(a.ad_copy), _script(b.ad_copy)
        if la and lb and la != lb:
            diffs.append(f"ad copy language ({la} script vs {lb} script)")
        elif _first_sentence(a.ad_copy) != _first_sentence(b.ad_copy):
            diffs.append("first sentence of the ad copy")
        else:
            diffs.append("ad copy wording")
    if sa and sb:
        for f in ["region", "audience", "platform", "channel", "device", "os", "language", "age_band"]:
            va, vb = getattr(sa, f), getattr(sb, f)
            if va != vb:
                diffs.append(f"{f.replace('_', ' ')} ({va} vs {vb})")
    return diffs


_CHANGE = re.compile(r"chang|differ|different|swap|replac", re.I)
_IGNORE = re.compile(r"Arm B contains the change|to verify the treatment|retains the original", re.I)
_CONFOUND = re.compile(r"\balso\b|\bboth\b[^.]*\band\b", re.I)
_GENERIC = re.compile(r"planned comparison changed the presentation", re.I)


def _stated_changes(texts: list[str]) -> list[str]:
    seen, out = set(), []
    for t in texts:
        for s in re.split(r"(?<=[.”])\s+", t):
            s = s.strip()
            if s and _CHANGE.search(s) and not _IGNORE.search(s) and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def parse_held_fixed(text: str) -> list[str]:
    items: list[str] = []
    for s in re.split(r"(?<=\.)\s+", text):
        if re.search(r"\b(control|treatment) ran\b", s, re.I) or not s.strip():
            continue
        s = re.sub(r"^(Both arms shared|Design controls and observed settings:|Same)\s*", "", s.strip(), flags=re.I)
        s = re.sub(r"\s*held fixed\.?$", "", s, flags=re.I).rstrip(".")
        for part in re.split(r",\s*|\s+and\s+", s):
            part = re.sub(r"^(and|same)\s+", "", part.strip(), flags=re.I).strip()
            if part:
                items.append(part)
    return items


def _arm_window(ev: CaseEvidence, rows: list) -> str | None:
    windows = {pw["window"] for r in rows if (pw := playback_window(ev, r.delivery_id))}
    return windows.pop() if len(windows) == 1 else None


def analyze_comparisons(ev: CaseEvidence) -> list[dict[str, Any]]:
    req = ev.request
    outcome_phrase = req.success_event.replace("_", " ")
    by_comp: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for arm in ev.ab_arms:
        by_comp[arm.comparison_id][arm.arm_id].append(arm)

    out = []
    for comp_id in sorted(by_comp):
        arms = by_comp[comp_id]
        if any(r.delivery_id not in ev.deliveries for rows in arms.values() for r in rows):
            continue   # an arm's delivery is not visible at the cutoff: not a completed comparison yet
        arm_ids = sorted(arms)
        # Pool only comparable deliveries: eligible scopes of this case that every arm ran in.
        # Anything else (e.g. "open prospecting outside the eligibility cohort") is reported apart.
        eligible = {s.scope_id for s in ev.scopes if s.eligible}
        arm_scopes = [{ev.deliveries[r.delivery_id].scope_id for r in arms[arm_id]} & eligible for arm_id in arm_ids]
        comparable = set.intersection(*arm_scopes) if arm_scopes else set()
        results, first_ad, first_scope, excluded_any = [], {}, {}, []
        for arm_id in arm_ids:
            all_ids = sorted(r.delivery_id for r in arms[arm_id])
            d_ids = [d for d in all_ids if ev.deliveries[d].scope_id in comparable] or all_ids
            excluded = []
            for d in all_ids:
                if d in d_ids:
                    continue
                scope = ev.scope(ev.deliveries[d].scope_id)
                why = ("ineligible scope" if scope is None or not scope.eligible else "scope not shared by both arms")
                x_spend, x_out, x_p, x_s = metrics_for_deliveries(ev, [d])
                excluded.append({"delivery_id": d, "scope_id": ev.deliveries[d].scope_id,
                                 "reason": f"{why}: {scope.audience if scope else 'unknown audience'}",
                                 "spend_usd": x_spend, "qualifying_outcomes": x_out,
                                 "primary": _metric_dict(x_p), "secondary": _secondary_dict(x_s)})
                excluded_any.append((arm_id, d, why))
            spend, outcomes, primary, secondary = metrics_for_deliveries(ev, d_ids)
            ad_ids = sorted({ev.deliveries[d].ad_id for d in d_ids})
            first_ad[arm_id] = ev.ads[ad_ids[0]]
            first_scope[arm_id] = ev.scope(ev.deliveries[d_ids[0]].scope_id)
            results.append({"arm_id": arm_id, "ad_variant_id": ad_ids[0] if len(ad_ids) == 1 else ad_ids,
                            "delivery_ids": d_ids, "spend_usd": spend, "qualifying_outcomes": outcomes,
                            "primary": _metric_dict(primary), "secondary": _secondary_dict(secondary),
                            "excluded_deliveries": excluded, "_p": primary, "_s": secondary})

        rows = [r for rows in arms.values() for r in rows]
        stated = _stated_changes([r.changed_element for r in rows])
        confound = any(_CONFOUND.search(s) for s in stated)
        a, b = arm_ids[0], arm_ids[-1]
        varied = catalog_diff(first_ad[a], first_ad[b], first_scope[a], first_scope[b])
        windows = {arm_id: _arm_window(ev, arms[arm_id]) for arm_id in (a, b)}
        if all(windows.values()) and windows[a] != windows[b]:
            varied.insert(0, f"playback window ({windows[a]} vs {windows[b]})")   # same video, different portion served
        elif confound and any(_GENERIC.search(s) for s in stated):
            varied.insert(0, "presentation (the planned change; verify in the delivery playback window)")
        for s in stated:   # a compound change the catalog cannot split ("both X and Y")
            if re.search(r"\bboth\b[^.]*\band\b", s, re.I):
                varied.append(s.rstrip("."))
        if not varied:
            varied = [s.rstrip(".") for s in stated if not _GENERIC.search(s)] or ["not identifiable from the catalog"]
        if excluded_any:
            mix = "; ".join(f"{arm} also ran {d} ({why})" for arm, d, why in excluded_any)
            varied.append(f"audience mix ({mix})")
        isolates = len(varied) == 1 and not confound and not excluded_any

        held = parse_held_fixed(rows[0].held_fixed)
        sa, sb = first_scope[a], first_scope[b]
        if sa and sb and sa.language and sa.language == sb.language:
            held.append(f"audience language ({sa.language})")

        lines = []
        for r in results:
            lines.append(f"{r['arm_id']} ({r['ad_variant_id']}): {_primary_text(r['_p'], outcome_phrase)} from "
                         f"{_money(r['spend_usd'])} and {r['qualifying_outcomes'] if r['qualifying_outcomes'] is not None else 'pending'} "
                         f"qualifying outcomes; {_secondary_text(r['_s'])}.")
        confirmed = [r for r in results if r["_p"].status == "confirmed" and r["_p"].value is not None]
        better = ""
        if len(confirmed) == len(results) == 2 and confirmed[0]["_p"].value != confirmed[1]["_p"].value:
            lower_is_better = req.objective == "cost_per_outcome"
            best = (min if lower_is_better else max)(confirmed, key=lambda r: r["_p"].value)
            better = f" {'Within the comparable eligible audience, ' if excluded_any else ''}{best['arm_id']} has the better {req.objective.replace('_', ' ')}."
        passing = [r["arm_id"] for r in results if r["_s"].meets_limit is True]
        verdict = (f" Only {passing[0]} stays within the limit." if len(passing) == 1 else
                   " Both arms stay within the limit." if len(passing) == len(results) else
                   " No arm is confirmed within the limit.")
        credit = (f" The test isolates {varied[0]}, so that element can take credit." if isolates else
                  f" More than one element differed ({'; '.join(varied)}), so credit goes to only the full ad as tested.")
        if excluded_any:
            credit += (" The reported totals pooled " + ", ".join(d for _, d, _ in excluded_any)
                       + " from outside the comparable eligible audience; those deliveries are excluded above,"
                       " so only the eligible-audience result can support a decision.")
        for r in results:
            r.pop("_p"), r.pop("_s")
        out.append({
            "status": "analyzed", "comparison_id": comp_id, "arms": arm_ids, "varied": varied,
            "held_fixed": held, "isolates_single_element": isolates,
            "finding": " ".join(lines) + better + verdict + credit, "arm_results": results,
        })
    return out


# --- test terms -------------------------------------------------------------------

@dataclass(frozen=True)
class TestTerms:
    __test__ = False   # not a pytest test class

    per_arm_usd: float
    fixed_fee_usd: float = 0.0
    required_per_arm: int | None = None
    available_per_arm: int | None = None
    assign_per_day: int | None = None
    review_days: int | None = None
    start_date: date | None = None
    source_id: str | None = None


def _n(token: str) -> int:
    return int(token) if token.isdigit() else WORDS[token.lower()]


def _resolve_date(text: str, as_of: date) -> date | None:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if m:
        return date.fromisoformat(m.group(1))
    m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2})\b", text, re.I)
    if not m:
        return None
    month, day = MONTHS[m.group(1).lower()], int(m.group(2))
    for year in range(as_of.year, as_of.year + 5):          # Feb 29 resolves to the next leap year
        try:
            d = date(year, month, day)
        except ValueError:
            continue
        if d >= as_of - timedelta(days=31):
            return d
    return None


_PER_ARM = re.compile(r"\$(\d+(?:\.\d+)?)(?:\s+of media)?\s*(?:for each|per|-per-)[ -]?arm", re.I)
_FEE = re.compile(r"one-time \$(\d+(?:\.\d+)?)|\$(\d+(?:\.\d+)?) (?:one-time )?(?:setup|set-up|readout) fee|setup is \$(\d+(?:\.\d+)?) once", re.I)


def terms_from_question(question: str) -> TestTerms | None:
    m = _PER_ARM.search(question)
    if not m:
        return None
    fee = _FEE.search(question)
    fee_usd = float(next(g for g in fee.groups() if g)) if fee else 0.0
    return TestTerms(per_arm_usd=float(m.group(1)), fixed_fee_usd=fee_usd)


def terms_from_limit_reason(reason: str, as_of: date, source_id: str | None = None) -> TestTerms | None:
    """Parse a signed test clearance. Provisional or block quotes are not test terms."""
    if re.search(r"provisional|too late to use|not a per-arm|indivisible", reason, re.I):
        return None
    m = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:for each|per)\s+arm", reason, re.I)
    if not m:
        return None
    fee = _FEE.search(reason)
    fee_usd = 0.0 if re.search(r"no setup charge|no setup fee", reason, re.I) or not fee else float(next(g for g in fee.groups() if g))
    num = r"(\d+|" + "|".join(WORDS) + r")"
    req_m = re.search(rf"(?:must book|takes|needs)\s+{num}\b", reason, re.I)
    avail_m = re.search(rf"{num}\s+(?:available|approved unique users) per arm", reason, re.I)
    day_m = re.search(rf"{num}\s+assigned per arm per day|assign\s+{num}\s+per arm each day|delivers\s+{num}\s+per arm per day", reason, re.I)
    review_m = re.search(rf"allow\s+{num}\s+(?:more\s+)?days? after delivery", reason, re.I)
    start_m = re.search(r"(?:test slot is|begins|start)\s+((?:" + "|".join(MONTHS) + r")\s+\d{1,2}|\d{4}-\d{2}-\d{2})", reason, re.I)
    pick = lambda mm: _n(next(g for g in mm.groups() if g)) if mm else None
    return TestTerms(
        per_arm_usd=float(m.group(1)), fixed_fee_usd=fee_usd,
        required_per_arm=pick(req_m), available_per_arm=pick(avail_m), assign_per_day=pick(day_m),
        review_days=pick(review_m), start_date=_resolve_date(start_m.group(1), as_of) if start_m else None,
        source_id=source_id,
    )


def feasibility(terms: TestTerms, budget_usd: float, rollout_usd: float,
                result_needed_by: date | None = None) -> dict[str, Any]:
    est = 2 * terms.per_arm_usd + terms.fixed_fee_usd
    avail = round(budget_usd - rollout_usd, 2)
    out: dict[str, Any] = {"estimated_cost_usd": _num(est), "available_for_test_usd": _num(avail),
                           "fits_budget": est <= avail + 1e-9,
                           "cost_basis": f"2 arms × {_money(terms.per_arm_usd)}"
                                         + (f" + {_money(terms.fixed_fee_usd)} one-time fee" if terms.fixed_fee_usd else "")}
    delivery_days = None
    if terms.required_per_arm and terms.assign_per_day:
        delivery_days = math.ceil(terms.required_per_arm / terms.assign_per_day)
        out["delivery_days"] = delivery_days
    if terms.required_per_arm is not None:
        out["required_per_arm"] = terms.required_per_arm
    if terms.required_per_arm is not None and terms.available_per_arm is not None:
        out["available_per_arm"] = terms.available_per_arm
        out["sample_feasible"] = terms.required_per_arm <= terms.available_per_arm
    result_date = None
    if terms.start_date and delivery_days is not None:
        result_date = terms.start_date + timedelta(days=delivery_days + (terms.review_days or 0))
        out["start_date"] = terms.start_date.isoformat()
        out["review_days"] = terms.review_days or 0
        out["result_date"] = result_date.isoformat()
    if result_needed_by and result_date:
        out["result_needed_by"] = result_needed_by.isoformat()
        out["fits_deadline"] = result_date <= result_needed_by
    return out


# --- proposed tests ---------------------------------------------------------------

_ELEMENTS = [
    (r"opening|first shot|opener|first scene", "opening scene"),
    (r"\bcta\b|button", "CTA label"),
    (r"framing|cup|still|image|photo|crop|artwork|render", "image composition"),
    (r"sentence|\bline\b|copy|wording|message|caption|headline|instruction|example", "copy line"),
]
_KEPT_TO_LABEL = [(r"\bcta\b|button", "CTA label"), (r"copy|caption|headline|wording|\bline\b", "copy line"),
                  (r"image|photo|still|artwork|render", "image composition"), (r"opening|video|\bclip\b", "opening scene")]
_TEST_SENTENCE = re.compile(r"test|comparison|experiment|a/b|\bedit\b|variant|version|\barm", re.I)


def _sentences_of(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+", text) if s.strip()]


def kept_items(question: str) -> list[str]:
    """Things the request says to keep: 'Keep the general PDF and current CTA.' -> [general PDF, current CTA]."""
    items = []
    for s in _sentences_of(question):
        m = re.match(r"keep\s+(?:the\s+)?(.*?)(?:\s+fixed\b.*|\s+unchanged\b.*)?[.?!]?$", s, re.I)
        if m:
            for part in re.split(r",\s*|\s+and\s+", m.group(1)):
                part = re.sub(r"^(?:and|the|currently approved)\s+", "", part.strip(), flags=re.I).strip()
                if part:
                    items.append(part)
    return items


def _kept_labels(kept: list[str]) -> set[str]:
    return {label for item in kept for pat, label in _KEPT_TO_LABEL if re.search(pat, item, re.I)}


def _element(question: str) -> str | None:
    """The element the request asks to change: earliest match in its test sentences, never a kept element."""
    banned = _kept_labels(kept_items(question))
    sentences = [s for s in _sentences_of(question) if not s.lower().startswith("keep")]
    for pool in ([s for s in sentences if _TEST_SENTENCE.search(s)], sentences):
        best = None
        for i, sentence in enumerate(pool):
            for pat, label in _ELEMENTS:
                m = re.search(pat, sentence, re.I)
                if m and label not in banned and (best is None or (i, m.start()) < best[0]):
                    best = ((i, m.start()), label)
        if best:
            return best[1]
    return None


def _fallback_element(question: str, media_path: str) -> str:
    banned = _kept_labels(kept_items(question))
    kind = _media_kind(media_path)
    order = {"video": ["opening scene", "copy line", "image composition"],
             "image": ["image composition", "copy line", "opening scene"]}.get(kind, ["copy line", "image composition"])
    return next((e for e in order if e not in banned), order[0])


def _named_test_ad(question: str, ev: CaseEvidence) -> str | None:
    m = re.search(r"\btest (?:for|on|of) (ad_\d+)", question, re.I)
    if m and m.group(1) in ev.ads:
        return m.group(1)
    for sentence in _sentences_of(question):
        if _TEST_SENTENCE.search(sentence):
            ads = [a for a in re.findall(r"ad_\d+", sentence) if a in ev.ads and ev.ads[a].ad_source == "campaign"]
            if len(ads) == 1:
                return ads[0]
    return None


def _cohort_condition(ev: CaseEvidence, ad_id: str) -> dict[str, Any] | None:
    """'... only if the current cohort has a settled count of zero': the ad's latest cohort must be confirmed at 0."""
    if not re.search(r"only if the current cohort has a settled count of zero", ev.request.question, re.I):
        return None
    client = {s.scope_id for s in ev.scopes}
    cohorts = sorted((d for d in ev.deliveries.values() if d.ad_id == ad_id and d.scope_id in client),
                     key=lambda d: (d.delivery_date, d.delivery_id))
    if not cohorts:
        return {"condition_met": False, "state": f"{ad_id} has no visible cohort", "source": None}
    current = cohorts[-1]
    snap = ev.primary_for(current.delivery_id)
    if snap is None:
        state, met = f"{current.delivery_id} has no {ev.request.success_event.replace('_', ' ')} report", False
    elif snap.status == "pending":
        state, met = f"{current.delivery_id} is still pending" + (f" until {snap.settles_on}" if snap.settles_on else ""), False
    else:
        state, met = f"{current.delivery_id} settled at {snap.count}", snap.count == 0
    return {"condition_met": met, "state": state, "source": snap.report_id if snap else current.delivery_id}


def _result_needed_by(question: str, as_of: date) -> date | None:
    m = re.search(r"\b(?:by|before|on or before)\s+((?:" + "|".join(MONTHS) + r")\s+\d{1,2}|\d{4}-\d{2}-\d{2})",
                  question, re.I)
    return _resolve_date(m.group(1), as_of) if m else None


def slot_terms(reason: str, as_of: date, source_id: str | None = None) -> list[tuple[str, TestTerms]]:
    """Mutually exclusive test slots in one signed note: [(name, terms)], each priced as a TOTAL for both arms."""
    if not re.search(r"slots are mutually exclusive", reason, re.I):
        return []
    num = r"(\d+|" + "|".join(WORDS) + r")"
    start_m = re.search(r"\bstart\s+((?:" + "|".join(MONTHS) + r")\s+\d{1,2}|\d{4}-\d{2}-\d{2})", reason, re.I)
    review_m = re.search(rf"allow\s+{num}\s+(?:more\s+)?days? after delivery", reason, re.I)
    start = _resolve_date(start_m.group(1), as_of) if start_m else None
    review = _n(review_m.group(1)) if review_m else None
    slots = []
    for sentence in re.split(r"(?<=\.)\s+", reason):
        m = re.match(r"(\w+) costs \$(\d+(?:\.\d+)?) total", sentence)
        if not m:
            continue
        need = re.search(rf"needs\s+{num}\b", sentence, re.I)
        avail = re.search(rf"has\s+{num}\s+(?:available|approved unique users) per arm", sentence, re.I)
        per_day = re.search(rf"(?:delivers|deliver)\s+{num}\s+per arm per day", sentence, re.I)
        pick = lambda mm: _n(mm.group(1)) if mm else None
        slots.append((m.group(1), TestTerms(per_arm_usd=float(m.group(2)) / 2, required_per_arm=pick(need),
                                            available_per_arm=pick(avail), assign_per_day=pick(per_day),
                                            review_days=review, start_date=start, source_id=source_id)))
    return slots


def _choose_slot(ev: CaseEvidence, rollout: float) -> dict[str, Any] | None:
    """'Choose the largest feasible slot': fits the budget, the sample and the result date; largest sample wins."""
    req = ev.request
    for lim in sorted([*ev.active_limits, *ev.upcoming_limits], key=lambda l: l.limit_id):
        slots = slot_terms(lim.reason, req.as_of, lim.limit_id)
        if not slots:
            continue
        needed_by = _result_needed_by(req.question, req.as_of)
        rows = []
        for name, terms in slots:
            f = feasibility(terms, req.budget_usd, rollout, needed_by)
            f["cost_basis"] = f"{name} slot, {_money(2 * terms.per_arm_usd)} total for both arms"
            rows.append({"slot": name, **f})
        ok = [r for r in rows if r["fits_budget"] and r.get("sample_feasible", True) and r.get("fits_deadline", True)]
        best = max(ok or rows, key=lambda r: (r.get("required_per_arm") or 0, -r["estimated_cost_usd"]))
        chosen = {k: v for k, v in best.items() if k != "slot"}
        chosen.update({"chosen_slot": best["slot"] if ok else None, "slots": rows, "terms_source_id": lim.limit_id})
        if not ok:
            chosen["slot_note"] = "No slot fits the budget, sample and result date; the largest is shown for reference."
        return chosen
    return None


def _case_test_terms(ev: CaseEvidence) -> TestTerms | None:
    for lim in sorted([*ev.active_limits, *ev.upcoming_limits], key=lambda l: l.limit_id):
        t = terms_from_limit_reason(lim.reason, ev.request.as_of, lim.limit_id)
        if t:
            return t
    return None


def propose_test(ev: CaseEvidence, pairs: list[PairMetrics], result: AllocationResult,
                 element: str | None = None, change: str | None = None) -> dict[str, Any] | None:
    req = ev.request
    kept = kept_items(req.question)
    if element and element in _kept_labels(kept):
        element = None                                   # the LLM may not pick what the client said to keep
    element = element or _element(req.question)
    funded = [a.ad_id for a in result.allocations]
    candidates = funded or [p.ad_id for p in pairs]
    named = _named_test_ad(req.question, ev)
    if not candidates and not named:
        return None
    base = named or candidates[0]
    if not named and (element == "opening scene" or re.search(r"\bclip\b|video segment|opening", req.question, re.I)):
        # an opening edit belongs on a video with measured segments; prefer funded, else the clip the request names
        with_segments = {ev.deliveries[g.delivery_id].ad_id for g in ev.segments if g.delivery_id in ev.deliveries}
        videos = [ad for ad in [*candidates, *(p.ad_id for p in pairs)]
                  if _media_kind(ev.ads[ad].media_path) == "video" and ad in with_segments]
        base = videos[0] if videos else next((ad for ad in candidates if _media_kind(ev.ads[ad].media_path) == "video"), base)
    element = element or _fallback_element(req.question, ev.ads[base].media_path)
    scope_id = next((a.scope_id for a in result.allocations if a.ad_id == base),
                    next((p.scope_id for p in pairs if p.ad_id == base), None))
    scope = ev.scope(scope_id) if scope_id else None
    audience = f"{scope.region or scope.country} audience" if scope else "eligible audience"
    held = [audience, "placement", "offer", "CTA label", "spend per arm", "delivery dates", "copy", "media asset"]
    clash = {"CTA label": {"CTA label"}, "copy line": {"copy"}, "image composition": {"media asset"},
             "opening scene": {"media asset"}}.get(element, set())
    held = [h for h in held if h not in clash]
    held += [k for k in kept if k not in held and not re.search(re.escape(element), k, re.I)]
    outcome = req.success_event.replace("_", " ")
    primary_goal = {"cost_per_outcome": f"lowers cost per {outcome}",
                    "net_value": "raises net value after returns",
                    "max_confirmed_outcomes": f"adds confirmed {outcome}s"}[req.objective]
    rule = (f"Switch to the revised {element} only if it {primary_goal} versus the current version and "
            f"{req.secondary_metric.replace('_', ' ')} stays {OP_WORDS.get(req.secondary_operator, req.secondary_operator)} "
            f"{_pct(req.secondary_limit_pct)} once both arms settle; otherwise keep the current {base}.")
    condition = _cohort_condition(ev, base)
    if condition and not condition["condition_met"]:
        rule = (f"Hold this test: the request runs it only if the current cohort has a settled count of zero, and "
                f"{condition['state']}. Revisit when it settles. Once run: " + rule)
    proposal: dict[str, Any] = {
        "status": "proposed", "comparison_id": None,
        "arms": [f"current {base} {element}", f"{base}: {change.rstrip('.')}" if change else f"{base} with a revised {element}"],
        "varied": [element], "held_fixed": held, "decision_rule": rule, "base_ad_variant_id": base,
    }
    if condition:
        proposal.update({"condition": "current cohort has a settled count of zero",
                         "condition_met": condition["condition_met"], "condition_state": condition["state"],
                         "condition_source_id": condition["source"],
                         "recommendation": "run" if condition["condition_met"] else "hold"})
    rollout_total = sum(a.amount_usd for a in result.allocations)
    slot = None if terms_from_question(req.question) else _choose_slot(ev, rollout_total)
    if slot:
        proposal.update(slot)
        return proposal
    terms = terms_from_question(req.question) or _case_test_terms(ev)
    if terms:
        rollout = sum(a.amount_usd for a in result.allocations)
        proposal.update(feasibility(terms, req.budget_usd, rollout, _result_needed_by(req.question, req.as_of)))
        if terms.source_id:
            proposal["terms_source_id"] = terms.source_id
    return proposal
