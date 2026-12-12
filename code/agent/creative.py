"""Creatives: cached vision cards and evidence-based creative recommendations.

Cards (built once, offline: `main.py build-creatives`)
- Video: one frame per second of the ORIGINAL video (ffmpeg), each described by
  the vision model; frames carry their window (e.g. 00:04–00:05) so timestamps
  are measured from the start of the linked original video.
- Image: one description with on-screen text and visible details.
- Cached as JSON under cards_dir; planning runs only read them.

Recommendations (deterministic)
- Video opening: among the measured segments of the ad's delivery, the later
  window with the most CTA clicks per 100 playbacks at its start is proposed as
  the opening when it beats the current opening. The vision card only supplies
  what is on screen in that window. Segment engagement picks what to test;
  qualifying outcomes decide whether to fund it.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from agent.llm import LLMClient
from agent.tools import CaseEvidence

CARD_VERSION = 2   # 2: each card records the model usage it took to build
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm"}

_FRAME_SYSTEM = "You describe frames of advertising videos and images. Return JSON only. Report only what is visible."
_FRAME_PROMPT = (
    "This is one frame from the window starting at {start} ({window}) of a {duration}-second ad video. "
    'Return {{"on_screen_text": [exact text visible, including captions], "subjects": [people/objects], '
    '"description": "one short sentence describing the shot"}}.'
)
_IMAGE_PROMPT = (
    "This is a still advertising image. Return "
    '{"on_screen_text": [exact text visible], "subjects": [people/objects], '
    '"visible_details": [specific details a reviewer would check: counts of items, addresses, prices, offers, logos], '
    '"description": "one short sentence describing the image"}.'
)


# --- time formatting --------------------------------------------------------------

def fmt_ts(ms: int) -> str:
    """00:07.8 style, measured from the start of the original video."""
    minutes, rest = divmod(int(ms), 60_000)
    seconds = rest / 1000
    whole = int(seconds)
    frac = f"{seconds - whole:.3f}"[1:].rstrip("0").rstrip(".")
    return f"{minutes:02d}:{whole:02d}{frac}"


def window(start_ms: int, end_ms: int) -> str:
    return f"{fmt_ts(start_ms)}–{fmt_ts(end_ms)}"


# --- media files (an ad's media_path may hold several files, one per line: a carousel) -------

def media_files(media_path: str | None) -> list[str]:
    return [p.strip() for p in (media_path or "").split("\n") if p.strip()]


def media_to_describe(ds) -> list[str]:
    """Every distinct individual media file referenced by any ad, in a stable order."""
    files: set[str] = set()
    for (media_path,) in ds.execute("ads", "SELECT media_path FROM ads WHERE media_path != ''"):
        files.update(media_files(media_path))
    return sorted(files)


def build_all(paths: list[str], builder) -> tuple[int, dict[str, str]]:
    """Run `builder` per file; one failure is recorded and the rest still get built."""
    ok, errors = 0, {}
    for path in paths:
        try:
            builder(path)
            ok += 1
        except Exception as exc:  # noqa: BLE001 — isolate bad media files
            errors[path] = f"{type(exc).__name__}: {exc}"
    return ok, errors


# --- frames and cards ----------------------------------------------------------------

def media_duration_ms(path: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         check=True, capture_output=True, text=True).stdout.strip()
    return round(float(out) * 1000)


def extract_frames(video: Path, out_dir: Path) -> list[tuple[int, Path]]:
    """One frame per second window, taken mid-window (the last, short window at its midpoint)."""
    duration = media_duration_ms(video)
    frames = []
    for s in range(math.ceil(duration / 1000)):
        start = s * 1000
        t = start + min(500, (duration - start) // 2)
        out = Path(out_dir) / f"frame_{t:06d}.jpg"
        for seek in (t, max(t - 100, 0)):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{seek / 1000:.3f}", "-i", str(video),
                            "-frames:v", "1", "-vf", "scale=512:-2", str(out)], check=False, capture_output=True)
            if out.exists() and out.stat().st_size > 0:
                break
        if out.exists() and out.stat().st_size > 0:
            frames.append((t, out))
    return frames


def _card_path(cards_dir: Path, media_path: str) -> Path:
    return Path(cards_dir) / (re.sub(r"[^\w.-]+", "__", media_path) + ".json")


def load_card(cards_dir: Path, media_path: str) -> dict[str, Any] | None:
    path = _card_path(cards_dir, media_path)
    if not media_path or not path.exists():
        return None
    card = json.loads(path.read_text(encoding="utf-8"))
    return card if card.get("card_version") == CARD_VERSION else None


def ad_card(cards_dir: Path, media_path: str | None) -> dict[str, Any] | None:
    """The card for an ad: its single file's card, or a merged card for a carousel of images."""
    files = media_files(media_path)
    cards = [c for c in (load_card(cards_dir, f) for f in files) if c]
    if not cards:
        return None
    if len(files) == 1:
        return cards[0]
    details, texts = [], []
    for i, c in enumerate(cards, start=1):
        details += [f"image {i}: {d}" for d in c.get("visible_details") or [c.get("description", "")] if d]
        texts += [t for t in c.get("on_screen_text", []) if t not in texts]
    return {"media_path": media_path, "kind": "image", "visible_details": details, "on_screen_text": texts,
            "description": cards[0].get("description", ""), "images": len(cards), "card_version": CARD_VERSION}


def _list(value: Any) -> list[str]:
    return [str(v) for v in value if isinstance(v, (str, int, float))] if isinstance(value, list) else []


def build_card(dataset_root: Path, media_path: str, client: LLMClient, cards_dir: Path) -> dict[str, Any]:
    cached = load_card(cards_dir, media_path)
    if cached is not None:
        return cached
    first_call = len(client.calls)
    src = Path(dataset_root) / media_path
    if src.suffix.lower() in VIDEO_SUFFIXES:
        duration = media_duration_ms(src)
        frames = []
        with tempfile.TemporaryDirectory() as tmp:
            for t, frame in extract_frames(src, Path(tmp)):
                start = (t // 1000) * 1000
                end = min(start + 1000, duration)
                r = client.chat_json(_FRAME_SYSTEM, _FRAME_PROMPT.format(start=fmt_ts(start), window=window(start, end),
                                                                         duration=round(duration / 1000, 1)),
                                     images=[frame], purpose="creative")
                d = r.data or {}
                frames.append({"t_ms": t, "window": window(start, end), "window_start_ms": start,
                               "window_end_ms": end, "on_screen_text": _list(d.get("on_screen_text")),
                               "subjects": _list(d.get("subjects")), "description": str(d.get("description") or ""),
                               "error": r.error})
        card = {"media_path": media_path, "kind": "video", "duration_ms": duration, "frames": frames}
    else:
        r = client.chat_json(_FRAME_SYSTEM, _IMAGE_PROMPT, images=[src], purpose="creative")
        if r.error and "400" in r.error:   # the model rejects some progressive JPEGs: retry a re-encoded copy
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / "reencoded.jpg"
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), str(copy)],
                               check=False, capture_output=True)
                if copy.exists() and copy.stat().st_size > 0:
                    r = client.chat_json(_FRAME_SYSTEM, _IMAGE_PROMPT, images=[copy], purpose="creative")
        d = r.data or {}
        card = {"media_path": media_path, "kind": "image", "on_screen_text": _list(d.get("on_screen_text")),
                "subjects": _list(d.get("subjects")), "visible_details": _list(d.get("visible_details")),
                "description": str(d.get("description") or ""), "error": r.error}
    used = [r for r in client.calls[first_call:] if not r.error]   # cached answers count at their original cost
    card.update({"card_version": CARD_VERSION, "model": client.model,
                 "llm_usage": {"calls": len(used), "prompt_tokens": sum(r.prompt_tokens for r in used),
                               "completion_tokens": sum(r.completion_tokens for r in used)}})
    path = _card_path(cards_dir, media_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not any(f.get("error") for f in card.get("frames", [])) and not card.get("error"):
        path.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")   # never cache a failed read
    return card


def preprocessing_usage(cards_dir: Path, model: str) -> dict[str, Any]:
    """Model usage of the whole card set, summed from the cards themselves, so a re-run that only reads cached
    cards still reports what building them cost."""
    cards = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(cards_dir).glob("*.json"))
             if not p.name.startswith("_")]
    cards = [c for c in cards if c.get("card_version") == CARD_VERSION]
    usage = [c.get("llm_usage") or {} for c in cards]
    return {"provider": "Ollama (local)", "model": model, "media_files": len(cards),
            "calls": sum(u.get("calls", 0) for u in usage),
            "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
            "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage)}


# --- segment engagement ---------------------------------------------------------------

def segment_rates(ev: CaseEvidence, delivery_id: str) -> list[dict[str, Any]]:
    out = []
    for g in sorted((g for g in ev.segments if g.delivery_id == delivery_id), key=lambda g: g.segment_start_ms):
        clicks = g.cta_clicks or 0
        out.append({
            "segment_id": g.segment_report_id, "delivery_id": delivery_id,
            "start_ms": g.segment_start_ms, "end_ms": g.segment_end_ms,
            "window": window(g.segment_start_ms, g.segment_end_ms),
            "playbacks_at_start": g.playbacks_at_start, "playbacks_at_end": g.playbacks_at_end,
            "cta_clicks": clicks,
            "cta_per_100": round(clicks / g.playbacks_at_start * 100, 2) if g.playbacks_at_start else None,
        })
    return out


def _segment_delivery(ev: CaseEvidence, ad_id: str) -> str | None:
    with_segments = {g.delivery_id for g in ev.segments}
    candidates = [d for d in ev.deliveries.values() if d.ad_id == ad_id and d.delivery_id in with_segments]
    if not candidates:
        return None
    client_scopes = {s.scope_id for s in ev.scopes}
    candidates.sort(key=lambda d: (d.scope_id not in client_scopes, -(d.video_starts or 0), d.delivery_id))
    return candidates[0].delivery_id


def _persistent_text(card: dict[str, Any]) -> set[str]:
    """Text on (nearly) every frame is a brand bar or watermark, not what the shot shows."""
    frames = card.get("frames", [])
    if len(frames) < 3:
        return set()
    counts: dict[str, int] = {}
    for f in frames:
        for t in set(f.get("on_screen_text", [])):
            counts[t] = counts.get(t, 0) + 1
    return {t for t, n in counts.items() if n >= 0.8 * len(frames)}


def _card_text(card: dict[str, Any] | None, start_ms: int, end_ms: int) -> tuple[list[str], str]:
    if not card or card.get("kind") != "video":
        return [], ""
    persistent = _persistent_text(card)
    texts, desc = [], ""
    for f in card.get("frames", []):
        if f["window_start_ms"] < end_ms and f["window_end_ms"] > start_ms:
            for t in f.get("on_screen_text", []):
                if t not in texts and t not in persistent and not re.fullmatch(r"\[.*\]", t):  # skip [MUSIC] captions
                    texts.append(t)
            desc = desc or f.get("description", "")
    return texts, desc


def playback_window(ev: CaseEvidence, delivery_id: str) -> dict[str, Any] | None:
    """The portion of the original video a delivery actually served, from its measured segments."""
    segs = sorted((g for g in ev.segments if g.delivery_id == delivery_id), key=lambda g: g.segment_start_ms)
    if not segs:
        return None
    start, end = segs[0].segment_start_ms, max(g.segment_end_ms for g in segs)
    return {"delivery_id": delivery_id, "start_ms": start, "end_ms": end, "window": window(start, end),
            "segment_ids": [g.segment_report_id for g in segs],
            "playbacks_at_start": segs[0].playbacks_at_start, "playbacks_at_end": segs[-1].playbacks_at_end,
            "cta_clicks": sum(g.cta_clicks or 0 for g in segs)}


def playback_recommendation(ev: CaseEvidence, ad_id: str, card: dict[str, Any] | None,
                            change: str | None) -> dict[str, Any] | None:
    delivery_id = _segment_delivery(ev, ad_id)
    pw = playback_window(ev, delivery_id) if delivery_id else None
    if pw is None:
        return None
    texts, desc = _card_text(card, pw["start_ms"], pw["end_ms"])
    shown = "; ".join(f"“{t}”" for t in texts[:3])
    what = f" ({desc.rstrip('.')}{', on-screen ' + shown if shown else ''})" if desc or shown else ""
    return {"ad_variant_id": ad_id, "element": "served video window", "reference": pw["window"],
            "proposed_change": change or f"Keep serving the {pw['window']} portion{what}; change one element at a time from here.",
            "reason": (f"{delivery_id} served {pw['window']} of the original video{what}: {pw['playbacks_at_start']} playbacks "
                       f"at its start, {pw['playbacks_at_end']} at its end, {pw['cta_clicks']} CTA clicks across "
                       f"{len(pw['segment_ids'])} measured segments."),
            "source_id": pw["segment_ids"][0], "supporting_source_ids": pw["segment_ids"], "delivery_id": delivery_id}


def video_opening_recommendation(ev: CaseEvidence, ad_id: str, card: dict[str, Any] | None) -> dict[str, Any] | None:
    delivery_id = _segment_delivery(ev, ad_id)
    if delivery_id is None:
        return None
    rates = [r for r in segment_rates(ev, delivery_id) if r["cta_per_100"] is not None]
    opening = next((r for r in rates if r["start_ms"] == 0), None)
    later = [r for r in rates if r["start_ms"] > 0]
    if opening is None or not later:
        return None
    best = max(later, key=lambda r: (r["cta_per_100"], -r["start_ms"]))
    if best["cta_per_100"] <= opening["cta_per_100"]:
        return None
    texts, desc = _card_text(card, best["start_ms"], best["end_ms"])
    shown = "; ".join(f"“{t}”" for t in texts[:3])
    change = (f"Open on the {best['window']} shot ({desc.rstrip('.')}{', on-screen ' + shown if shown else ''})."
              if desc or shown else f"Move the {best['window']} shot to the opening of the video.")
    reason = (f"In {delivery_id}, {best['window']} drew {best['cta_clicks']} CTA clicks from "
              f"{best['playbacks_at_start']} playbacks at its start ({best['cta_per_100']} per 100), versus "
              f"{opening['cta_clicks']} from {opening['playbacks_at_start']} ({opening['cta_per_100']} per 100) in the "
              f"current opening ({opening['window']}). Segment engagement picks what to test; fund the edit only if "
              f"qualifying outcomes and the secondary limit confirm it.")
    return {"ad_variant_id": ad_id, "element": "video opening", "reference": best["window"],
            "proposed_change": change, "reason": reason, "source_id": best["segment_id"],
            "supporting_source_ids": [opening["segment_id"], best["segment_id"]], "delivery_id": delivery_id}


# --- recommendation dispatch -----------------------------------------------------------

_VIDEO_ASK = re.compile(r"opening|timestamp|segment|playback|\bshot\b|\bcut\b|video", re.I)
_COPY_ELEMENT = re.compile(r"copy|sentence|line|wording|message|caption|headline|instruction|cue|text", re.I)
_ORDINALS = {"first": 0, "second": 1, "third": 2, "last": -1}


def _sentences(text: str | None) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]


def _pick_sentence(copy: str | None, question: str, element: str) -> str | None:
    sentences = _sentences(copy)
    if not sentences:
        return None
    m = re.search(r"\b(first|second|third|last) sentence\b", f"{element} {question}", re.I)
    if m:
        idx = _ORDINALS[m.group(1).lower()]
        if -len(sentences) <= idx < len(sentences):
            return sentences[idx]
    words = {w for w in re.findall(r"[a-z]{4,}", f"{element} {question}".lower())}
    return max(sentences, key=lambda s: (len(words & set(re.findall(r"[a-z]{4,}", s.lower()))), -sentences.index(s)))


def creative_recommendation(ev: CaseEvidence, ad_id: str, element: str, change: str | None,
                            card: dict[str, Any] | None) -> dict[str, Any] | None:
    """One recommendation for the ad a proposed test would change, grounded in a record or the creative."""
    ad = ev.ads.get(ad_id)
    if ad is None:
        return None
    question = ev.request.question
    if _VIDEO_ASK.search(f"{question} {element}") and Path(ad.media_path or "").suffix.lower() in VIDEO_SUFFIXES:
        rec = video_opening_recommendation(ev, ad_id, card) or playback_recommendation(ev, ad_id, card, change)
        if rec:
            return rec
    if _COPY_ELEMENT.search(element):
        sentence = _pick_sentence(ad.ad_copy, question, element)
        if sentence:
            return {"ad_variant_id": ad_id, "element": element, "reference": sentence,
                    "proposed_change": change or f"Rewrite only this line so the {element} is explicit; keep the rest of the ad fixed.",
                    "reason": f"The live {ad_id} copy reads “{sentence}”.", "source_id": ad_id}
    if card and card.get("kind") == "image":
        detail = (card.get("visible_details") or [card.get("description")])[0]
        if detail:
            return {"ad_variant_id": ad_id, "element": element, "reference": detail,
                    "proposed_change": change or f"Make a variant that changes only the {element}; keep the rest of the image, copy and CTA.",
                    "reason": f"The {ad_id} image shows: {card.get('description') or detail}.", "source_id": ad_id}
    if re.search(r"\bcta\b|button", element, re.I) and ad.cta:
        return {"ad_variant_id": ad_id, "element": element, "reference": f"Button reads “{ad.cta}”",
                "proposed_change": change or f"Test one alternative button label against “{ad.cta}”; keep the rest of {ad_id} fixed.",
                "reason": f"The catalog lists the served {ad_id} CTA as “{ad.cta}”.", "source_id": ad_id}
    first = (_sentences(ad.ad_copy) or [None])[0]
    return {"ad_variant_id": ad_id, "element": element, "reference": first,
            "proposed_change": change or f"Change only the {element}; keep the rest of {ad_id} fixed.",
            "reason": (f"The served {ad_id} copy opens “{first}”; no measured segment or card isolates the {element}, "
                       "so the proposed test will." if first else
                       "No measured segment or readable creative detail isolates this element; the proposed test will."),
            "source_id": ad_id}
