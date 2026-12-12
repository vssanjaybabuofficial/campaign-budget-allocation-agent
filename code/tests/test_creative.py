"""T6: creative cards (ffmpeg + vision LLM, cached) and segment-based creative recommendations."""
import csv
import re
import json

import pytest

from agent.creative import (
    build_card, extract_frames, fmt_ts, load_card, segment_rates, video_opening_recommendation,
)
from agent.data import Dataset, load_requests
from agent.llm import LLMClient
from agent.pipeline import plan_case
from agent.schema import to_row
from agent.tools import gather_evidence
from evaluation.verdicts import evaluate_row
from tests.test_llm import FakeTransport

VIDEO = "media/starbucks/scheduled-pickup-1094349916323568.mp4"
IMAGE = "media/dunkin/app-linked-breakfast-bundle-preview-3066598337020872.jpg"


def _ev(root, case_id):
    req = next(r for r in load_requests(root / "sample_marketing_requests.csv") if r.case_id == case_id)
    return gather_evidence(Dataset(root), req)


class FrameLLM(FakeTransport):
    """Fake vision model: answers per frame, putting the selector on screen from 4 s on."""

    def __call__(self, payload):
        self.calls.append(payload)
        prompt = payload["messages"][1]["content"]
        text = ["Pickup time: 8:15 AM"] if "at 00:04" in prompt or "at 00:05" in prompt or "at 00:06" in prompt else ["Order ahead in the app"]
        body = {"on_screen_text": text, "subjects": ["hand", "phone"], "description": f"frame ({text[0]})"}
        return {"message": {"content": json.dumps(body)}, "prompt_eval_count": 270, "eval_count": 40}


# --- formatting and segment math -----------------------------------------------------

@pytest.mark.parametrize("ms,expected", [(0, "00:00"), (3000, "00:03"), (7800, "00:07.8"), (10005, "00:10.005"),
                                         (65000, "01:05")])
def test_timestamp_format_matches_the_worked_samples(ms, expected):
    assert fmt_ts(ms) == expected


def test_segment_rates_for_case34(dataset_root):
    rates = {r["segment_id"]: r for r in segment_rates(_ev(dataset_root, "case_34"), "delivery_520")}
    assert rates["video-segment_443"]["cta_per_100"] == 0.71       # 7 / 980 in the opening
    assert rates["video-segment_473"]["cta_per_100"] == 5.28       # 29 / 549 at the pickup selector
    assert rates["video-segment_473"]["window"] == "00:04–00:07.8"


# --- recommendations from segments ---------------------------------------------------

def test_case34_recommends_opening_on_the_strongest_later_window(dataset_root):
    rec = video_opening_recommendation(_ev(dataset_root, "case_34"), "ad_13", card=None)
    assert (rec["reference"], rec["source_id"], rec["ad_variant_id"]) == ("00:04–00:07.8", "video-segment_473", "ad_13")
    for token in ["29", "549", "5.28", "0.71", "00:00–00:03"]:
        assert token in rec["reason"], token


def test_case01_recommends_the_order_ahead_window(dataset_root):
    rec = video_opening_recommendation(_ev(dataset_root, "case_01"), "ad_13", card=None)
    assert (rec["reference"], rec["source_id"]) == ("00:03–00:04", "video-segment_02")


def test_no_recommendation_without_segment_data(dataset_root):
    assert video_opening_recommendation(_ev(dataset_root, "case_02"), "ad_04", card=None) is None


# --- frames and cards ----------------------------------------------------------------

def test_frames_are_sampled_once_per_second(dataset_root, tmp_path):
    frames = extract_frames(dataset_root / VIDEO, tmp_path)
    assert [t for t, _ in frames][:3] == [500, 1500, 2500] and len(frames) == 11   # 10.005 s
    assert all(p.exists() and p.stat().st_size > 0 for _, p in frames)


def test_video_card_records_on_screen_text_per_window_and_is_cached(dataset_root, tmp_path):
    t = FrameLLM()
    client = LLMClient(cache_dir=tmp_path / "llm", transport=t)
    card = build_card(dataset_root, VIDEO, client, tmp_path / "cards")
    assert card["kind"] == "video" and card["duration_ms"] == 10005
    by_window = {f["window"]: f for f in card["frames"]}
    assert by_window["00:04–00:05"]["on_screen_text"] == ["Pickup time: 8:15 AM"]
    calls = len(t.calls)
    assert build_card(dataset_root, VIDEO, client, tmp_path / "cards") == card and len(t.calls) == calls
    assert load_card(tmp_path / "cards", VIDEO) == card


def test_image_card(dataset_root, tmp_path):
    t = FakeTransport(json.dumps({"on_screen_text": ["FREE DELIVERY"], "subjects": ["sandwich"],
                                  "visible_details": ["bundle price shown"], "description": "breakfast bundle"}))
    card = build_card(dataset_root, IMAGE, LLMClient(cache_dir=tmp_path / "llm", transport=t), tmp_path / "cards")
    assert card["kind"] == "image" and card["on_screen_text"] == ["FREE DELIVERY"]
    assert "images" in t.calls[0]["messages"][1]


def test_card_text_names_what_the_recommended_window_shows(dataset_root, tmp_path):
    card = build_card(dataset_root, VIDEO, LLMClient(cache_dir=tmp_path / "llm", transport=FrameLLM()), tmp_path / "cards")
    rec = video_opening_recommendation(_ev(dataset_root, "case_34"), "ad_13", card=card)
    assert "Pickup time" in rec["proposed_change"]


def test_missing_card_is_none(tmp_path):
    assert load_card(tmp_path, VIDEO) is None


# --- in the plan, and in the evaluator -----------------------------------------------

@pytest.mark.parametrize("case_id,reference", [("case_01", "00:03–00:04"), ("case_34", "00:04–00:07.8")])
def test_plan_cites_the_timestamp_and_its_segment(dataset_root, case_id, reference):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == case_id)
    plan = plan_case(Dataset(dataset_root), req)
    (rec,) = [r for r in plan.creative_recommendations if r.get("reference") == reference]
    assert rec["source_id"] in {e.source_id for e in plan.evidence_refs}


def _req_row(root, case_id):
    with open(root / "sample_marketing_requests.csv", newline="", encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)


@pytest.mark.parametrize("case_id", ["case_01", "case_34"])
def test_timestamp_coverage_is_satisfied(dataset_root, case_id):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == case_id)
    v = evaluate_row(dataset_root, _req_row(dataset_root, case_id), to_row(plan_case(Dataset(dataset_root), req)))
    assert "MISSING_TIMESTAMP" not in {f.code for f in v.findings}


def test_timestamp_beyond_the_video_fails(dataset_root):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_34")
    row = to_row(plan_case(Dataset(dataset_root), req))
    recs = json.loads(row["creative_recommendations_json"])
    recs[0]["reference"] = "00:42–00:45"
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_34"), {**row, "creative_recommendations_json": json.dumps(recs)})
    assert "TIMESTAMP_OUT_OF_RANGE" in {f.code for f in v.findings} and v.verdict == "FAIL"


def test_segment_window_that_does_not_match_its_cited_segment_fails(dataset_root):
    req = next(r for r in load_requests(dataset_root / "sample_marketing_requests.csv") if r.case_id == "case_34")
    row = to_row(plan_case(Dataset(dataset_root), req))
    recs = json.loads(row["creative_recommendations_json"])
    recs[0]["reference"] = "00:01–00:02"          # inside the video, but not what video-segment_473 measured
    v = evaluate_row(dataset_root, _req_row(dataset_root, "case_34"), {**row, "creative_recommendations_json": json.dumps(recs)})
    assert "TIMESTAMP_SEGMENT_MISMATCH" in {f.code for f in v.findings}


# --- playback windows: the same original video, different portions served ----------------

def _full_req_row(root, case_id):
    with open(root / "marketing_requests.csv", newline="", encoding="utf-8") as fh:
        return next(r for r in csv.DictReader(fh) if r["case_id"] == case_id)


def _full_plan(root, case_id):
    req = next(r for r in load_requests(root / "marketing_requests.csv") if r.case_id == case_id)
    return plan_case(Dataset(root), req)


def test_completed_test_reports_which_portion_each_arm_played(dataset_root):
    (c,) = [c for c in _full_plan(dataset_root, "case_127").comparisons if c["status"] == "analyzed"]
    assert "playback window (00:01.7–00:05.4 vs 00:07.2–00:11.6)" in c["varied"]
    assert c["isolates_single_element"] is False          # the CTA label differed too


def test_recommendation_cites_the_window_the_funded_ad_played(dataset_root):
    plan = _full_plan(dataset_root, "case_127")
    (rec,) = plan.creative_recommendations
    assert (rec["ad_variant_id"], rec["reference"]) == ("ad_197", "00:07.2–00:11.6")
    assert rec["source_id"].startswith("video-segment_")
    v = evaluate_row(dataset_root, _full_req_row(dataset_root, "case_127"), to_row(plan))
    assert not {"TIMESTAMP_OUT_OF_RANGE", "TIMESTAMP_SEGMENT_MISMATCH", "MISSING_TIMESTAMP"} & {f.code for f in v.findings}


def test_brand_bar_on_every_frame_is_not_quoted(dataset_root, tmp_path):
    class BrandBar(FrameLLM):
        def __call__(self, payload):
            resp = super().__call__(payload)
            body = json.loads(resp["message"]["content"])
            body["on_screen_text"] = ["ACME REWARDS"] + body["on_screen_text"]
            resp["message"]["content"] = json.dumps(body)
            return resp
    card = build_card(dataset_root, VIDEO, LLMClient(cache_dir=tmp_path / "llm", transport=BrandBar()), tmp_path / "cards")
    rec = video_opening_recommendation(_ev(dataset_root, "case_34"), "ad_13", card=card)
    assert "ACME REWARDS" not in rec["proposed_change"] and "Pickup time" in rec["proposed_change"]


def test_image_detail_satisfies_a_timestamp_or_detail_ask():
    from evaluation.coverage import check_coverage
    q = "Decide what can go live today and cite the specific timestamp, image detail, or line of copy."
    cells = {"creative_recommendations_json": [{"reference": "The render shows the iPhone 15 in blue."}],
             "comparisons_json": []}
    _, warns = check_coverage(q, cells, "rationale", set())
    assert "MISSING_TIMESTAMP" not in {c for c, _ in warns}


def test_cta_edit_quotes_the_served_button(dataset_root):
    from agent.creative import creative_recommendation
    rec = creative_recommendation(_ev(dataset_root, "case_02"), "ad_05", "CTA label", None, card=None)
    assert rec["element"] == "CTA label" and rec["reference"].startswith("Button reads “")


def test_kept_cta_is_not_the_edit_even_when_the_question_cites_copy(dataset_root):
    (rec,) = _full_plan(dataset_root, "case_388").creative_recommendations   # "Keep ... CTA fixed"
    assert rec["element"] != "CTA label"


def test_text_only_ad_quotes_its_copy_instead_of_nothing(dataset_root):
    from agent.creative import creative_recommendation
    rec = creative_recommendation(_ev(dataset_root, "case_01"), "ad_12", "opening scene", None, card=None)
    assert rec["reference"] == "On a tight break?" and rec["source_id"] == "ad_12"   # ad_12 has no media


def test_opening_test_goes_on_the_clip_with_segment_data_even_if_unfunded(dataset_root):
    plan = _full_plan(dataset_root, "case_236")      # funded ad_12 is text-only; the clip is ad_13
    (rec,) = plan.creative_recommendations
    assert rec["ad_variant_id"] == "ad_13" and rec["source_id"].startswith("video-segment_")
    assert re.search(r"\d{2}:\d{2}", rec["reference"])


# --- carousel ads: several media files in one media_path ---------------------------------------

from agent.creative import ad_card, build_all, media_files, media_to_describe


def test_media_files_splits_a_carousel():
    assert media_files("media/a/1.jpg\nmedia/a/2.jpg\n") == ["media/a/1.jpg", "media/a/2.jpg"]
    assert media_files("") == [] and media_files("media/v.mp4") == ["media/v.mp4"]


def test_every_individual_file_is_described_once(dataset_root):
    files = media_to_describe(Dataset(dataset_root))
    assert len(files) == len(set(files)) == 88 and not any("\n" in f for f in files)


def test_one_failing_item_does_not_stop_the_build():
    seen = []

    def builder(path):
        seen.append(path)
        if path == "bad.jpg":
            raise FileNotFoundError(path)
        return {"kind": "image"}

    ok, errors = build_all(["a.jpg", "bad.jpg", "c.jpg"], builder)
    assert seen == ["a.jpg", "bad.jpg", "c.jpg"] and ok == 2 and list(errors) == ["bad.jpg"]


def test_carousel_card_merges_its_images(tmp_path):
    from agent.creative import CARD_VERSION, _card_path
    for i, detail in enumerate(["one Da Hong Pao oolong cup", "matcha cup"], start=1):
        p = _card_path(tmp_path, f"media/x/{i}.jpg")
        p.write_text(json.dumps({"media_path": f"media/x/{i}.jpg", "kind": "image", "visible_details": [detail],
                                 "on_screen_text": [], "description": f"image {i}", "card_version": CARD_VERSION}))
    card = ad_card(tmp_path, "media/x/1.jpg\nmedia/x/2.jpg")
    assert card["kind"] == "image" and card["visible_details"] == ["image 1: one Da Hong Pao oolong cup",
                                                                    "image 2: matcha cup"]
    assert ad_card(tmp_path, "media/x/1.jpg")["visible_details"] == ["one Da Hong Pao oolong cup"]


class RejectsOriginalImage:
    """Ollama answers HTTP 400 for some progressive JPEGs; a re-encoded copy is accepted."""
    def __init__(self, original_b64):
        self.calls, self.original = [], original_b64

    def __call__(self, payload):
        self.calls.append(payload)
        if payload["messages"][1]["images"][0] == self.original:
            raise RuntimeError("HTTP Error 400: Bad Request")
        return {"message": {"content": json.dumps({"on_screen_text": ["OK"], "subjects": [], "visible_details": [],
                                                   "description": "re-encoded"})},
                "prompt_eval_count": 10, "eval_count": 5}


def test_image_rejected_by_the_model_is_re_encoded_and_retried(dataset_root, tmp_path):
    import base64
    t = RejectsOriginalImage(base64.b64encode((dataset_root / IMAGE).read_bytes()).decode("ascii"))
    card = build_card(dataset_root, IMAGE, LLMClient(cache_dir=tmp_path / "llm", transport=t), tmp_path / "cards")
    assert len(t.calls) == 2 and not card.get("error")
    assert card["on_screen_text"] == ["OK"] and load_card(tmp_path / "cards", IMAGE) == card


def test_card_records_its_model_usage_even_when_the_llm_answer_was_cached(dataset_root, tmp_path):
    t = FakeTransport(json.dumps({"on_screen_text": [], "subjects": [], "visible_details": [], "description": "x"}),
                      prompt_tokens=300, completion_tokens=20)
    client = LLMClient(cache_dir=tmp_path / "llm", transport=t)
    first = build_card(dataset_root, IMAGE, client, tmp_path / "cards_a")
    again = build_card(dataset_root, IMAGE, client, tmp_path / "cards_b")   # LLM cache hit, new card dir
    assert first["llm_usage"] == again["llm_usage"] == {"calls": 1, "prompt_tokens": 300, "completion_tokens": 20}


def test_preprocessing_usage_sums_every_card_not_just_this_run(dataset_root, tmp_path):
    from agent.creative import preprocessing_usage
    t = FakeTransport(json.dumps({"on_screen_text": [], "subjects": [], "visible_details": [], "description": "x"}),
                      prompt_tokens=300, completion_tokens=20)
    client = LLMClient(cache_dir=tmp_path / "llm", transport=t)
    build_card(dataset_root, IMAGE, client, tmp_path / "cards")
    build_card(dataset_root, IMAGE, client, tmp_path / "cards")   # card cache hit: no new calls
    u = preprocessing_usage(tmp_path / "cards", model="gemma4:latest")
    assert (u["media_files"], u["calls"], u["prompt_tokens"], u["completion_tokens"]) == (1, 1, 300, 20)
