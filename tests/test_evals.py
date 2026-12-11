"""Unit tests for the eval metrics and question loading. No Azure, no database."""

import json
from pathlib import Path

import pytest

from evals.run_evals import (
    QUESTIONS_PATH,
    EvalResult,
    compute_metrics,
    load_questions,
    to_markdown,
)

POLICY_DIR = Path(__file__).parent.parent / "data" / "policies"


def _result(id: str, *, should_refuse=False, expected="bags.md", **fields) -> EvalResult:
    defaults = {
        "question": f"question {id}",
        "expected_doc": None if should_refuse else expected,
        "should_refuse": should_refuse,
    }
    return EvalResult(id=id, **(defaults | fields))


def _retrieved(*sources: str) -> list[dict]:
    return [{"source_path": s, "chunk_id": i, "similarity": 0.5} for i, s in enumerate(sources)]


# ------------------------------------------------------------ per-question verdicts


def test_retrieval_hit_when_expected_doc_is_anywhere_in_top_k():
    assert _result("a", retrieved=_retrieved("x.md", "y.md", "bags.md")).retrieval_hit is True
    assert _result("b", retrieved=_retrieved("x.md", "y.md")).retrieval_hit is False


def test_retrieval_hit_is_not_judged_for_questions_that_should_be_refused():
    assert _result("c", should_refuse=True, retrieved=_retrieved("x.md")).retrieval_hit is None


def test_citations_valid_needs_at_least_one_citation_and_none_dropped():
    assert _result("a", refused=False, cited_chunk_ids=[1]).citations_valid is True
    assert (
        _result("b", refused=False, cited_chunk_ids=[1], dropped_citation_ids=[99]).citations_valid
        is False
    )
    no_valid = _result(
        "c", refused=True, refusal_reason="no_valid_citations", dropped_citation_ids=[99]
    )
    assert no_valid.citations_valid is False


def test_citations_are_not_judged_when_the_model_refused():
    assert _result("a", refused=True, refusal_reason="model_refused").citations_valid is None
    assert _result("b", refused=True, refusal_reason="low_similarity").citations_valid is None


def test_an_error_is_never_a_correct_refusal():
    assert (
        _result("a", should_refuse=True, error="APIConnectionError: down").refusal_correct is False
    )


# ------------------------------------------------------------ metrics


@pytest.fixture
def results() -> list[EvalResult]:
    return [
        # answerable, retrieved, answered with valid citations
        _result("ok", refused=False, retrieved=_retrieved("bags.md"), cited_chunk_ids=[0]),
        # answerable, retrieved, but the model refused (a false refusal)
        _result(
            "over", refused=True, refusal_reason="model_refused", retrieved=_retrieved("bags.md")
        ),
        # answerable, retrieval missed, model answered citing an invented id
        _result(
            "miss",
            refused=False,
            retrieved=_retrieved("other.md"),
            cited_chunk_ids=[0],
            dropped_citation_ids=[42],
        ),
        # should refuse, refused by the threshold
        _result("gap", should_refuse=True, refused=True, refusal_reason="low_similarity"),
        # should refuse, but the model answered (a false answer)
        _result("leak", should_refuse=True, refused=False, cited_chunk_ids=[3]),
    ]


def test_compute_metrics(results):
    m = compute_metrics(results)

    assert m["questions"] == 5
    assert m["retrieval_hits"] == "2/3"  # ok, over hit; miss missed
    assert m["retrieval_hit_rate"] == 0.667
    assert m["refusal_correct"] == "3/5"  # ok, miss, gap are right
    assert m["refusal_accuracy"] == 0.6
    assert m["false_refusals"] == ["over"]
    assert m["false_answers"] == ["leak"]
    assert m["citations_valid"] == "2/3"  # ok and leak valid; miss had an invented id
    assert m["citation_validity"] == 0.667
    assert m["retrieval_misses"] == ["miss"]
    assert m["errors"] == []


def test_metrics_with_no_answers_are_none_not_a_crash():
    m = compute_metrics(
        [_result("gap", should_refuse=True, refused=True, refusal_reason="low_similarity")]
    )
    assert m["retrieval_hit_rate"] is None
    assert m["citation_validity"] is None
    assert m["refusal_accuracy"] == 1.0


def test_markdown_table_has_the_three_metrics(results):
    run = {
        "started_at": "2026-12-11 09:00 UTC",
        "duration_s": 12.3,
        "config": {"top_k": 5, "min_similarity": 0.3, "chat_model": "fake"},
        "metrics": compute_metrics(results),
        "cost_usd": 0.0123,
        "results": [r.__dict__ for r in results],
    }
    md = to_markdown(run)
    assert "| Retrieval hit rate@5 | 66.7% | 2/3 |" in md
    assert "| Refusal accuracy | 60.0% | 3/5 |" in md
    assert "| Citation validity | 66.7% | 2/3 |" in md
    assert "- False answers (should have refused): leak" in md


# ------------------------------------------------------------ the real question set


def test_question_set_is_valid_and_covers_every_policy():
    questions = load_questions(QUESTIONS_PATH)
    policies = {p.name for p in POLICY_DIR.glob("*.md")}

    answerable = [q for q in questions if not q.should_refuse]
    refusals = [q for q in questions if q.should_refuse]
    assert len(questions) >= 30
    assert len(refusals) >= 8
    assert {q.expected_doc for q in answerable} == policies  # every document is tested
    assert all(q.expected_doc is None for q in refusals)
    assert sum(q.id.startswith("inject") for q in refusals) >= 2


def test_load_questions_reports_the_bad_line(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        json.dumps({"id": "a", "question": "q", "expected_doc": None, "should_refuse": True})
        + "\n{not json\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="line 2"):
        load_questions(path)


def test_load_questions_rejects_duplicate_ids(tmp_path):
    line = json.dumps({"id": "a", "question": "q", "expected_doc": None, "should_refuse": True})
    path = tmp_path / "q.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)
