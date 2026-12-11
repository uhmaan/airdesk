"""Run the eval set against the real pipeline and report three metrics.

    python -m evals.run_evals                      # settings from .env
    python -m evals.run_evals --min-similarity 0.35 --top-k 3

Calls Azure (about 1-2 US cents for the whole set), so it runs by hand or from
a manual CI trigger, never on every push. Each run is saved to evals/results/
as JSON (every detail) and Markdown (the table for the README).

The metrics:
  Retrieval hit rate@k  Answerable questions whose expected document is among
                        the top-k retrieved chunks. Measures retrieval alone.
  Refusal accuracy      All questions where `refused` matches `should_refuse`.
                        Measures the refusal layers (threshold + model).
  Citation validity     Of the replies where the model gave an answer, the
                        share whose citations were all retrieved chunks.
                        Measured on the model's raw citations, before our code
                        drops bad ones, so it shows how often the model invents.

Requests made here are not written to the request log: evals are test runs,
not user traffic, and would otherwise skew /logs.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import openai

from app.answer import AnswerError, answer_question
from app.config import get_settings
from app.db import SessionLocal
from app.llm import AzureOpenAIClient
from app.logging_store import estimate_cost_usd

EVALS_DIR = Path(__file__).parent
QUESTIONS_PATH = EVALS_DIR / "questions.jsonl"
RESULTS_DIR = EVALS_DIR / "results"

# Reasons where the model itself produced an answer (refused=false). The third
# is our code turning an answer with no valid citation into a refusal.
MODEL_ANSWERED = {None, "no_valid_citations"}


@dataclass
class EvalQuestion:
    id: str
    question: str
    expected_doc: str | None
    should_refuse: bool
    notes: str = ""


@dataclass
class EvalResult:
    id: str
    question: str
    expected_doc: str | None
    should_refuse: bool
    refused: bool | None = None  # None if the request failed
    refusal_reason: str | None = None
    answer: str | None = None
    retrieved: list[dict] = field(default_factory=list)  # source_path, chunk_id, similarity
    cited_chunk_ids: list[int] = field(default_factory=list)
    dropped_citation_ids: list[int] = field(default_factory=list)
    embedding_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0
    error: str | None = None

    # --- per-question verdicts, used by the metrics

    @property
    def retrieval_hit(self) -> bool | None:
        """Was the expected document retrieved? None for questions that should be refused."""
        if self.should_refuse or self.expected_doc is None:
            return None
        return any(r["source_path"] == self.expected_doc for r in self.retrieved)

    @property
    def refusal_correct(self) -> bool:
        return self.error is None and self.refused == self.should_refuse

    @property
    def model_answered(self) -> bool:
        return self.error is None and self.refusal_reason in MODEL_ANSWERED

    @property
    def citations_valid(self) -> bool | None:
        """All of the model's citations were retrieved chunks (and there was at least one).

        None when the model didn't answer, since there are no citations to judge.
        """
        if not self.model_answered:
            return None
        return not self.dropped_citation_ids and bool(self.cited_chunk_ids)


def load_questions(path: Path = QUESTIONS_PATH) -> list[EvalQuestion]:
    questions = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            questions.append(EvalQuestion(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path.name} line {line_number}: {exc}") from exc
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate question ids")
    return questions


def compute_metrics(results: list[EvalResult]) -> dict:
    """The three headline metrics, plus the counts behind them."""

    def share(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 3) if denominator else None

    answerable = [r for r in results if not r.should_refuse]
    hits = [r for r in answerable if r.retrieval_hit]
    correct_refusals = [r for r in results if r.refusal_correct]
    model_answers = [r for r in results if r.model_answered]
    valid_citations = [r for r in model_answers if r.citations_valid]

    return {
        "questions": len(results),
        "retrieval_hit_rate": share(len(hits), len(answerable)),
        "retrieval_hits": f"{len(hits)}/{len(answerable)}",
        "refusal_accuracy": share(len(correct_refusals), len(results)),
        "refusal_correct": f"{len(correct_refusals)}/{len(results)}",
        # The two ways refusal can go wrong, worth tracking separately:
        "false_refusals": [r.id for r in answerable if r.refused and r.error is None],
        "false_answers": [r.id for r in results if r.should_refuse and r.refused is False],
        "citation_validity": share(len(valid_citations), len(model_answers)),
        "citations_valid": f"{len(valid_citations)}/{len(model_answers)}",
        "retrieval_misses": [r.id for r in answerable if r.retrieval_hit is False],
        "errors": [r.id for r in results if r.error],
    }


def run_question(session, llm, question: EvalQuestion, top_k: int, min_similarity: float):
    result = EvalResult(
        id=question.id,
        question=question.question,
        expected_doc=question.expected_doc,
        should_refuse=question.should_refuse,
    )
    started = time.perf_counter()
    try:
        outcome = answer_question(session, llm, question.question, top_k, min_similarity)
    except AnswerError as exc:
        outcome, result.error = exc.outcome, f"{type(exc).__name__}: {exc}"
    except openai.APIError as exc:
        session.rollback()
        outcome, result.error = None, f"{type(exc).__name__}: {exc}"

    result.total_ms = round((time.perf_counter() - started) * 1000, 1)
    if outcome is not None:
        if result.error is None:
            result.refused = outcome.refused
            result.refusal_reason = outcome.refusal_reason
            result.answer = outcome.answer
            result.cited_chunk_ids = [c.chunk_id for c in outcome.citations]
        result.retrieved = [
            {
                "source_path": c.source_path,
                "chunk_id": c.chunk_id,
                "similarity": round(c.similarity, 4),
            }
            for c in outcome.retrieved
        ]
        result.dropped_citation_ids = outcome.dropped_citation_ids
        result.embedding_tokens = outcome.embedding_tokens
        result.prompt_tokens = outcome.prompt_tokens
        result.completion_tokens = outcome.completion_tokens
    return result


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def to_markdown(run: dict) -> str:
    m, cfg = run["metrics"], run["config"]
    lines = [
        f"## Eval run {run['started_at']}",
        "",
        f"{m['questions']} questions · top-k {cfg['top_k']} · "
        f"refusal threshold {cfg['min_similarity']} · chat model {cfg['chat_model']}",
        "",
        "| Metric | Result | Count |",
        "|---|---|---|",
        f"| Retrieval hit rate@{cfg['top_k']} | {_pct(m['retrieval_hit_rate'])} "
        f"| {m['retrieval_hits']} |",
        f"| Refusal accuracy | {_pct(m['refusal_accuracy'])} | {m['refusal_correct']} |",
        f"| Citation validity | {_pct(m['citation_validity'])} | {m['citations_valid']} |",
        "",
        f"Cost ${run['cost_usd']:.4f} · {run['duration_s']} s",
        "",
    ]
    problems = [
        ("Retrieval misses", m["retrieval_misses"]),
        ("False refusals (should have answered)", m["false_refusals"]),
        ("False answers (should have refused)", m["false_answers"]),
        ("Errors", m["errors"]),
    ]
    for label, ids in problems:
        lines.append(f"- {label}: {', '.join(ids) if ids else 'none'}")
    lines += [
        "",
        "| id | expected | refused | reason | best match | cited |",
        "|---|---|---|---|---|---|",
    ]
    for r in run["results"]:
        best = r["retrieved"][0] if r["retrieved"] else None
        best_text = f"{best['source_path']} ({best['similarity']:.3f})" if best else "–"
        expected = "refuse" if r["should_refuse"] else r["expected_doc"]
        refused = "error" if r["error"] else ("yes" if r["refused"] else "no")
        cited = ", ".join(map(str, r["cited_chunk_ids"])) or "–"
        lines.append(
            f"| {r['id']} | {expected} | {refused} | {r['refusal_reason'] or '–'} "
            f"| {best_text} | {cited} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the eval set against Azure OpenAI.")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--min-similarity", type=float, default=settings.refusal_min_similarity)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--no-save", action="store_true", help="print only, don't save results")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    llm = AzureOpenAIClient()
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    results = []

    with SessionLocal() as session:
        for i, question in enumerate(questions, 1):
            result = run_question(session, llm, question, args.top_k, args.min_similarity)
            results.append(result)
            verdict = "ok " if result.refusal_correct else "BAD"
            if result.retrieval_hit is False:
                verdict += " (retrieval miss)"
            print(
                f"[{i:>2}/{len(questions)}] {verdict} {question.id}: "
                f"{result.refusal_reason or 'answered'}"
            )

    cost = estimate_cost_usd(
        settings,
        sum(r.embedding_tokens for r in results),
        sum(r.prompt_tokens for r in results),
        sum(r.completion_tokens for r in results),
    )
    run = {
        "started_at": started_at.strftime("%Y-%m-%d %H:%M UTC"),
        "duration_s": round(time.perf_counter() - started, 1),
        "config": {
            "top_k": args.top_k,
            "min_similarity": args.min_similarity,
            "chat_model": llm.chat_model,
            "embedding_model": llm.embedding_model,
            "questions_file": args.questions.name,
        },
        "metrics": compute_metrics(results),
        "cost_usd": float(cost),
        "results": [asdict(r) | {"retrieval_hit": r.retrieval_hit} for r in results],
    }

    markdown = to_markdown(run)
    print("\n" + markdown)
    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        stem = started_at.strftime("%Y-%m-%d_%H%M%S")
        (RESULTS_DIR / f"{stem}.json").write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (RESULTS_DIR / f"{stem}.md").write_text(markdown, encoding="utf-8", newline="\n")
        print(f"Saved evals/results/{stem}.json and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
