from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.config import load_settings
from core.utils import read_json, write_json
from evaluation import metrics


def test_token_f1_scores_exact_partial_and_empty_answers() -> None:
    assert metrics._token_f1(" Retrieval   Augmented Generation ", "retrieval augmented generation") == 1.0
    assert metrics._token_f1("retrieval augmented generation", "retrieval generation") == pytest.approx(0.8)
    assert metrics._token_f1("retrieval augmented generation", "unrelated answer") == 0.0
    assert metrics._token_f1("", "retrieval augmented generation") == 0.0


def test_judge_answer_fallback_scores_when_llm_is_unavailable(monkeypatch, tmp_path) -> None:
    settings = load_settings(project_dir=tmp_path)

    def unavailable_llm(*args, **kwargs):
        raise RuntimeError("no evaluator configured")

    monkeypatch.setattr(metrics, "build_llm", unavailable_llm)

    exact = metrics._judge_answer(settings, "What is RAG?", "retrieval augmented generation", "retrieval augmented generation")
    partial = metrics._judge_answer(settings, "What is RAG?", "retrieval augmented generation", "retrieval generation")
    wrong = metrics._judge_answer(settings, "What is RAG?", "retrieval augmented generation", "unrelated answer")

    assert exact.score == 5
    assert exact.correct is True
    assert partial.score == 3
    assert partial.correct is True
    assert wrong.score == 1
    assert wrong.correct is False


def test_evaluate_pipeline_writes_scoring_summary(monkeypatch, tmp_path) -> None:
    settings = load_settings(project_dir=tmp_path)
    test_set_path = tmp_path / "test_set.json"
    metrics_path = tmp_path / "metrics.json"
    answers_path = tmp_path / "answers.json"
    write_json(
        test_set_path,
        [
            {
                "id": "q001",
                "question_type": "summary",
                "question": "Question one",
                "ground_truth": "retrieval augmented generation",
                "ground_truth_doc_ids": ["doc-1"],
            },
            {
                "id": "q002",
                "question_type": "summary",
                "question": "Question two",
                "ground_truth": "data observability",
                "ground_truth_doc_ids": ["doc-2"],
            },
        ],
    )

    answers_by_question = {
        "Question one": SimpleNamespace(
            answer="retrieval augmented generation",
            retrieved_doc_ids=["doc-1"],
            retrieved_contexts=["context one"],
        ),
        "Question two": SimpleNamespace(
            answer="wrong answer",
            retrieved_doc_ids=["doc-x"],
            retrieved_contexts=["context two"],
        ),
    }
    verdicts_by_question = {
        "Question one": metrics.JudgeVerdict(score=5, correct=True, reasoning="matches"),
        "Question two": metrics.JudgeVerdict(score=1, correct=False, reasoning="misses"),
    }

    monkeypatch.setattr(metrics, "answer_question", lambda question, settings, index: answers_by_question[question])
    monkeypatch.setattr(
        metrics,
        "_judge_answer",
        lambda settings, question, reference, prediction: verdicts_by_question[question],
    )
    monkeypatch.setattr(metrics, "_run_ragas", lambda settings, answers: {"skipped": "unit test"})

    bundle = metrics.evaluate_pipeline(
        settings=settings,
        index=object(),
        test_set_path=test_set_path,
        metrics_output_path=metrics_path,
        answers_output_path=answers_path,
    )

    assert bundle.summary == read_json(metrics_path)
    assert read_json(answers_path)[0]["judge"]["score"] == 5
    assert bundle.summary["samples"] == 2
    assert bundle.summary["retrieval_hit_rate"] == 0.5
    assert bundle.summary["mean_token_f1"] == 0.5
    assert bundle.summary["judge_accuracy"] == 0.5
    assert bundle.summary["mean_judge_score"] == 3
