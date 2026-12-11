from types import SimpleNamespace
from typing import Any

import pytest

from sec_rag import evaluate


class FakeClient:
    def __init__(self, verdicts: list[str]) -> None:
        self._verdicts = iter(verdicts)
        self.last_kwargs: dict[str, Any] = {}
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.last_kwargs = kwargs
        return SimpleNamespace(content=[SimpleNamespace(text=next(self._verdicts))])


def test_judge_returns_verdict_text_and_sends_rubric_as_system() -> None:
    client = FakeClient(["PASS: matches"])
    out = evaluate.judge_the_eval("391 billion", "$391B", "revenue?", client, "RUBRIC")
    assert out == "PASS: matches"
    assert client.last_kwargs["system"] == "RUBRIC"
    prompt = client.last_kwargs["messages"][0]["content"]
    assert "391 billion" in prompt and "$391B" in prompt and "revenue?" in prompt


def test_run_eval_scores_pass_and_fail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(evaluate, "answer_question", lambda q, *a, **k: f"answer to {q}")
    client = FakeClient(["PASS", "FAIL: wrong number"])
    items = [
        {"question": "q1", "expected": "e1"},
        {"question": "q2", "expected": "e2"},
    ]

    scored = evaluate.run_eval(items, None, None, [], None, client, "rules", "judge")

    assert [s["passed"] for s in scored] == [True, False]
    assert "Score: 1/2" in capsys.readouterr().out


def test_run_agent_eval_reports_tools_and_tokens(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rag = SimpleNamespace(
        client=FakeClient(["PASS"]),
        run_agent=lambda q: (
            "42",
            [{"tool": "search_filings"}, {"tool": "calculator"}],
            {"input_tokens": 100, "output_tokens": 20},
        ),
    )
    items = [{"question": "q", "expected_answer": "42", "expected_steps": 2}]

    results = evaluate.run_agent_eval(items, rag, "judge")

    assert results[0]["tools_used"] == ["search_filings", "calculator"]
    assert results[0]["tokens"] == 120
    assert "Agent eval: 1/1 passed" in capsys.readouterr().out
