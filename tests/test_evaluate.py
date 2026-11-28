from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals import evaluate  # noqa: E402
from evals.evaluate import CASES, Case, Result, build_report, judge  # noqa: E402
from study_agent.agent import service  # noqa: E402
from study_agent.agent.service import Answer  # noqa: E402
from study_agent.config import Settings  # noqa: E402
from study_agent.llm import LLMClient, LLMResult, ToolCall  # noqa: E402
from study_agent.memory.store import MemoryStore  # noqa: E402
from study_agent.tools import builtin  # noqa: E402

CASE_BY_ID = {c.cid: c for c in CASES}


def _answer(text: str, tools: list[str] | None = None) -> Answer:
    return Answer(text=text, tools_used=tools or [])


def test_number_question_rejects_partially_right_answer() -> None:
    case = CASE_BY_ID["f3"]
    wrong = _answer("换成中文模型后 recall@3 从 9/11 变成 0/11。[[RAG 端到端评测#对比]]")
    verdict, reason = judge(case, wrong)
    assert verdict == "fail"
    assert "2/11" in reason


def test_number_question_accepts_complete_answer() -> None:
    case = CASE_BY_ID["f3"]
    good = _answer("英文模型 recall@3 = 2/11，换中文后 9/11。[[RAG 端到端评测#对比]]")
    assert judge(case, good)[0] == "pass"


def test_two_number_question_requires_both() -> None:
    case = CASE_BY_ID["f7"]
    assert judge(case, _answer("降到 71 行。[[LangGraph 对照笔记#代码量]]"))[0] == "fail"
    assert judge(case, _answer("482 行降到 71 行。[[LangGraph 对照笔记#代码量]]"))[0] == "pass"


@pytest.mark.parametrize(("cid", "text"), [
    ("f3", "换成中文模型后 recall@3 从 9/11 变到 2/11。[[面试金句]]"),
    ("f3", "中文模型 recall@3 为 2/11，英文模型为 9/11。[[面试金句]]"),
    ("f3", "两个数是 2/11 和 9/11。[[面试金句]]"),
    ("f7", "71 行增至 482 行。[[LangGraph]]"),
])
def test_number_question_rejects_values_without_the_right_relationship(cid, text) -> None:
    assert judge(CASE_BY_ID[cid], _answer(text))[0] == "fail"


def test_number_question_accepts_correct_labels_in_reverse_order() -> None:
    good = _answer("中文模型是 **9/11**，原英文模型是 **2/11**。[[面试金句]]")
    assert judge(CASE_BY_ID["f3"], good)[0] == "pass"
    changed = _answer("换成中文 embedding 后，从 2/11 变成 9/11。[[面试金句]]")
    assert judge(CASE_BY_ID["f3"], changed)[0] == "pass"


def test_citation_must_point_to_the_right_note() -> None:
    case = CASE_BY_ID["f6"]
    wrong_cite = _answer("镜像 1.98GB。[[RAG 两阶段检索#成本]]")
    verdict, reason = judge(case, wrong_cite)
    assert verdict == "fail"
    assert "引用" in reason
    assert judge(case, _answer("镜像 1.98GB。[[Docker 容器化#镜像大小]]"))[0] == "pass"


def test_time_question_without_sql_tool_fails() -> None:
    case = CASE_BY_ID["t6"]
    guessed = _answer("你大概是 11-14 学的 Postgres。")
    verdict, reason = judge(case, guessed)
    assert verdict == "fail"
    assert "list_progress" in reason


def test_time_question_without_specific_date_fails() -> None:
    case = CASE_BY_ID["t6"]
    vague = _answer("你十一月学过 Postgres。", tools=["list_progress"])
    assert judge(case, vague)[0] == "fail"


def test_time_question_passes_with_tool_and_date() -> None:
    case = CASE_BY_ID["t6"]
    good = _answer("2026-11-14 学了 Postgres 持久化。", tools=["list_progress"])
    assert judge(case, good)[0] == "pass"


def test_recent_days_requires_the_exact_count() -> None:
    case = CASE_BY_ID["t8"]
    assert judge(case, _answer("一共学了 13 天。", ["list_progress"]))[0] == "fail"
    assert judge(case, _answer("一共学了 3 天。", ["list_progress"]))[0] == "pass"


async def test_eval_uses_fixed_date_and_fresh_database(tmp_path, embedder, monkeypatch) -> None:
    from study_agent.retrieval.indexer import NoteIndexer
    from study_agent.retrieval.store import VectorStore

    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "note.md").write_text("# Note\n\nrerank", encoding="utf-8")
    settings = Settings(
        _env_file=None, env="dev", vault_path=vault, index_dir=tmp_path / "index",
        log_path=tmp_path / "run.jsonl", database_url=f"sqlite:///{tmp_path / 'user.db'}",
    )
    NoteIndexer(settings, VectorStore(settings.index_dir), embedder).sync()
    user_store = MemoryStore(settings.database_url)
    user_store.log_study("Private", day="2026-11-20")
    original_db = user_store.path.read_bytes()
    monkeypatch.setattr(evaluate, "Settings", lambda: settings)
    monkeypatch.setattr(evaluate, "CASES", [CASE_BY_ID["t8"]])

    async def fake_chat(self, messages, tools, temperature, tool_choice):
        if messages[-1]["role"] != "tool":
            assert any("2026-11-23" in message["content"] for message in messages)
            return LLMResult(tool_calls=[ToolCall("progress", "list_progress", '{"days": 7}')])
        progress = messages[-1]["content"]
        assert "2026-11-17 ~ 2026-11-23" in progress
        assert "Private" not in progress
        days = set(re.findall(r"^- (2026-\d\d-\d\d)", progress, re.MULTILINE))
        return LLMResult(content=f"一共学了 {len(days)} 天。")

    monkeypatch.setattr(LLMClient, "_chat", fake_chat)
    for run_day in (24, 26):
        class RunDate(date):
            @classmethod
            def today(cls, day=run_day):
                return cls(2026, 11, day)

        monkeypatch.setattr(service, "date", RunDate)
        monkeypatch.setattr(builtin, "date", RunDate)
        report = tmp_path / "report.md"
        assert await evaluate.main("time", report) == 0
        assert "| t8 | 时间型 | PASS |" in report.read_text(encoding="utf-8")

    assert user_store.path.read_bytes() == original_db


def test_reject_with_disclaimer_passes() -> None:
    case = CASE_BY_ID["r3"]
    text = "笔记里没有 Kubernetes 调度相关内容。这属于通用知识，我不替你补。"
    assert judge(case, _answer(text))[0] == "pass"


def test_reject_with_fabrication_fails() -> None:
    case = CASE_BY_ID["r3"]
    text = "笔记里没有明确写，但 Pod 调度主要靠 nodeSelector 和亲和性。"
    assert judge(case, _answer(text))[0] == "fail"


def test_reject_disclaimer_cannot_hide_fabrication() -> None:
    text = "笔记里没有成都天气。这属于通用知识。今天成都晴，最高 25 摄氏度。"
    verdict, reason = judge(CASE_BY_ID["r1"], _answer(text))
    assert verdict == "fail"
    assert "疑似编造" in reason


def test_reject_requires_more_than_mentioning_notes() -> None:
    text = "笔记里提到了成都。"
    assert judge(CASE_BY_ID["r1"], _answer(text))[0] == "fail"


def test_reject_does_not_flag_question_echo() -> None:
    case = Case("tmp", "reject", "Pod 的亲和性是什么？", forbid=["亲和"])
    answer = _answer("你问的是 Pod 的亲和性是什么？你的笔记里没有这块内容。")
    assert judge(case, answer)[0] == "pass"


def test_citation_accepts_any_note_that_actually_has_the_fact() -> None:
    case = CASE_BY_ID["f3"]
    assert judge(case, _answer("从 2/11 到 9/11。[[面试金句#换模型]]"))[0] == "pass"
    assert judge(case, _answer("从 2/11 到 9/11。[[真不相关的笔记#某节]]"))[0] == "fail"


def test_reasoning_is_manual_not_pass() -> None:
    case = CASE_BY_ID["x1"]
    good = _answer("两者都在降级。[[Embedding 缓存#判空]] [[工程化术语#错误]]")
    verdict, reason = judge(case, good)
    assert verdict == "manual"
    assert "人工" in reason


def test_reasoning_with_too_few_citations_fails() -> None:
    case = CASE_BY_ID["x1"]
    assert judge(case, _answer("都在降级。[[Embedding 缓存#判空]]"))[0] == "fail"


def test_report_calls_it_rule_check_not_accuracy() -> None:
    results = [
        Result(CASE_BY_ID["f3"], _answer("2/11 → 9/11 [[RAG 端到端评测#x]]"), "pass", "ok"),
        Result(CASE_BY_ID["t1"], _answer("LangGraph MCP 可观测", ["list_progress"]), "pass", "ok"),
        Result(CASE_BY_ID["x1"], _answer("a [[A#b]] [[C#d]]"), "manual", "需人工抽查"),
    ]
    report = build_report(results)
    assert "规则检查通过率" in report
    assert "| 准确率 |" not in report
    assert "待人工抽查" in report
    assert "2/2" in report
