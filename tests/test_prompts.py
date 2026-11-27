"""system prompt 组装：领域描述可配置，通用规则始终保留。"""

from __future__ import annotations

from study_agent.agent.prompts import build_system_prompt


def test_custom_domain_is_included_and_rules_kept() -> None:
    prompt = build_system_prompt("用户是律师，笔记库是合同法案例。")
    assert "用户是律师" in prompt
    assert "只依据检索到的笔记内容回答" in prompt
    assert "{domain}" not in prompt


def test_empty_domain_falls_back_to_generic() -> None:
    prompt = build_system_prompt("   ")
    assert prompt.startswith("你是用户的学习助手。")
    assert "实习面试" not in prompt
    assert "只依据检索到的笔记内容回答" in prompt


def test_quiz_workflow_is_in_rules() -> None:
    prompt = build_system_prompt("")
    assert "list_weak_points" in prompt
    assert "search_notes" in prompt
    assert "record_weak_point" in prompt
    assert "一次最多 3 题" in prompt
