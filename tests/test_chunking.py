"""切块单元测试。

覆盖的是「静默错误」高发区：切块出错不会抛异常，只会让检索悄悄变差。
所以断言都盯着可观测的硬约束：长度上限、标题边界、id 稳定性。
"""

from __future__ import annotations

import pytest

from study_agent.retrieval.chunking import split_markdown, split_sections


def test_heading_path_nests() -> None:
    md = "# A\n\ntext a\n\n## B\n\ntext b\n"
    headings = [c.heading for c in split_markdown(md, "x.md", max_chars=100, overlap=10)]
    assert "A" in headings
    assert "A > B" in headings


def test_chunk_never_crosses_heading() -> None:
    md = "# A\n\n" + "甲。" * 100 + "\n\n# B\n\n" + "乙。" * 100
    chunks = split_markdown(md, "x.md", max_chars=100, overlap=10)
    for c in chunks:
        # 一个 chunk 里不该同时出现两个标题的正文
        assert not ("甲。" in c.text and "乙。" in c.text)


def test_code_fence_is_not_heading() -> None:
    md = "# Real\n\n```python\n# 这是注释，不是标题\nx = 1\n```\n"
    sections = split_sections(md)
    assert len(sections) == 1
    assert "这是注释" not in sections[0].heading_path


def test_chunk_respects_max_chars() -> None:
    md = "# T\n\n" + "句子。" * 500
    chunks = split_markdown(md, "x.md", max_chars=200, overlap=20)
    assert chunks
    assert all(c.char_len <= 200 for c in chunks), [c.char_len for c in chunks]


def test_large_overlap_still_advances() -> None:
    """overlap 接近 max_chars 时最容易死循环，这里必须能正常返回。"""
    md = "# T\n\n" + "a" * 5000
    chunks = split_markdown(md, "x.md", max_chars=100, overlap=90)
    assert len(chunks) > 1
    assert all(c.char_len <= 100 for c in chunks)


def test_ids_are_stable_and_unique() -> None:
    md = "# T\n\nhello\n\n## U\n\nworld\n"
    a = split_markdown(md, "x.md", max_chars=100, overlap=10)
    b = split_markdown(md, "x.md", max_chars=100, overlap=10)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


def test_id_changes_when_content_moves() -> None:
    """路径或标题变了，id 必须变 —— 否则增量索引会把旧向量当新的用。"""
    md = "# T\n\nhello\n"
    a = split_markdown(md, "x.md")[0].id
    b = split_markdown(md, "y.md")[0].id
    assert a != b


def test_ref_is_obsidian_link() -> None:
    """锚点只能用叶子标题：Obsidian 不认 `A > B` 这种层级路径，写全路径点不开。"""
    md = "# RAG\n\n## rerank\n\ncontent\n"
    refs = [c.ref for c in split_markdown(md, "RAG 两阶段检索.md")]
    assert refs == ["[[RAG 两阶段检索#rerank]]"]


def test_invalid_overlap_rejected() -> None:
    with pytest.raises(ValueError):
        split_markdown("# a", "x.md", max_chars=100, overlap=100)


def test_empty_document() -> None:
    assert split_markdown("", "x.md") == []
    assert split_markdown("   \n\n  ", "x.md") == []


def test_no_heading_document_falls_back() -> None:
    chunks = split_markdown("纯文本，没有任何标题。\n", "x.md")
    assert len(chunks) == 1
    assert chunks[0].heading == "(无标题)"
    assert chunks[0].ref == "[[x]]"


def test_heading_only_document_yields_nothing() -> None:
    """只有标题、没有正文的文件不是「无标题文档」，它没有可检索的内容。

    旧版兜底会在这里切出一个正文就是 `# A` 的块，
    而增量索引又清不掉它 —— 一篇被清空的笔记会永久污染检索结果。
    """
    assert split_markdown("# A\n", "x.md") == []
    assert split_markdown("# A\n\n## B\n", "x.md") == []
