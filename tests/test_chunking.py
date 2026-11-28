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
    md = "# T\n\nhello\n"
    a = split_markdown(md, "x.md")[0].id
    b = split_markdown(md, "y.md")[0].id
    assert a != b


def test_ref_is_obsidian_link() -> None:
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
    assert split_markdown("# A\n", "x.md") == []
    assert split_markdown("# A\n\n## B\n", "x.md") == []
