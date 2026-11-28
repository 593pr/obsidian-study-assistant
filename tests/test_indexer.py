from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from study_agent import cli
from study_agent.config import Settings
from study_agent.retrieval import indexer
from study_agent.retrieval.indexer import NoteIndexer
from study_agent.retrieval.store import VectorStore


def _settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir()
    return Settings(_env_file=None, vault_path=vault, index_dir=tmp_path / "idx")


def _write(vault: Path, name: str, text: str) -> None:
    path = vault / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _indexer(settings: Settings, embedder) -> NoteIndexer:
    return NoteIndexer(settings, VectorStore(settings.index_dir), embedder)


def test_first_sync_builds_all(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank 精排\n")
    _write(s.vault_path, "b.md", "# B\n\nbm25 关键词\n")

    stats = _indexer(s, embedder).sync()
    assert (stats.added, stats.updated, stats.removed) == (2, 0, 0)
    assert stats.chunks == 2


def test_second_sync_skips_everything(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank 精排\n")
    idx = _indexer(s, embedder)
    idx.sync()

    stats = idx.sync()
    assert (stats.added, stats.updated, stats.removed) == (0, 0, 0)
    assert stats.unchanged == 1


def test_unchanged_content_with_new_mtime_is_skipped(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    path = s.vault_path / "a.md"
    _write(s.vault_path, "a.md", "# A\n\nrerank 精排\n")
    idx = _indexer(s, embedder)
    idx.sync()

    path.touch()
    stats = idx.sync()
    assert stats.updated == 0
    assert stats.unchanged == 1


def test_changed_file_rebuilds_only_that(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank 精排\n")
    _write(s.vault_path, "b.md", "# B\n\nbm25 关键词\n")
    idx = _indexer(s, embedder)
    idx.sync()

    _write(s.vault_path, "a.md", "# A\n\nmemory 换内容\n")
    stats = idx.sync()
    assert (stats.added, stats.updated) == (0, 1)
    texts = [c.text for c in idx.store.all_chunks if c.path == "a.md"]
    assert "memory" in " ".join(texts)


def test_deleted_file_leaves_index(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    _write(s.vault_path, "b.md", "# B\n\nbm25\n")
    idx = _indexer(s, embedder)
    idx.sync()
    assert idx.store.paths == {"a.md", "b.md"}

    (s.vault_path / "b.md").unlink()
    stats = idx.sync()
    assert stats.removed == 1
    assert idx.store.paths == {"a.md"}


def test_emptied_note_purges_its_chunks(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank 精排\n")
    idx = _indexer(s, embedder)
    idx.sync()
    assert idx.store.paths == {"a.md"}

    _write(s.vault_path, "a.md", "")
    idx.sync()
    assert idx.store.size == 0
    assert idx.store.paths == set()


def test_note_reduced_to_heading_only_purges_chunks(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank 精排\n")
    idx = _indexer(s, embedder)
    idx.sync()

    _write(s.vault_path, "a.md", "# A\n")
    idx.sync()
    assert idx.store.size == 0


def test_cleared_vault_purges_index(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    _write(s.vault_path, "b.md", "# B\n\nbm25\n")
    idx = _indexer(s, embedder)
    idx.sync()
    assert idx.store.size == 2

    for path in s.vault_path.glob("*.md"):
        path.unlink()
    stats = idx.sync()
    assert stats.removed == 2
    assert idx.store.size == 0


def test_lost_vectors_triggers_rebuild(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    _indexer(s, embedder).sync()

    (s.index_dir / "vectors.npy").unlink()
    idx = _indexer(s, embedder)
    assert idx.store.size == 0

    stats = idx.sync()
    assert idx.store.size == 1
    assert stats.added + stats.updated == 1


def test_lost_manifest_still_purges_deleted_notes(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    _write(s.vault_path, "b.md", "# B\n\nbm25\n")
    idx = _indexer(s, embedder)
    idx.sync()

    (s.vault_path / "b.md").unlink()
    (s.index_dir / "manifest.json").unlink()
    stats = idx.sync()
    assert stats.removed == 1
    assert idx.store.paths == {"a.md"}


def test_partial_index_loss_rebuilds_missing_file(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    _write(s.vault_path, "b.md", "# B\n\nbm25\n")
    idx = _indexer(s, embedder)
    idx.sync()

    idx.store.delete_path("b.md")
    idx.store.save()

    stats = idx.sync()
    assert stats.unchanged == 1
    assert stats.added + stats.updated == 1
    assert idx.store.paths == {"a.md", "b.md"}


def test_hidden_dirs_skipped(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    _write(s.vault_path, ".trash/gone.md", "# G\n\nbm25\n")

    idx = _indexer(s, embedder)
    stats = idx.sync()
    assert stats.added == 1
    assert idx.store.paths == {"a.md"}


def test_force_rebuilds_all(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# A\n\nrerank\n")
    idx = _indexer(s, embedder)
    idx.sync()

    stats = idx.sync(force=True)
    assert stats.updated == 1


@pytest.mark.parametrize("filename", ["vectors.npy", "chunks.jsonl", "manifest.json"])
def test_cli_force_rebuilds_corrupt_index(tmp_path, embedder, monkeypatch, filename) -> None:
    settings = _settings(tmp_path)
    _write(settings.vault_path, "a.md", "# A\n\nrerank\n")
    _indexer(settings, embedder).sync()
    (settings.index_dir / filename).write_bytes(b"\xffcorrupt")
    _write(settings.vault_path, "a.md", "# A\n\nmemory\n")
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr(indexer, "Embedder", lambda _model: embedder)

    assert cli.cmd_index(Namespace(force=True)) == 0
    rebuilt = _indexer(settings, embedder)
    assert "memory" in rebuilt.store.all_chunks[0].text
    assert "rerank" not in rebuilt.store.all_chunks[0].text
    assert rebuilt.sync().unchanged == 1


def test_nested_paths_use_forward_slash(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "概念/RAG.md", "# RAG\n\nrerank 精排\n")

    idx = _indexer(s, embedder)
    idx.sync()
    assert idx.store.paths == {"概念/RAG.md"}
    assert "\\" not in next(iter(idx.store.paths))


def test_embed_input_prefixes_heading(tmp_path, embedder) -> None:
    s = _settings(tmp_path)
    _write(s.vault_path, "a.md", "# 顶层\n\n## 子节\n\nrerank 精排\n")
    idx = _indexer(s, embedder)
    idx.sync()

    chunk = next(c for c in idx.store.all_chunks if c.heading == "顶层 > 子节")
    prefixed = NoteIndexer._embed_input(chunk)
    assert "顶层 > 子节" in prefixed
    assert "顶层 > 子节" not in chunk.text
