from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from ..obs import get_logger
from .chunking import NO_HEADING, Chunk, split_markdown
from .embedder import Embedder
from .store import VectorStore

logger = get_logger("indexer")

MANIFEST_FILE = "manifest.json"


@dataclass(slots=True)
class IndexStats:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    chunks: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        return (
            f"新增 {self.added} / 更新 {self.updated} / 删除 {self.removed} / "
            f"跳过 {self.unchanged} 篇，共 {self.chunks} chunks，用时 {self.seconds:.1f}s"
        )


class NoteIndexer:
    def __init__(self, settings: Settings, store: VectorStore, embedder: Embedder) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder

    def _scan(self) -> dict[str, tuple[float, str]]:
        vault = self.settings.vault_path
        out: dict[str, tuple[float, str]] = {}
        for path in sorted(vault.rglob("*.md")):
            rel_parts = path.relative_to(vault).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            data = path.read_bytes()
            rel = "/".join(rel_parts)
            out[rel] = (path.stat().st_mtime, hashlib.sha1(data).hexdigest())
        return out

    def _load_manifest(self) -> dict[str, dict]:
        f = self.settings.index_dir / MANIFEST_FILE
        if not f.exists():
            return {}
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("manifest 损坏，按全量重建处理")
            return {}

    def _save_manifest(self, manifest: dict[str, dict]) -> None:
        f = self.settings.index_dir / MANIFEST_FILE
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _embed_input(chunk: Chunk) -> str:
        if chunk.heading == NO_HEADING:
            return chunk.text
        return f"{chunk.heading}\n{chunk.text}"

    def sync(self, force: bool = False) -> IndexStats:
        t0 = time.perf_counter()
        stats = IndexStats()
        vault = self.settings.vault_path
        current = self._scan()
        manifest = {} if force else self._load_manifest()


        indexed = self.store.paths

        to_build: list[str] = []
        for rel, (_mtime, digest) in current.items():
            old = manifest.get(rel)
            missing = rel not in indexed
            if force or old is None or old.get("hash") != digest:
                if old is None and rel not in indexed:
                    stats.added += 1
                else:
                    stats.updated += 1
                to_build.append(rel)
            elif missing:
                stats.updated += 1
                to_build.append(rel)
            else:
                stats.unchanged += 1

        stale = {rel for rel in manifest if rel not in current} | (indexed - set(current))
        for rel in stale:
            self.store.delete_path(rel)
        stats.removed = len(stale)

        all_chunks: list[Chunk] = []
        for rel in to_build:
            text = (vault / rel).read_text(encoding="utf-8")
            chunks = split_markdown(
                text,
                path=rel,
                max_chars=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
            )
            if not chunks:
                self.store.delete_path(rel)
                continue
            all_chunks.extend(chunks)

        if all_chunks:
            vectors = self.embedder.encode([self._embed_input(c) for c in all_chunks])
            by_path: dict[str, list[int]] = defaultdict(list)
            for i, chunk in enumerate(all_chunks):
                by_path[chunk.path].append(i)
            for idx in by_path.values():
                self.store.upsert([all_chunks[i] for i in idx], vectors[idx])

        self.store.save()

        per_path: dict[str, int] = defaultdict(int)
        for chunk in self.store.all_chunks:
            per_path[chunk.path] += 1

        new_manifest = {
            rel: {"hash": digest, "mtime": round(mtime, 3), "chunks": per_path.get(rel, 0)}
            for rel, (mtime, digest) in current.items()
        }
        self._save_manifest(new_manifest)

        stats.chunks = self.store.size
        stats.seconds = time.perf_counter() - t0
        logger.info("index.sync", extra={"fields": {
            "added": stats.added, "updated": stats.updated, "removed": stats.removed,
            "chunks": stats.chunks, "seconds": round(stats.seconds, 2),
        }})
        return stats

    @staticmethod
    def build(settings: Settings, *, force: bool = False) -> NoteIndexer:
        return NoteIndexer(
            settings=settings,
            store=VectorStore(Path(settings.index_dir), load_existing=not force),
            embedder=Embedder(settings.embed_model),
        )
