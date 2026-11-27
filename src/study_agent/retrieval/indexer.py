"""增量索引。

只增不删的索引会返回已经不存在的文件 —— 这是「demo 索引」和「能长期用的索引」
最直接的区别。笔记会改名、会删、会整个目录搬走。

变更判定用内容 hash，不用 mtime：
Obsidian 同步、git checkout、备份软件都会改 mtime 但内容没变。
按 mtime 判断的后果是「什么都没改却重建了全库」。mtime 只记进 manifest 用于排查。

重建粒度是「整个文件」而不是「单个 chunk」。一个 md 改一个字也可能让后面所有
chunk 的序号平移，逐条 diff 的复杂度换不来收益 —— 全量重算一个文件也就几十毫秒。
"""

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

    # 扫描
    def _scan(self) -> dict[str, tuple[float, str]]:
        """返回 {相对路径: (mtime, 内容 sha1)}。隐藏目录（.git / .obsidian）跳过。"""
        vault = self.settings.vault_path
        out: dict[str, tuple[float, str]] = {}
        # 只收集 md 文件，忽略隐藏目录。相对路径用正斜杠，跨平台 id 才稳定。
        for path in sorted(vault.rglob("*.md")):
            #把绝对路径转成相对路径，方便后续存储和索引
            rel_parts = path.relative_to(vault).parts
            #排除隐藏目录（.git / .obsidian）和隐藏文件（.开头的文件）
            if any(part.startswith(".") for part in rel_parts):
                continue
            #读取文件的原始字节内容
            data = path.read_bytes()
            rel = "/".join(rel_parts)  # 统一正斜杠，跨平台 id 才稳定
            #算出文件的 mtime 和内容 SHA-1指纹，存入字典
            out[rel] = (path.stat().st_mtime, hashlib.sha1(data).hexdigest())
        return out

    #manifest是上次建索引的账本
    def _load_manifest(self) -> dict[str, dict]:
        f = self.settings.index_dir / MANIFEST_FILE
        if not f.exists():
            return {}
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("manifest 损坏，按全量重建处理")
            return {}

    #全部重建，然后保存manifest
    def _save_manifest(self, manifest: dict[str, dict]) -> None:
        f = self.settings.index_dir / MANIFEST_FILE
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 编码输入 
    @staticmethod
    def _embed_input(chunk: Chunk) -> str:
        """送去编码的文本 ≠ 返回给用户的文本。

        单个 chunk 可能只有 200 字，脱离标题就没有上下文 ——
        「depth=10 反而最好」这句话单看不知道在讲 rerank。
        把标题路径拼在前面等于给向量加了一个语义锚点，召回明显变好。
        返回时仍然用原文，不给用户塞前缀。
        """
        if chunk.heading == NO_HEADING:
            return chunk.text
        #把标题路径和正文拼在一起返回给embedding模型，方便编码器理解层级结构，但是给用户的仍然是原文
        return f"{chunk.heading}\n{chunk.text}"

    # 同步 
    def sync(self, force: bool = False) -> IndexStats:
        t0 = time.perf_counter()
        stats = IndexStats()
        vault = self.settings.vault_path
        #磁盘上现在有什么，以及每篇的指纹
        current = self._scan()
        manifest = {} if force else self._load_manifest()

        # manifest 只记录「上次建过什么」，「现在索引里到底有没有」必须看 store 本身。
        # 只信清单的话，vectors.npy 一丢（或索引目录被手工清过），所有 hash 都对得上，
        # 同步会一路跳过，然后你得到一个「报告一切正常」的空索引。

        # 查找索引中已有的路径笔记
        indexed = self.store.paths

        to_build: list[str] = []
        for rel, (_mtime, digest) in current.items():
            old = manifest.get(rel)
            missing = rel not in indexed
            # 变更判定：清单里没、索引里没、或者 hash 不一样，都要重建
            if force or old is None or old.get("hash") != digest:
                if old is None and rel not in indexed:
                    stats.added += 1
                else:
                    stats.updated += 1
                to_build.append(rel)
            elif missing:
                # 清单说建过，索引里却没有 → 这篇丢了，重建
                stats.updated += 1
                to_build.append(rel)
            else:
                stats.unchanged += 1

        # 删除 = 「清单里有但磁盘上没了」∪「索引里有但磁盘上没了」。
        # 后一项兜住 manifest 丢失的情况：否则已经删掉的笔记会一直留在索引里被检索出来。
        stale = {rel for rel in manifest if rel not in current} | (indexed - set(current))
        for rel in stale:
            self.store.delete_path(rel)
        stats.removed = len(stale)

        # 一次批量编码所有待建 chunk，比逐个文件 encode 快得多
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
                # 文件还在但切不出正文（内容被清空、只剩一个标题）——
                # 「重建」在这里等于「清空」。不显式删的话，旧 chunk 会永久残留：
                # 它走不到 upsert（upsert 要求至少有一个 chunk），manifest 又照常更新，
                # 于是索引里留着一个已经不存在的版本，而且再也不会被修正。
                self.store.delete_path(rel)
                continue
            all_chunks.extend(chunks)

        if all_chunks:
            vectors = self.embedder.encode([self._embed_input(c) for c in all_chunks])
            by_path: dict[str, list[int]] = defaultdict(list)
            for i, chunk in enumerate(all_chunks):
                # 记录每篇笔记的 chunk 在 all_chunks 里的索引，方便按文件批量 upsert
                by_path[chunk.path].append(i)
            for idx in by_path.values():
                self.store.upsert([all_chunks[i] for i in idx], vectors[idx])

        self.store.save()

        # 一次遍历统计每篇的块数，避免对每个文件都扫一遍全量 chunk（O(n²)）
        per_path: dict[str, int] = defaultdict(int)
        for chunk in self.store.all_chunks:
            # 统计每篇笔记的 chunk 数量，方便 manifest 记录
            per_path[chunk.path] += 1

        # 生成新的 manifest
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
        """按配置组装一套（索引目录 + embedder）。"""
        return NoteIndexer(
            settings=settings,
            store=VectorStore(Path(settings.index_dir), load_existing=not force),
            embedder=Embedder(settings.embed_model),
        )
