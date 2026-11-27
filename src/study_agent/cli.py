"""命令行入口。

index（建/更新索引）、search（只检索，不要 API key）、ask（问一次）、chat（多轮）、
stats（看索引构成）、import-progress（导入历史表格）、seed-demo（灌演示数据）。

输出刻意带上轮数、耗时、成本 —— 这三项是「能自己排查问题」和「只能靠猜」的区别。
`search` 单独存在，是为了让别人不用 API key 也能验证检索质量：
一个只能「信我」的 demo，等于没有 demo。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from .agent.service import Answer, StudyAgentService
from .config import Settings
from .errors import EmptyRetrievalError, StudyAgentError
from .memory.legacy import import_progress
from .memory.store import MemoryStore
from .retrieval.chunking import NO_HEADING
from .retrieval.hybrid import HybridRetriever
from .retrieval.indexer import NoteIndexer


def _print_answer(ans: Answer) -> None:
    print()
    print(ans.text.strip() or "(空回答)")
    if ans.sources:
        print("\n引用：")
        for ref in ans.sources:
            print(f"  - {ref}")
    flags = []
    if ans.compressed:
        flags.append("已压缩历史")
    if ans.hit_turn_limit:
        flags.append("触及轮数上限")
    tail = f" | {', '.join(flags)}" if flags else ""
    print(
        f"\n{ans.turns} 轮 | {ans.latency_ms} ms | 本次 ¥{ans.cost_cny:.6f}"
        f" | 本会话 ¥{ans.session_cost_cny:.6f}{tail}"
    )


def cmd_index(args: argparse.Namespace) -> int:
    settings = Settings()
    settings.validate_ready()
    settings.ensure_dirs()
    indexer = NoteIndexer.build(settings, force=args.force)
    print(f"vault: {settings.vault_path}")
    print(f"index: {settings.index_dir.resolve()}")
    if args.force:
        print("强制重建索引，会加载 embedding 模型……")
    elif indexer.store.size == 0:
        print("首次建索引，会加载 embedding 模型……")
    stats = indexer.sync(force=args.force)
    print(stats.summary())
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    svc = StudyAgentService.build()
    if svc.index_size == 0:
        print("索引是空的，先运行：study-agent index", file=sys.stderr)
        return 1
    ans = asyncio.run(svc.ask(args.question, args.session))
    _print_answer(ans)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    svc = StudyAgentService.build()
    if svc.index_size == 0:
        print("索引是空的，先运行：study-agent index", file=sys.stderr)
        return 1
    asyncio.run(_chat_loop(svc, args.session))
    return 0


async def _chat_loop(svc: StudyAgentService, session: str | None) -> None:
    """整个多轮对话跑在同一个事件循环里。

    不能每问一次就 `asyncio.run` 一次：`LLMClient` 里的 AsyncOpenAI 客户端
    会绑定到第一次使用的 loop，并留下 keep-alive 连接。loop 关闭后再复用，
    第二次提问就会在清理连接时报 `RuntimeError: Event loop is closed`。
    """
    print(f"索引 {svc.index_size} chunks。输入问题，空行或 Ctrl-C 退出。")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            return
        ans = await svc.ask(question, session)
        session = ans.session_id
        _print_answer(ans)


def cmd_search(args: argparse.Namespace) -> int:
    """只跑检索，不调 LLM —— 不需要 API key 就能验证召回质量。"""
    settings = Settings()
    settings.validate_ready()
    indexer = NoteIndexer.build(settings)
    if indexer.store.size == 0:
        print("索引是空的，先运行：study-agent index", file=sys.stderr)
        return 1
    retriever = HybridRetriever.build(settings, indexer.store, indexer.embedder)
    try:
        hits = retriever.search(args.query, top_k=args.top_k)
    except EmptyRetrievalError as exc:
        # 拒答不是错误：最高分没过阈值，说明笔记里真没有
        print(f"没有检索到相关内容（{exc}）")
        return 1
    for i, hit in enumerate(hits, 1):
        print(f"{i}. {hit.ref}  vec={hit.vec_score:.3f} bm25={hit.bm25_score:.2f} "
              f"fused={hit.score:.3f}")
        for line in hit.chunk.text.strip().splitlines():
            print(f"   {line}")
        print()
    return 0


def cmd_seed_demo(args: argparse.Namespace) -> int:
    """灌入演示学习记录（日期相对于今天，所以「上周」「最近 7 天」永远有意义）。"""
    settings = Settings()
    store = MemoryStore(settings.database_url)
    path = Path(args.file)
    if not path.exists():
        print(f"找不到演示数据：{path}", file=sys.stderr)
        return 1

    rows = json.loads(path.read_text(encoding="utf-8"))
    created = skipped = 0
    for row in rows:
        day = date.today() - timedelta(days=int(row.get("days_ago", 0)))
        outcome = store.log_study(
            topic=row["topic"],
            detail=row.get("detail", ""),
            minutes=row.get("minutes"),
            confidence=row.get("confidence"),
            day=day.isoformat(),
        )
        created += int(outcome.created)
        skipped += int(not outcome.created)
    span_oldest = max(int(r.get("days_ago", 0)) for r in rows)
    span_newest = min(int(r.get("days_ago", 0)) for r in rows)
    span = f"{span_oldest} 天前 ~ {span_newest} 天前" if span_oldest != span_newest else "今天"
    print(f"写入 {created} 条，跳过 {skipped} 条（已存在）｜跨度 {span}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    """看一眼索引里都有什么，排查「为什么搜不到」的第一步。"""
    settings = Settings()
    indexer = NoteIndexer.build(settings)
    store = indexer.store
    if store.size == 0:
        print("索引为空")
        return 1
    by_path: dict[str, int] = {}
    for chunk in store.all_chunks:
        by_path[chunk.path] = by_path.get(chunk.path, 0) + 1
    print(f"共 {store.size} chunks / {len(by_path)} 篇\n")
    for path, n in sorted(by_path.items(), key=lambda kv: -kv[1]):
        print(f"  {n:>4}  {path}")
    headings = {c.heading for c in store.all_chunks if c.heading != NO_HEADING}
    print(f"\n标题节点 {len(headings)} 个")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    """把已有的 学习进度.md 表格导入学习档案。"""
    settings = Settings()
    store = MemoryStore(settings.database_url)
    stats = import_progress(store, settings.progress_path, dry_run=args.dry_run)
    print(stats.summary())
    if args.dry_run:
        print("(dry-run，没有写入)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="study-agent", description="Obsidian 学习助手 Agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="建索引 / 增量更新")
    p_index.add_argument("--force", action="store_true", help="跳过旧索引和清单，全部重建")
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="问一个问题")
    p_ask.add_argument("question", help="问题原文")
    p_ask.add_argument("--session", default=None, help="继续某个会话（不传则新建）")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="多轮对话")
    p_chat.add_argument("--session", default=None)
    p_chat.set_defaults(func=cmd_chat)

    p_stats = sub.add_parser("stats", help="查看索引构成")
    p_stats.set_defaults(func=cmd_stats)

    p_search = sub.add_parser("search", help="只检索，不调 LLM（不需要 API key）")
    p_search.add_argument("query", help="检索问题")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    p_demo = sub.add_parser("seed-demo", help="灌入演示学习记录（日期相对今天）")
    p_demo.add_argument("--file", default="examples/demo_progress.json")
    p_demo.set_defaults(func=cmd_seed_demo)

    p_imp = sub.add_parser("import-progress", help="把 学习进度.md 的表格导入学习档案")
    p_imp.add_argument("--dry-run", action="store_true", help="只统计，不写库")
    p_imp.set_defaults(func=cmd_import)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except StudyAgentError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
