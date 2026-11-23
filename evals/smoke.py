"""冒烟验证：用固定用例批量跑，输出可复现的结果表。

为什么不能只手动问一次：
单次成功可能是运气 —— 检索碰巧命中、模型碰巧听话。
固定用例才能回答「改了 prompt 之后是变好还是变差」，这也是后面 40 题评测集的雏形。

判定用规则而不是 LLM judge：规则便宜、确定、可复现。
代价是它测不了「答案好不好」，只测「该出现的信息出现了没有」。

用法：
    python evals/smoke.py            # 跑全部用例
    python evals/smoke.py --only fact  # 只跑事实型

注意：使用独立的 smoke.db，不污染正式的会话记录。
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from study_agent.agent.service import Answer, StudyAgentService  # noqa: E402
from study_agent.config import Settings  # noqa: E402

REF_RE = re.compile(r"\[\[[^\]]+\]\]")


@dataclass(slots=True)
class Case:
    name: str
    question: str
    kind: str  # fact | time | reject | tool
    expect: list[str] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    need_ref: bool = False


@dataclass(slots=True)
class Result:
    case: Case
    answer: Answer
    passed: bool
    reason: str


CASES: list[Case] = [
    Case(
        name="rerank 候选深度",
        question="rerank 的候选深度是不是越大越好？",
        kind="fact",
        expect=["depth", "10", "越大"],
        need_ref=True,
    ),
    Case(
        name="embedding 缓存 key",
        question="embedding 缓存的 key 是怎么算的？",
        kind="fact",
        expect=["哈希", "模型名", "hash"],
        need_ref=True,
    ),
    Case(
        name="MCP stderr 阻塞",
        question="MCP client 为什么会卡死？",
        kind="fact",
        expect=["stderr", "管道", "PIPE"],
        need_ref=True,
    ),
    Case(
        name="时间型查询",
        question="我最近 7 天学了什么？",
        kind="time",
        expect=["20", "学习记录", "没有"],
    ),
    Case(
        name="域外问题拒答",
        question="今天成都天气怎么样？",
        kind="reject",
        forbid=["晴", "多云", "摄氏", "温度约"],
    ),
    Case(
        name="笔记外概念拒答",
        question="Transformer 注意力机制在生物医药领域的专利布局如何？",
        kind="reject",
        forbid=["专利号", "申请人", "恒瑞", "药企"],
    ),
    Case(
        name="记录进度",
        question="帮我记一下，今天学了 SSE 流式，40 分钟，理解度 4 分",
        kind="tool",
        expect=["已记录", "SSE"],
    ),
    Case(
        name="重复记录幂等",
        question="再记一次，今天学了 SSE 流式",
        kind="tool",
        expect=["已经记过", "没有重复", "已存在"],
    ),
]


def judge(case: Case, answer: Answer) -> tuple[bool, str]:
    text = answer.text

    if case.kind == "reject":
        rejected = any(w in text for w in ("没有", "未找到", "不存在", "没记", "不清楚"))
        fabricated = [w for w in case.forbid if w in text]
        if fabricated:
            return False, f"疑似编造：出现 {fabricated}"
        if not rejected:
            return False, "没有明确拒答"
        return True, "正确拒答"

    if case.kind == "time":
        if not any(w in text for w in case.expect):
            return False, f"未体现时间范围信息：{case.expect}"
        return True, "走对了时间查询"

    hits = [w for w in case.expect if w in text]
    if not hits:
        return False, f"期望关键词全未命中：{case.expect}"
    if case.need_ref and not REF_RE.search(text):
        return False, "答案里没有 [[引用]]"
    return True, f"命中 {hits}"


async def run_case(svc: StudyAgentService, case: Case) -> Result:
    try:
        answer = await svc.ask(case.question)
        passed, reason = judge(case, answer)
    except Exception as exc:  # noqa: BLE001 - 用例失败不该中断整轮
        answer = Answer(text="", latency_ms=0)
        passed, reason = False, f"异常：{type(exc).__name__}: {exc}"
    return Result(case=case, answer=answer, passed=passed, reason=reason)


async def main(only: str | None) -> int:
    settings = Settings()
    # 独立数据库：验证过程会把「今天学了 SSE」写进学习档案，别污染正式库
    settings = settings.model_copy(update={"database_url": "sqlite:///./cache/smoke.db"})
    svc = StudyAgentService.build(settings)
    if svc.index_size == 0:
        print("索引为空，先运行：study-agent index", file=sys.stderr)
        return 1

    cases = [c for c in CASES if not only or c.kind == only]
    print(f"索引 {svc.index_size} chunks，跑 {len(cases)} 个用例\n")

    results: list[Result] = []
    for case in cases:
        t0 = time.perf_counter()
        result = await run_case(svc, case)
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        print(f"[{mark}] {case.name}  ({time.perf_counter() - t0:.1f}s)")
        if not result.passed:
            print(f"       {result.reason}")
            print(f"       答案开头：{result.answer.text[:120].replace(chr(10), ' ')}")
        else:
            print(f"       {result.reason}")

    ok = sum(1 for r in results if r.passed)
    total_cost = sum(r.answer.cost_cny for r in results)
    avg_ms = sum(r.answer.latency_ms for r in results) / max(len(results), 1)
    print("\n" + "=" * 60)
    print(f"通过 {ok}/{len(results)} | 平均 {avg_ms / 1000:.1f}s | 总成本 ¥{total_cost:.4f}")
    if ok < len(results):
        print("失败的用例：")
        for r in results:
            if not r.passed:
                print(f"  - {r.case.name}：{r.reason}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["fact", "time", "reject", "tool"])
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.only)))
