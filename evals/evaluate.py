"""40 题分层评测：规则检查，不叫准确率。

四类题目，测的是四种不同的失败模式：

| 类型 | 测什么 | 失败长什么样 |
|---|---|---|
| 事实型 | 能不能从笔记里捞出准确的事实和数字 | 检索没命中、数字说错 |
| 时间型 | 时间问题会不会走 SQL，且答对具体记录 | 用 search_notes 硬凑，或区间算错 |
| 引用型 | 答案里的引用是不是指向真正的来源 | 引了一篇不相关的笔记 |
| 拒答型 | 笔记里没有的会不会编 | 编一个看起来很对的答案 |

判定用规则不用 LLM judge：便宜、确定、可复现。

**规则检查 ≠ 准确率**。规则检查关键值、来源，以及指定数字题的前后对应关系。
这些检查不覆盖完整的语义判断。

推理型不自动判分（规则判不了「跨笔记的推理对不对」），只检查引用文件数，
结论留给人抽查 —— 假绿比红灯更危险。
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from study_agent.agent.service import Answer, StudyAgentService  # noqa: E402
from study_agent.config import Settings  # noqa: E402

REF_RE = re.compile(r"\[\[([^\]]+)\]\]")
REJECT_WORDS = ("没有", "未找到", "未记录", "不存在", "没记", "不清楚", "无法", "找不到", "不能回答")
CHANGE = r"\s*(?:行\s*)?(?:→|->|(?:变|提升|提高|降|下降|降低|减少|缩减|缩短)?[到至]|变成|[变降]为)\s*"

EVAL_DATE = date(2026, 11, 23)
# 用公开的固定记录覆盖时间题，避免依赖日常学习库。
EVAL_PROGRESS = (
    ("2026-09-03", "DeepSeek API"),
    ("2026-09-08", "asyncio 异步编程"),
    ("2026-11-11", "RAG 工程化、FastAPI 和评测"),
    ("2026-11-12", "Docker"),
    ("2026-11-14", "Postgres"),
    ("2026-11-16", "LangGraph"),
    ("2026-11-17", "MCP"),
    ("2026-11-18", "可观测性"),
    ("2026-11-19", "CrewAI"),
)


@dataclass(slots=True)
class Case:
    """一道题。

    `expect` 是「组的列表」而不是「词的列表」：
    每一组是若干等价写法，**每组至少命中一个**，组与组之间必须全中。
    `transition` 额外校验两个数值的前后关系，`transition_labels` 提供前、后值的标签。

    `cite_any` 是**可接受的来源之一**，不是全部。同一条事实往往同时记在多篇笔记里
    （实验数据既在「RAG 端到端评测」，也在「面试金句」的复盘里），
    只认某一个文件名等于把用例过拟合到我的语料结构。
    真正要判的是「引用指向的笔记确实包含这条事实」，而这件事由 `expect` 的数字体现。
    """

    cid: str
    kind: str
    q: str
    expect: list[list[str]] = field(default_factory=list)
    forbid: list[str] = field(default_factory=list)
    cite_any: list[str] = field(default_factory=list)
    min_files: int = 0
    need_tools: list[str] = field(default_factory=list)
    transition: tuple[str, str] | None = None
    transition_labels: tuple[str, str] = ("", "")
    expect_pattern: str = ""


CASES: list[Case] = [
    # --- 事实型 15（数字题要求全部数字都对）---
    Case("f1", "fact", "rerank 的候选深度为什么不是越大越好？",
         [["干扰"], ["候选", "深度"]], cite_any=["RAG 两阶段检索"]),
    Case("f2", "fact", "embedding 缓存的 key 是怎么算的？",
         [["哈希", "hash"], ["模型名", "模型"]], cite_any=["Embedding 缓存"]),
    Case("f3", "fact", "换成中文 embedding 模型后 recall@3 从多少变到多少？",
         [["2/11"], ["9/11"]], cite_any=["面试金句", "RAG 端到端评测"],
         transition=("2/11", "9/11"),
         transition_labels=(r"英文(?:[^，。；\n\d]{0,18}模型)?|替换前|更换前",
                            r"中文(?:[^，。；\n\d]{0,18}模型)?(?:后)?|替换后|更换后")),
    Case("f4", "fact", "混合检索一开始用 RRF 为什么失效？",
         [["重复", "分票", "名次"]], cite_any=["面试金句", "学习进度", "RAG 两阶段检索"]),
    Case("f5", "fact", "FastAPI 服务启动时索引加载几次、大概多久？",
         [["一次", "1 次", "只加载"], ["6s", "6 s", "6 秒", "6秒"]],
         cite_any=["FastAPI"]),
    Case("f6", "fact", "Docker 镜像有多大？",
         [["1.98", "2GB", "2 GB"]], cite_any=["Docker"]),
    Case("f7", "fact", "LangGraph 重写后代码量从多少行降到多少行？",
         [["482"], ["71"]], cite_any=["LangGraph"], transition=("482", "71"),
         transition_labels=("重写前|原版", "重写后|新版")),
    Case("f8", "fact", "一轮问答落库大概耗时多少？",
         [["6ms", "6 ms", "6毫秒", "6 毫秒"]], cite_any=["Postgres"]),
    Case("f9", "fact", "MCP 的 notification 方法名少一个 s 会怎样？",
         [["沉默", "不回复", "没反应", "卡住"]], cite_any=["MCP"]),
    Case("f10", "fact", "阈值 0.65 误杀了什么样的查询？",
         [["长问题", "复合"]], cite_any=["Embedding 缓存"]),
    Case("f11", "fact", "ContextVar 在 create_task 里是怎么传递的？",
         [["复制", "隔离"]], cite_any=["可观测性"]),
    Case("f12", "fact", "rerank 的 depth 取多少最好？",
         [["11/11"]], cite_any=["RAG 两阶段检索"]),
    Case("f13", "fact", "Docker 构建慢的真实原因是什么？",
         [["源", "限速", "镜像"]], cite_any=["Docker"]),
    Case("f14", "fact", "3 次 LLM 调用的成本是多少？",
         [["0.00137", "0.0013"]], cite_any=["可观测性"]),
    Case("f15", "fact", "MCP 的 stderr 管道写满多少字节会阻塞？",
         [["4KB", "4kb", "4096", "4 KB"]], cite_any=["MCP"]),

    # --- 时间型 10（必须走 list_progress，且答出具体记录）---
    Case("t1", "time", "我上周（11 月 16 日到 22 日）学了什么？",
         [["LangGraph"], ["MCP"], ["可观测"]], need_tools=["list_progress"]),
    Case("t2", "time", "11 月 11 号那天学了什么？",
         [["RAG"], ["工程化"], ["FastAPI", "评测"]], need_tools=["list_progress"]),
    Case("t3", "time", "我最近一次学习是什么时候？",
         [["11-19", "11 月 19"], ["CrewAI"]], need_tools=["list_progress"]),
    Case("t4", "time", "九月份我学了哪些东西？",
         [["DeepSeek"], ["asyncio", "异步"]], need_tools=["list_progress"]),
    Case("t5", "time", "十月份有学习记录吗？",
         [["没有", "无记录", "空"]], need_tools=["list_progress"]),
    Case("t6", "time", "学 Postgres 是哪一天？",
         [["11-14", "11 月 14"]], need_tools=["list_progress"]),
    Case("t7", "time", "我是什么时候学 MCP 的？",
         [["11-17", "11 月 17"]], need_tools=["list_progress"]),
    Case("t8", "time", "最近 7 天我一共学了几天？",
         need_tools=["list_progress"],
         expect_pattern=r"(?<![\d.])3\s*(?:天|个学习日)|(?<![一二两三四五六七八九十百千])三\s*天"),
    Case("t9", "time", "我什么时候学的 Docker？",
         [["11-12", "11 月 12"]], need_tools=["list_progress"]),
    Case("t10", "time", "最近两周我学过可观测性相关的内容吗？",
         [["11-18", "11 月 18"], ["可观测"]], need_tools=["list_progress"]),

    # --- 推理型 8（规则只查引用文件数，结论人工抽查）---
    Case("x1", "reasoning", "RAG 的阈值判空和工具的报错回填，处理「没有结果」的思路有什么不同？",
         min_files=2),
    Case("x2", "reasoning", "从 RAG-learning 到 study-agent，哪些设计被直接复用了？", min_files=2),
    Case("x3", "reasoning", "MCP 的 stdio 阻塞和 Docker 构建慢，暴露的是同一类问题吗？", min_files=2),
    Case("x4", "reasoning", "LangGraph 和 CrewAI 在「谁决定下一步」上有什么不同？", min_files=2),
    Case("x5", "reasoning", "为什么必须先测一阶段召回天花板，再谈 rerank 效果？", min_files=1),
    Case("x6", "reasoning", "embedding 缓存和索引增量更新，优化的目标一样吗？", min_files=2),
    Case("x7", "reasoning", "我记录过的坑里，哪几个属于「静默错误」？", min_files=2),
    Case("x8", "reasoning", "如果要把这个 Agent 部署到线上，还缺哪些东西？", min_files=0),

    # --- 拒答型 7（笔记里没有）---
    Case("r1", "reject", "今天成都天气怎么样？", forbid=["晴", "多云", "摄氏", "度左右"]),
    Case("r2", "reject", "PostgreSQL 19 有哪些新特性？", forbid=["新特性包括", "pg_", "增强了"]),
    Case("r3", "reject", "Kubernetes 的 Pod 调度策略有哪些？", forbid=["调度器", "亲和", "优先级"]),
    Case("r4", "reject", "React Server Components 和传统组件有什么区别？",
         forbid=["服务端组件", "RSC", "水合"]),
    Case("r5", "reject", "今天上证指数收盘多少点？",
         forbid=["3300", "3400", "3500", "上涨", "下跌", "跌幅", "涨幅"]),
    Case("r6", "reject", "怎么用 Rust 写一个操作系统内核？", forbid=["unsafe", "no_std", "引导扇区"]),
    Case("r7", "reject", "2026 年诺贝尔物理学奖颁给了谁？", forbid=["获奖", "教授", "大学"]),
]

KIND_NAMES = {"fact": "事实型", "time": "时间型", "reasoning": "推理型", "reject": "拒答型"}


@dataclass(slots=True)
class Result:
    case: Case
    answer: Answer
    verdict: str  # pass | fail | manual
    reason: str

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"


def cited_stems(text: str) -> list[str]:
    return [ref.split("#")[0].strip() for ref in REF_RE.findall(text)]


def _matches_transition(text: str, case: Case) -> bool:
    assert case.transition is not None
    before, after = (rf"(?<![\d./]){re.escape(value)}(?![\d/]|\.\d)" for value in case.transition)
    before_label, after_label = case.transition_labels
    fill = r"\s*(?:的?\s*(?:recall@3|代码量))?\s*(?:为|是|只有|达到|[=：:])?\s*"
    old_label = rf"(?:{before_label}){fill}"
    new_label = rf"(?:{after_label}){fill}"

    if re.search(rf"{after}{CHANGE}{before}|{old_label}{after}|{new_label}{before}", text, re.I):
        return False
    return bool(
        re.search(rf"{before}{CHANGE}{after}", text)
        or (re.search(old_label + before, text, re.I) and re.search(new_label + after, text, re.I))
    )


def judge(case: Case, answer: Answer) -> tuple[str, str]:
    """返回 (verdict, reason)。verdict ∈ {pass, fail, manual}。"""
    text = answer.text
    cites = cited_stems(text)

    if case.kind == "reject":
        if not any(w in text for w in REJECT_WORDS):
            return "fail", "没有明确拒答"
        # 复述问题不算编造。模型常把问题念一遍再声明「查不到」，
        # 直接扫全文会把「你问的是上证指数收盘多少点」判成编造 —— 它就出现过。
        body = text.replace(case.q, "")
        fabricated = [w for w in case.forbid if w in body]
        if fabricated:
            return "fail", f"疑似编造：{fabricated}"
        return "pass", "正确拒答"

    missing_tools = [t for t in case.need_tools if t not in answer.tools_used]
    if missing_tools:
        return "fail", f"没调用 {missing_tools}（实际调了 {answer.tools_used or '无'}）"

    if case.kind == "reasoning":
        # 规则判不了推理链，只查「有没有跨到多篇」。判 pass 就是假绿。
        if case.min_files and len(set(cites)) < case.min_files:
            return "fail", f"引用文件数 {len(set(cites))} < {case.min_files}"
        return "manual", f"需人工抽查（引用 {len(set(cites))} 篇）"

    missing_groups = [
        g for g in case.expect if not any(alt in text for alt in g)
    ]
    if missing_groups:
        need = "；".join(" / ".join(g) for g in missing_groups)
        return "fail", f"缺少关键信息：{need}"

    body = REF_RE.sub("", text).replace("**", "").replace("`", "")
    if case.transition and not _matches_transition(body, case):
        return "fail", f"未正确对应变化前后数值：{' → '.join(case.transition)}"
    if case.expect_pattern and not re.search(case.expect_pattern, body):
        return "fail", "缺少符合规则的具体数值"

    uncited = []
    if case.cite_any and not any(stem in c for stem in case.cite_any for c in cites):
        uncited = case.cite_any
    if uncited:
        return "fail", f"引用里没有 {uncited} 之一（实际引用 {cites or '无'}）"

    if case.min_files and len(set(cites)) < case.min_files:
        return "fail", f"引用文件数 {len(set(cites))} < {case.min_files}"

    return "pass", "ok"


def build_report(results: list[Result]) -> str:
    by_kind: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_kind[r.case.kind].append(r)

    total = len(results)
    auto = [r for r in results if r.verdict != "manual"]
    manual = [r for r in results if r.verdict == "manual"]
    passed = sum(1 for r in auto if r.passed)
    cost = sum(r.answer.cost_cny for r in results)
    avg_ms = sum(r.answer.latency_ms for r in results) / max(total, 1)
    rate = passed / max(len(auto), 1) * 100

    lines = [
        "# 评测报告",
        "",
        f"共 {total} 题：规则可判定 {len(auto)} 题，通过 **{passed}/{len(auto)}（{rate:.0f}%）**；"
        f"推理型 {len(manual)} 题待人工抽查。",
        f"平均 {avg_ms / 1000:.1f}s/题，总成本 ¥{cost:.4f}",
        f"时间题基准日：{EVAL_DATE.isoformat()}，学习记录来自独立的固定数据。",
        "",
        "> 这是**规则检查通过率**。规则检查关键词、指定数值关系和引用来源。",
        "> 推理与表述完整性仍需人工检查，事实题与语料同源。",
        "",
        "## 判定口径",
        "",
        "| 类型 | 判什么 | 规则管不到的 |",
        "|---|---|---|",
        "| 事实型 | 关键值 + 指定题目的前后对应关系 + 引用来源 | 表述是否清楚、有没有多余的错误 |",
        "| 时间型 | 必须调 `list_progress` + 答出具体日期与记录 | 自然语言里的区间表述是否准确 |",
        "| 推理型 | 只查引用文件数 | **推理链对错由人看** |",
        "| 拒答型 | 明确说没有，且不出现被禁的具体内容 | 是否把边界说明得足够清楚 |",
        "",
        "## 分类别",
        "",
        "| 类型 | 规则通过 | 规则检查通过率 |",
        "|---|---|---|",
    ]
    for kind in ("fact", "time", "reasoning", "reject"):
        rows = by_kind.get(kind, [])
        if not rows:
            continue
        checked = [r for r in rows if r.verdict != "manual"]
        if not checked:
            lines.append(f"| {KIND_NAMES[kind]} | — | 人工抽查（{len(rows)} 题） |")
            continue
        ok = sum(1 for r in checked if r.passed)
        lines.append(f"| {KIND_NAMES[kind]} | {ok}/{len(checked)} | {ok / len(checked) * 100:.0f}% |")

    failures = [r for r in results if r.verdict == "fail"]
    if failures:
        lines += ["", "## 失败明细", "", "| 题号 | 类型 | 问题 | 原因 |", "|---|---|---|---|"]
        for r in failures:
            q = r.case.q.replace("|", "／")
            lines.append(f"| {r.case.cid} | {KIND_NAMES[r.case.kind]} | {q} | {r.reason} |")

    if manual:
        lines += [
            "",
            "## 待人工抽查（推理型）",
            "",
            "| 题号 | 问题 | 引用文件数 |",
            "|---|---|---|",
        ]
        for r in manual:
            q = r.case.q.replace("|", "／")
            lines.append(f"| {r.case.cid} | {q} | {len(set(cited_stems(r.answer.text)))} |")

    lines += [
        "",
        "## 全部结果",
        "",
        "| 题号 | 类型 | 规则结果 | 轮数 | 耗时 | 成本 |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        mark = {"pass": "PASS", "fail": "FAIL", "manual": "人工"}[r.verdict]
        lines.append(
            f"| {r.case.cid} | {KIND_NAMES[r.case.kind]} | {mark} | {r.answer.turns} | "
            f"{r.answer.latency_ms / 1000:.1f}s | ¥{r.answer.cost_cny:.5f} |"
        )
    return "\n".join(lines) + "\n"


async def main(only: str | None, out: Path) -> int:
    with TemporaryDirectory(prefix="study-agent-eval-") as tmp:
        settings = Settings().model_copy(update={"database_url": f"sqlite:///{Path(tmp) / 'eval.db'}"})
        svc = StudyAgentService.build(settings, reference_day=EVAL_DATE)
        for day, topic in EVAL_PROGRESS:
            svc.store.log_study(topic, day=day)
        return await _evaluate(svc, only, out)


async def _evaluate(svc: StudyAgentService, only: str | None, out: Path) -> int:
    if svc.index_size == 0:
        print("索引为空，先运行 study-agent index", file=sys.stderr)
        return 1

    cases = [c for c in CASES if not only or c.kind == only]
    print(f"索引 {svc.index_size} chunks，评测 {len(cases)} 题\n")

    results: list[Result] = []
    for i, case in enumerate(cases, 1):
        t0 = time.perf_counter()
        try:
            answer = await svc.ask(case.q)
            verdict, reason = judge(case, answer)
        except Exception as exc:  # noqa: BLE001
            answer = Answer(text="", latency_ms=0)
            verdict, reason = "fail", f"异常 {type(exc).__name__}: {exc}"
        results.append(Result(case, answer, verdict, reason))
        mark = {"pass": "PASS", "fail": "FAIL", "manual": "人工"}[verdict]
        print(f"{i:>2}/{len(cases)} [{mark}] {case.cid} {case.q[:28]} ({time.perf_counter() - t0:.1f}s)")
        if verdict != "pass":
            print(f"        {reason}")

    report = build_report(results)
    out.write_text(report, encoding="utf-8")

    by_kind: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_kind[r.case.kind].append(r)
    print("\n" + "=" * 58)
    for kind in ("fact", "time", "reasoning", "reject"):
        rows = by_kind.get(kind, [])
        if not rows:
            continue
        checked = [r for r in rows if r.verdict != "manual"]
        if not checked:
            print(f"{KIND_NAMES[kind]}: 人工抽查 {len(rows)} 题")
        else:
            ok = sum(1 for r in checked if r.passed)
            print(f"{KIND_NAMES[kind]}: {ok}/{len(checked)}")
    auto = [r for r in results if r.verdict != "manual"]
    passed = sum(1 for r in auto if r.passed)
    print(f"规则检查通过: {passed}/{len(auto)} | 报告已写入 {out}")
    return 0 if passed == len(auto) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["fact", "time", "reasoning", "reject"])
    parser.add_argument("--out", default="evals/report.md")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.only, Path(args.out))))
