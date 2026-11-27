"""可观测性：trace id 贯穿 + 结构化日志 + token 成本。

三点设计：
1. trace id 用 ContextVar 承载，asyncio 里每个请求自动隔离，不用手动传参。
2. 日志一行一个 JSON，方便 grep / 后续灌进任何分析工具。
3. 成本按 token 分类计价，价格表缺失时抛 KeyError —— 计量错误必须响亮地失败。
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_tid: contextvars.ContextVar[str] = contextvars.ContextVar("tid", default="-")

# 元 / 百万 token。价格变动只改这里。
# 按 2025 年 DeepSeek 官方标准价填写；缓存命中价约为未命中的 1/4~1/50，各模型不同。
PRICING: dict[str, dict[str, float]] = {
    "deepseek-chat": {"input_miss": 2.0, "input_hit": 0.5, "output": 8.0},
    "deepseek-reasoner": {"input_miss": 4.0, "input_hit": 1.0, "output": 16.0},
}


def new_trace() -> str:
    tid = uuid.uuid4().hex[:12]
    _tid.set(tid)
    return tid


def get_trace_id() -> str:
    return _tid.get()

#目前没有使用，可以考虑后续接入OpenTelemetry
#OpenTelemetry（常缩写为 OTel）是一个开源、供应商中立的可观测性框架和工具包，核心目标是统一遥测数据（链路、指标、日志）的生成、采集和导出方式，让你在切换后端监控工具时无需修改业务代码。
def bind_trace(tid: str) -> contextvars.Token:
    return _tid.set(tid)


def reset_trace(token: contextvars.Token) -> None:
    _tid.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created))
            + f".{int(record.msecs):03d}",
            "level": record.levelname,
            "tid": _tid.get(),
            "event": record.getMessage(),
        }
        #上限保护：字段名拼错时会静默丢字段，所以单元测试里断言了关键字段是否存在
        #调用方可以通过 logger.info("msg", extra={"fields": {...}}) 传入自定义业务字段
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info).replace("\n", " | ")
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(path: str | Path, level: int = logging.INFO) -> None:
    """给 `study_agent` 这个 logger 挂一个 jsonl handler。重复调用不会重复挂。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("study_agent")
    lg.setLevel(level)
    #阻止日志向父 logger 传播
    lg.propagate = False

    if lg.handlers:
        return
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    lg.addHandler(handler)

    #控制台handler，方便开发调试
    #StreamHandler默认输出到 sys.stderr
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
    lg.addHandler(console)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"study_agent.{name}")


@contextmanager
def timed(log: logging.Logger, event: str, **fields) -> Iterator[None]:
    """给一段代码计时。成功记 info，失败记 error（异常也重新抛出）。"""
    t0 = time.perf_counter()
    try:
        yield
    except Exception:
        ms = int((time.perf_counter() - t0) * 1000)
        log.error(f"{event}.error", exc_info=True, extra={"fields": {**fields, "ms": ms}})
        raise
    else:
        ms = int((time.perf_counter() - t0) * 1000)
        log.info(event, extra={"fields": {**fields, "ms": ms}})


@dataclass(slots=True)
class Usage:
    input_hit: int = 0
    input_miss: int = 0
    output: int = 0

    @property
    def total(self) -> int:
        return self.input_hit + self.input_miss + self.output

    def as_fields(self) -> dict[str, int]:
        return {
            "tok_hit": self.input_hit,
            "tok_miss": self.input_miss,
            "tok_out": self.output,
        }


@dataclass(slots=True)
class RequestCost:
    cny: float = 0.0

    @contextmanager
    def capture(self) -> Iterator[None]:
        token = _request_cost.set(self)
        try:
            yield
        #无论正常结束还是异常，都把 ContextVar 恢复到设置前的值
        finally:
            _request_cost.reset(token)


# LangGraph 子任务复制上下文，同一请求的节点需要共用一份计量对象。
_request_cost: contextvars.ContextVar[RequestCost | None] = contextvars.ContextVar(
    "request_cost", default=None
)


def record_request_cost(cny: float) -> None:
    meter = _request_cost.get()
    if meter is not None:
        meter.cny += cny


def cost_cny(model: str, usage: Usage) -> float:
    """按模型计价，单位元。

    模型名不在价格表里时抛 KeyError，不返回 0 —— 静默的 0 会让人以为「很便宜」，
    实际是计量根本没生效。价格表和实际调用的模型名必须对得上。
    """
    price = PRICING[model]
    return (
        usage.input_hit * price["input_hit"]
        + usage.input_miss * price["input_miss"]
        + usage.output * price["output"]
    ) / 1_000_000
