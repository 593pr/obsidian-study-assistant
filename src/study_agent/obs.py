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
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info).replace("\n", " | ")
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(path: str | Path, level: int = logging.INFO) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("study_agent")
    lg.setLevel(level)
    lg.propagate = False

    if lg.handlers:
        return
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    lg.addHandler(handler)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
    lg.addHandler(console)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"study_agent.{name}")


@contextmanager
def timed(log: logging.Logger, event: str, **fields) -> Iterator[None]:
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
        finally:
            _request_cost.reset(token)


_request_cost: contextvars.ContextVar[RequestCost | None] = contextvars.ContextVar(
    "request_cost", default=None
)


def record_request_cost(cny: float) -> None:
    meter = _request_cost.get()
    if meter is not None:
        meter.cny += cny


def cost_cny(model: str, usage: Usage) -> float:
    price = PRICING[model]
    return (
        usage.input_hit * price["input_hit"]
        + usage.input_miss * price["input_miss"]
        + usage.output * price["output"]
    ) / 1_000_000
