"""持久化：会话、消息、学习档案。SQLite，零配置。

为什么学习档案不用向量库：
「我上周学了什么」「哪些概念我标了 3 分」这类问题，向量检索对时间和数值几乎无感 ——
8 月和 11 月的笔记余弦相似度都是 0.7x，排序基本随机。
时间过滤是 `WHERE day >= ?`，数值比较是 `WHERE confidence <= 3`，SQL 精确且可解释。

会话摘要单独存一列，是因为它覆盖的范围要能对上「已经压缩到第几条消息」，
否则重启之后会把摘要过的那段重新压一遍。
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

from ..errors import ConfigError
from ..obs import get_logger

logger = get_logger("memory")


#先创建会话表（一行=一次对话），在创建消息表（一行=一条对话消息），再创建学习日志表（一行=一次学习记录），最后创建弱点表（一行=一个错题）
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    last_active  TEXT NOT NULL,
    summary      TEXT NOT NULL DEFAULT '',
    summary_upto INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'system')),
    content    TEXT NOT NULL,
    tool_calls TEXT,
    created_at TEXT NOT NULL,
    latency_ms INTEGER,
    cost       REAL
);
--建立索引，加速按会话和消息 ID 查询
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS study_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    day        TEXT NOT NULL,
    topic      TEXT NOT NULL,
    detail     TEXT NOT NULL DEFAULT '',
    minutes    INTEGER,
    confidence INTEGER CHECK (confidence IS NULL OR confidence BETWEEN 1 AND 5),
    created_at TEXT NOT NULL,
    -- 约束：同一天同一个主题只能写一次
    UNIQUE (day, topic)
);
CREATE INDEX IF NOT EXISTS idx_study_day ON study_log(day);

CREATE TABLE IF NOT EXISTS weak_points (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    topic     TEXT NOT NULL,
    question  TEXT NOT NULL,
    wrong_at  TEXT NOT NULL,
    resolved  INTEGER NOT NULL DEFAULT 0,
    UNIQUE (topic, question)
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


_TOPIC_NOISE = re.compile(r"[\s，。、,.;；:：!！?？\-_—/\\()（）\[\]【】]+")
TOPIC_SIMILARITY = 0.62


def _norm_topic(text: str) -> str:
    #把文本转成小写，去掉标点和空白字符，方便做近似匹配。
    return _TOPIC_NOISE.sub("", (text or "").lower())


def same_topic(a: str, b: str) -> bool:
    """判断两个学习主题是不是同一件事。

    只靠 UNIQUE(day, topic) 是不够的：约束是**字符串**精确匹配，
    而 LLM 每次提取的措辞都会变 ——「SSE 流式」和「SSE 流式输出」在数据库眼里是两条，
    实际是同一个学习动作。验证脚本就是这么抓到重复写入的。

    这里用「归一化后包含 + 相似度」兜住措辞差异。代价是可能误判两个真的不同的主题，
    所以阈值取得比较高（0.62）——宁可漏判（多写一条），也不要误判（丢掉一条真实记录）。
    """
    #same_topic 三层判断：
    #完全一样 → 是；
    #一个包含另一个 → 是（「SSE流式」包含在「SSE流式输出」里）；
    #相似度 ≥ 0.62 → 是（SequenceMatcher 算字符相似比例）。
    na, nb = _norm_topic(a), _norm_topic(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    return SequenceMatcher(None, na, nb).ratio() >= TOPIC_SIMILARITY


@dataclass(slots=True)
class LogOutcome:
    created: bool
    existing_topic: str = ""
    reason: str = ""  # exact | similar

#把 sqlite:/// 开头的 DATABASE_URL 转成 Path("./cache/study.db")，方便后续直接用 Path 读写 SQLite 文件。
def resolve_sqlite_path(url: str) -> Path:
    """`sqlite:///./cache/study.db` → Path("./cache/study.db")。"""
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        raise ConfigError(
            f"当前只支持 sqlite:/// 开头的 DATABASE_URL，收到：{url[:20]}... "
            "Postgres 后端尚未实现，别在配置里写一个跑不起来的地址"
        )
    return Path(url[len(prefix):])

#把数据库里的一行，转成模型能吃的消息字典
@dataclass(slots=True)
class Message:
    id: int
    role: str
    content: str
    tool_calls: list[dict] | None
    created_at: str

    def to_llm(self) -> dict:
        if self.role == "assistant" and self.tool_calls:
            return {"role": "assistant", "content": self.content or "", "tool_calls": self.tool_calls}
        if self.role == "tool":
            return {"role": "tool", "content": self.content}
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class StudyEntry:
    day: str
    topic: str
    detail: str
    minutes: int | None
    confidence: int | None

    def line(self) -> str:
        bits = [f"{self.day} · {self.topic}"]
        if self.minutes:
            bits.append(f"{self.minutes} 分钟")
        if self.confidence:
            bits.append(f"自评 {self.confidence}/5")
        if self.detail:
            bits.append(self.detail)
        return " | ".join(bits)


@dataclass(slots=True)
class WeakPoint:
    topic: str
    question: str
    wrong_at: str


class MemoryStore:
    def __init__(self, database_url: str) -> None:
        self.path = resolve_sqlite_path(database_url)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()



    #每次操作数据库时都新开连接，没有连接池
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        # 让查询结果可以像字典一样按列名取值
        conn.row_factory = sqlite3.Row
        # 让外键约束生效，否则 messages.session_id 的 ON DELETE CASCADE 不会触发
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    # 会话 
    #传了 session_id 且数据库里有 → 更新时间，返回它。
    #没传 → 随机生成 12 位 id，建新会话。
    #传了但数据库里没有 → 也用这个 id 建一个新会话
    def get_or_create_session(self, session_id: str | None = None) -> str:
        with self._conn() as conn:
            if session_id:
                row = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
                if row:
                    conn.execute(
                        "UPDATE sessions SET last_active = ? WHERE id = ?", (_now(), session_id)
                    )
                    return session_id
            sid = session_id or uuid.uuid4().hex[:12]
            conn.execute(
                "INSERT INTO sessions (id, created_at, last_active) VALUES (?, ?, ?)",
                (sid, _now(), _now()),
            )
            return sid

    # 获取会话摘要和最后压缩到哪条消息
    def get_summary(self, session_id: str) -> tuple[str, int]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT summary, summary_upto FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return (row["summary"], row["summary_upto"]) if row else ("", 0)
    
    # 更新会话摘要和最后压缩到哪条消息
    def set_summary(self, session_id: str, summary: str, upto: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE sessions SET summary = ?, summary_upto = ? WHERE id = ?",
                (summary, upto, session_id),
            )

    # 插入一条消息，返回它的自增 ID同时会更新会话的 last_active。
    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict] | None = None,
        latency_ms: int | None = None,
        cost: float | None = None,
    ) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, created_at, latency_ms, cost)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    content,
                    json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None,
                    _now(),
                    latency_ms,
                    cost,
                ),
            )
            conn.execute("UPDATE sessions SET last_active = ? WHERE id = ?", (_now(), session_id))
            return int(cur.lastrowid or 0)

    # 获取某个会话的消息列表，按 id 升序排列。可选 after_id 只取比它大的消息，方便增量拉取。
    def get_messages(self, session_id: str, after_id: int = 0) -> list[Message]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, role, content, tool_calls, created_at FROM messages"
                " WHERE session_id = ? AND id > ? ORDER BY id",
                (session_id, after_id),
            ).fetchall()
        return [
            Message(
                id=r["id"],
                role=r["role"],
                content=r["content"],
                tool_calls=json.loads(r["tool_calls"]) if r["tool_calls"] else None,
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # 获取某个会话的最后一条消息 ID，没消息就返回 0
    def last_message_id(self, session_id: str) -> int:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(id) AS m FROM messages WHERE session_id = ?", (session_id,)
            ).fetchone()
        return int(row["m"] or 0)

    # 计算某个会话的总花费，没消息就返回 0.0
    def session_cost(self, session_id: str) -> float:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost), 0) AS c FROM messages WHERE session_id = ?", (session_id,)
            ).fetchone()
        return float(row["c"] or 0.0)

    # 写学习记录
    def log_study(
        self,
        topic: str,
        detail: str = "",
        minutes: int | None = None,
        confidence: int | None = None,
        day: str | None = None,
    ) -> LogOutcome:
        """写一条学习记录。

        两道去重：
        1. 应用层近似判定 —— 同一主题换个说法（「SSE 流式」/「SSE 流式输出」）也算重复
        2. 数据库 UNIQUE 约束 —— 兜住并发和完全相同的重试
        """
        day = day or date.today().isoformat()

        with self._conn() as conn:
            rows = conn.execute("SELECT topic FROM study_log WHERE day = ?", (day,)).fetchall()
            for row in rows:
                if same_topic(row["topic"], topic):
                    logger.info(
                        "study.duplicate",
                        extra={"fields": {"day": day, "new": topic, "old": row["topic"]}},
                    )
                    return LogOutcome(False, row["topic"], "similar")
            try:
                conn.execute(
                    "INSERT INTO study_log (day, topic, detail, minutes, confidence, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (day, topic, detail, minutes, confidence, _now()),
                )
            except sqlite3.IntegrityError:
                return LogOutcome(False, topic, "exact")
        return LogOutcome(True)

    # 补充或修正已有记录。只改显式传入的字段，返回实际变化的字段名。
    def update_study(
        self,
        day: str,
        topic: str,
        *,
        minutes: int | None = None,
        confidence: int | None = None,
    ) -> list[str]:
        """补充已有学习记录的时长/自评。

        与 log_study 的去重配合：重复写入被挡下后，用这里把缺失的字段补上。
        没有显式传入的字段保持原值，不会被清空。
        """
        if minutes is None and confidence is None:
            return []

        with self._conn() as conn:
            row = conn.execute(
                "SELECT minutes, confidence FROM study_log WHERE day = ? AND topic = ?",
                (day, topic),
            ).fetchone()
            if row is None:
                return []

            changed: list[str] = []
            if minutes is not None and minutes != row["minutes"]:
                changed.append("minutes")
            if confidence is not None and confidence != row["confidence"]:
                changed.append("confidence")
            if not changed:
                return []

            sets = ", ".join(f"{name} = ?" for name in changed)
            values = [minutes if name == "minutes" else confidence for name in changed]
            conn.execute(
                f"UPDATE study_log SET {sets} WHERE day = ? AND topic = ?",
                (*values, day, topic),
            )
            return changed

    #查某个日期区间的学习记录，按 day 升序、id 升序排列。返回 StudyEntry 列表。
    def study_between(self, start: str, end: str) -> list[StudyEntry]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT day, topic, detail, minutes, confidence FROM study_log"
                " WHERE day >= ? AND day <= ? ORDER BY day, id",
                (start, end),
            ).fetchall()
        return [
            StudyEntry(
                day=r["day"],
                topic=r["topic"],
                detail=r["detail"],
                minutes=r["minutes"],
                confidence=r["confidence"],
            )
            for r in rows
        ]

    # 最近几天的学习记录，默认 7 天（包含今天）。返回 StudyEntry 列表。
    def recent_study(self, days: int = 7, today: date | None = None) -> list[StudyEntry]:
        end = today or date.today()
        start = end - timedelta(days=days - 1)
        # SQLite 里 day 存成可比较的 ISO 文本，直接用字符串范围比较
        return self.study_between(start.isoformat(), end.isoformat())

    # 未解决的薄弱点，最近的在前。出题时要的是「主题 + 具体卡点」，不只是主题名。
    def weak_points(self, limit: int = 5) -> list[WeakPoint]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT topic, question, wrong_at FROM weak_points"
                " WHERE resolved = 0 ORDER BY wrong_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            WeakPoint(topic=r["topic"], question=r["question"], wrong_at=r["wrong_at"])
            for r in rows
        ]

    # 查找未解决的弱点，按数量降序排列，返回主题列表。默认 5 个。
    def weak_topics(self, limit: int = 5) -> list[str]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT topic, COUNT(*) AS n FROM weak_points WHERE resolved = 0"
                " GROUP BY topic ORDER BY n DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [r["topic"] for r in rows]

    # 增加一个新的薄弱点，返回是否成功。重复的（同一主题同一问题）不会插入。
    def add_weak_point(self, topic: str, question: str) -> bool:
        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO weak_points (topic, question, wrong_at) VALUES (?, ?, ?)",
                    (topic, question, _now()),
                )
            return True
        except sqlite3.IntegrityError:
            return False
