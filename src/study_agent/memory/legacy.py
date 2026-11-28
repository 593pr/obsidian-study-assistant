from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..obs import get_logger
from .store import MemoryStore

logger = get_logger("legacy")

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NOISE_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


@dataclass(slots=True)
class ImportStats:
    rows: int = 0
    imported: int = 0
    duplicates: int = 0
    skipped: int = 0
    earliest: str = ""
    latest: str = ""

    def summary(self) -> str:
        span = f"{self.earliest} ~ {self.latest}" if self.earliest else "无"
        return (
            f"扫描 {self.rows} 行，导入 {self.imported} 条，"
            f"重复 {self.duplicates} 条，跳过 {self.skipped} 条 | 时间跨度 {span}"
        )

def _clean(text: str) -> str:
    return _NOISE_RE.sub("；", text).strip().strip("|").strip()

def import_progress(store: MemoryStore, md_path: Path, *, dry_run: bool = False) -> ImportStats:
    if not md_path.exists():
        raise FileNotFoundError(f"找不到进度文件：{md_path}")

    stats = ImportStats()
    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]

        if len(cells) < 5:
            stats.skipped += 1
            continue

        day = cells[0]
        if not _DAY_RE.match(day):
            continue
        stats.rows += 1

        stage, module, detail = cells[1], cells[2], cells[3]
        minutes = int(cells[4]) if cells[4].isdigit() else None
        confidence = None
        if len(cells) > 5 and cells[5].isdigit():
            value = int(cells[5])
            confidence = value if 1 <= value <= 5 else None

        topic = _clean(module) or _clean(stage)
        if not topic:
            stats.skipped += 1
            continue

        detail_text = _clean(detail)[:200]

        if dry_run:
            stats.imported += 1
            continue

        outcome = store.log_study(
            topic=topic, detail=detail_text, minutes=minutes, confidence=confidence, day=day
        )
        if outcome.created:
            stats.imported += 1
        else:
            stats.duplicates += 1

        stats.earliest = min(stats.earliest or day, day)
        stats.latest = max(stats.latest or day, day)

    logger.info(
        "legacy.import",
        extra={"fields": {
            "rows": stats.rows, "imported": stats.imported,
            "duplicates": stats.duplicates, "skipped": stats.skipped,
        }},
    )
    return stats
