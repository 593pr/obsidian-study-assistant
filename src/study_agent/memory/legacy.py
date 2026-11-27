"""把已有的 `学习进度.md` 表格导入 `study_log`。

为什么非做不可：这个工具出现之前，用户已经有 20 天的学习记录躺在 markdown 表格里。
不导进来的话，「我上周学了什么」查不到任何东西 —— 工具从第一天起就是空的，
没人会继续用一个空工具。**历史数据能迁移，是「自用产品」和「演示 demo」的区别。**

解析策略偏保守：认不出来的行直接跳过并计数，不猜。
表格里有 `<br>` 换行和可能的格式噪音，猜错的代价是把错误数据写进档案。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..obs import get_logger
from .store import MemoryStore

logger = get_logger("legacy")

# 匹配日期的正则，YYYY-MM-DD，写死了
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# 表格里的换行标签、多余空白
_NOISE_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)


@dataclass(slots=True)
class ImportStats:
    rows: int = 0  # 表格里像数据的行
    # 实际导入的条数
    imported: int = 0
    # 重复的条数（同一主题同一问题）
    duplicates: int = 0
    # 跳过的条数（不符合格式的行）
    skipped: int = 0
    # 时间跨度
    earliest: str = ""
    latest: str = ""

    def summary(self) -> str:
        span = f"{self.earliest} ~ {self.latest}" if self.earliest else "无"
        return (
            f"扫描 {self.rows} 行，导入 {self.imported} 条，"
            f"重复 {self.duplicates} 条，跳过 {self.skipped} 条 | 时间跨度 {span}"
        )

# 清理文本：移除换行标签和多余空白
def _clean(text: str) -> str:
    return _NOISE_RE.sub("；", text).strip().strip("|").strip()

# 导入进度表格
def import_progress(store: MemoryStore, md_path: Path, *, dry_run: bool = False) -> ImportStats:
    if not md_path.exists():
        raise FileNotFoundError(f"找不到进度文件：{md_path}")

    #存在就开始解析表格，逐行读，只处理以 | 开头的行，也就是表格行
    stats = ImportStats()
    for raw in md_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            continue

        #把表格行用“|”拆成单元格，去掉首尾空白
        cells = [c.strip() for c in line.strip("|").split("|")]

        #如果单元格数少于 5 个，说明不是有效数据行，跳过
        if len(cells) < 5:
            stats.skipped += 1
            continue

        #第一列是日期，必须符合 YYYY-MM-DD 格式，否则跳过。
        day = cells[0]
        if not _DAY_RE.match(day):
            continue  # 表头、分隔行
        stats.rows += 1

        #第二列是阶段，第三列是模块，第四列是问题描述，第五列是学习时长（分钟），第六列是自评信心值（1-5）。
        stage, module, detail = cells[1], cells[2], cells[3]
        #如果学习时长不是纯数字，就设为 None，如果是“40分钟”这种带单位的，就会被判定为 None，用户需要手动修正。
        minutes = int(cells[4]) if cells[4].isdigit() else None
        confidence = None
        #如果置信度存在且是 1-5 的数字，就取它，否则设为 None。
        if len(cells) > 5 and cells[5].isdigit():
            value = int(cells[5])
            confidence = value if 1 <= value <= 5 else None

        topic = _clean(module) or _clean(stage)
        if not topic:
            stats.skipped += 1
            continue

        detail_text = _clean(detail)[:200]

        #只统计，不写入数据库
        if dry_run:
            stats.imported += 1
            continue

        #真正写入数据库，调用 store.log_study()，返回是否创建了新条目。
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
