"""配置：全部外置，代码里不出现魔法数字和硬编码路径。

优先级：环境变量 > .env > 这里的默认值。
生产环境（ENV=prod）启动时会强制校验必要项，dev 下允许缺 API key，方便跑单元测试。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- 环境 ---
    env: Literal["dev", "prod"] = "dev"

    # --- 语料 ---
    vault_path: Path = Path("./my-vault")
    progress_file: str = "进度追踪/学习进度.md"

    # --- 索引 ---
    index_dir: Path = Path("./cache/index")
    embed_model: str = "BAAI/bge-small-zh-v1.5"

    # --- 检索 ---
    # 没有 rerank：当前语料规模下瓶颈是召回不是排序，见 README 第 4 节
    chunk_size: int = 400
    chunk_overlap: int = 80
    top_k_recall: int = 20
    top_k_final: int = 5
    min_similarity: float = 0.55

    # --- LLM ---
    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = Field(default="", validation_alias="DEEPSEEK_API_KEY")
    llm_timeout: float = 30.0

    # --- 持久化 ---
    # 默认 SQLite：clone 下来不用装任何东西就能跑。
    # 填 postgresql://... 则自动切到 Postgres（schema 一致，代码不分叉）。
    database_url: str = "sqlite:///./cache/study.db"

    # --- 上下文 ---
    max_turns: int = 8
    summary_trigger_turns: int = 6

    # --- 日志 ---
    log_path: Path = Path("./cache/run.jsonl")

    @property
    def is_prod(self) -> bool:
        return self.env == "prod"

    @property
    def progress_path(self) -> Path:
        return self.vault_path / self.progress_file

    @field_validator("database_url", mode="before")
    @classmethod
    def _fallback_db(cls, v: str | None) -> str:
        # .env 里写 `DATABASE_URL=`（空值）会覆盖默认值。
        # 空字符串不是「没配置」，是「配了个空」，这里统一兜回默认。
        return v or "sqlite:///./cache/study.db"

    @field_validator("chunk_size")
    @classmethod
    def _positive_chunk(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("chunk_size 必须为正数")
        return v

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap({self.chunk_overlap}) 必须小于 chunk_size({self.chunk_size})，"
                "否则切块会原地打转"
            )
        if self.top_k_final > self.top_k_recall:
            raise ValueError("top_k_final 不能大于 top_k_recall：精排只能从召回结果里选")
        if self.llm_timeout <= 0:
            raise ValueError("llm_timeout 必须为正数")
        return self

    def ensure_dirs(self) -> None:
        """启动时建好产物目录，避免运行到一半才发现路径不存在。"""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def validate_ready(self) -> None:
        """启动自检。爆在最前面，比请求进来才 500 好。"""
        if not self.vault_path.exists():
            raise ConfigError(f"VAULT_PATH 不存在：{self.vault_path.resolve()}")
        if not self.vault_path.is_dir():
            raise ConfigError(f"VAULT_PATH 不是目录：{self.vault_path.resolve()}")
        if not self.llm_api_key:
            if self.is_prod:
                raise ConfigError("prod 环境必须提供 DEEPSEEK_API_KEY")
            return
        if not self.llm_api_key.startswith("sk-"):
            # 不打印 key 本身，只说形态不对
            raise ConfigError("DEEPSEEK_API_KEY 形态异常（应以 sk- 开头）")


@lru_cache
def get_settings() -> Settings:
    return Settings()
