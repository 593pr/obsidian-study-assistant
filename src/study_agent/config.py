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

    env: Literal["dev", "prod"] = "dev"

    vault_path: Path = Path("./my-vault")
    progress_file: str = "进度追踪/学习进度.md"

    index_dir: Path = Path("./cache/index")
    embed_model: str = "BAAI/bge-small-zh-v1.5"

    chunk_size: int = 400
    chunk_overlap: int = 80
    top_k_recall: int = 20
    top_k_final: int = 5
    min_similarity: float = 0.55

    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = Field(default="", validation_alias="DEEPSEEK_API_KEY")
    llm_timeout: float = 30.0

    assistant_domain: str = (
        "服务对象是正在准备 AI Agent 实习面试的开发者，"
        "笔记库里有 RAG、LangGraph、MCP、Docker、Postgres 等主题的学习记录。"
    )

    database_url: str = "sqlite:///./cache/study.db"

    max_turns: int = 8
    summary_trigger_turns: int = 6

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
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def validate_ready(self) -> None:
        if not self.vault_path.exists():
            raise ConfigError(f"VAULT_PATH 不存在：{self.vault_path.resolve()}")
        if not self.vault_path.is_dir():
            raise ConfigError(f"VAULT_PATH 不是目录：{self.vault_path.resolve()}")
        if not self.llm_api_key:
            if self.is_prod:
                raise ConfigError("prod 环境必须提供 DEEPSEEK_API_KEY")
            return
        if not self.llm_api_key.startswith("sk-"):
            raise ConfigError("DEEPSEEK_API_KEY 形态异常（应以 sk- 开头）")

@lru_cache
def get_settings() -> Settings:
    return Settings()
