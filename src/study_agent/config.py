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
    #BaseSettings 是 pydantic_settings 提供的基类，专门用于配置管理。
    # 继承它之后，类的字段会自动从环境变量和 .env 文件中读取值，并做类型校验。
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        #遇到未在类中声明的额外字段时忽略，不报错（适合环境变量很多的情况
        case_sensitive=False,
        #环境变量名不区分大小写
    )

    # 环境 
    env: Literal["dev", "prod"] = "dev"

    # 语料
    vault_path: Path = Path("./my-vault")
    progress_file: str = "进度追踪/学习进度.md"

    # 索引 
    index_dir: Path = Path("./cache/index")
    embed_model: str = "BAAI/bge-small-zh-v1.5"

    # 检索 
    # 没有 rerank：当前语料规模下瓶颈是召回不是排序，见 README 第 4 节
    chunk_size: int = 400
    chunk_overlap: int = 80
    #top_k_recall是召回深度
    top_k_recall: int = 20
    #这是最终返回的条数
    top_k_final: int = 5
    min_similarity: float = 0.55

    # LLM 
    llm_model: str = "deepseek-chat"
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = Field(default="", validation_alias="DEEPSEEK_API_KEY")
    llm_timeout: float = 30.0

    # 助手
    # 说明「谁在用、笔记库大概是什么主题」。换领域只改这个配置，不用动提示词代码；
    # 留空则退化为通用学习助手。
    assistant_domain: str = (
        "服务对象是正在准备 AI Agent 实习面试的开发者，"
        "笔记库里有 RAG、LangGraph、MCP、Docker、Postgres 等主题的学习记录。"
    )

    # 持久化
    # 默认 SQLite：clone 下来不用装任何东西就能跑。
    # 填 postgresql://... 则自动切到 Postgres（schema 一致，代码不分叉）。
    database_url: str = "sqlite:///./cache/study.db"

    # 上下文 
    max_turns: int = 8
    summary_trigger_turns: int = 6

    # 日志 
    log_path: Path = Path("./cache/run.jsonl")

    #只读计算属性（property），用 @property 装饰器把方法变成属性
    @property
    def is_prod(self) -> bool:
        return self.env == "prod"

    @property
    def progress_path(self) -> Path:
        return self.vault_path / self.progress_file

    # 校验器
    @field_validator("database_url", mode="before")
    @classmethod
    #为数据库的连接地址兜底，为空就返回默认的地址
    #v这个参数的值可能是 str，也可能是 None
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

    #@model_validator（注意不是 field_validator）作用于整个模型，可以同时访问多个字段。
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
        #parents=True：递归创建父目录，路径中缺失的各级目录都会一并创建
        #exist_ok=True：目录已存在时不报错
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def validate_ready(self) -> None:
        """启动自检。爆在最前面，比请求进来才 500 好。"""
        #.resolve() 把路径转成绝对路径后再输出，报错信息更直观，方便定位。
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

#@lru_cache 装饰器让函数结果被缓存：第一次调用时执行 Settings()，后续调用直接返回缓存实例
#整个应用共享同一份配置对象，避免重复读取 .env、重复执行校验。
@lru_cache
def get_settings() -> Settings:
    return Settings()
