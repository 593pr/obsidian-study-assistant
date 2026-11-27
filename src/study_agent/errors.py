"""错误体系。

分层的意义：调用方不想逐个 except，只要 `except StudyAgentError` 就能兜住；
但重试逻辑必须能区分「等一会儿可能好」和「再试一百次也一样」。
"""
#from __future__ import annotations 让所有类型注解变成字符串、延迟求值，而不是立即解析，但是不改变执行逻辑
from __future__ import annotations


class StudyAgentError(Exception):
    """本模块所有异常的基类。"""


# 配置 
class ConfigError(StudyAgentError):
    """配置缺失或不合法，属于启动期错误，不应该在请求处理中抛出。"""


# LLM / 外部调用 
class RetryableError(StudyAgentError):
    """瞬时故障：超时、429 限流、500/502/503/504。稍后重试可能成功。"""
    #500/502/503/504，它们代表服务器端出了问题，而不是你的请求本身有错
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class PermanentError(StudyAgentError):
    """永久故障：400/401/403/404、参数不合法。重试只会浪费配额。"""
    #400/401/403/404，它们代表请求本身有问题，而不是服务器端出了问题
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# 检索 
class EmptyRetrievalError(StudyAgentError):
    """召回结果为空，或最高分低于阈值。

    注意：这不是「出错」，是「没有依据」。上层应该降级成「笔记里没有」，
    而不是把空上下文丢给 LLM 让它自由发挥。
    """

    def __init__(self, query: str, best_score: float | None = None) -> None:
        msg = f"检索不到与「{query}」相关的内容"
        if best_score is not None:
            msg += f"（最高分 {best_score:.3f}）"
        super().__init__(msg)
        self.query = query
        self.best_score = best_score


class IndexBuildError(StudyAgentError):
    """建索引失败：语料缺失、向量写入失败、索引目录损坏。"""


# 工具
class ToolError(StudyAgentError):
    """工具层错误的基类。工具报错要能被回填给模型，而不是直接 500。"""

    def __init__(self, message: str, tool: str = "") -> None:
        super().__init__(message)
        self.tool = tool


class ToolNotFoundError(ToolError):
    """模型要求了不存在的工具——通常是 prompt 或 schema 没同步。"""


class ToolExecutionError(ToolError):
    """工具执行中抛错：参数不合法、文件没权限、外部依赖挂了。"""


class ToolRejectedError(ToolError):
    """工具主动拒绝执行：例如路径越界、写操作未通过校验。

    和 ToolExecutionError 的区别是：这不是意外，是我们主动拦截的。
    """


# 循环 / 预算
class MaxTurnsExceededError(StudyAgentError):
    """Agent 循环超限。直接返回一句「抱歉」是坏实践，必须显式抛出。"""

    def __init__(self, max_turns: int) -> None:
        super().__init__(f"超过最大轮数 {max_turns}，可能存在工具调用死循环")
        self.max_turns = max_turns


class BudgetExceededError(StudyAgentError):
    """token / 成本超出预算。防止一次长会话烧掉整月额度。"""

    def __init__(self, spent: float, budget: float) -> None:
        super().__init__(f"成本 {spent:.4f} 元已超出预算 {budget:.4f} 元")
        self.spent = spent
        self.budget = budget
