from __future__ import annotations


class StudyAgentError(Exception):
    pass


class ConfigError(StudyAgentError):
    pass


class RetryableError(StudyAgentError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class PermanentError(StudyAgentError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EmptyRetrievalError(StudyAgentError):

    def __init__(self, query: str, best_score: float | None = None) -> None:
        msg = f"检索不到与「{query}」相关的内容"
        if best_score is not None:
            msg += f"（最高分 {best_score:.3f}）"
        super().__init__(msg)
        self.query = query
        self.best_score = best_score


class IndexBuildError(StudyAgentError):
    pass


class ToolError(StudyAgentError):

    def __init__(self, message: str, tool: str = "") -> None:
        super().__init__(message)
        self.tool = tool


class ToolNotFoundError(ToolError):
    pass


class ToolExecutionError(ToolError):
    pass


class ToolRejectedError(ToolError):
    pass


class MaxTurnsExceededError(StudyAgentError):

    def __init__(self, max_turns: int) -> None:
        super().__init__(f"超过最大轮数 {max_turns}，可能存在工具调用死循环")
        self.max_turns = max_turns


class BudgetExceededError(StudyAgentError):

    def __init__(self, spent: float, budget: float) -> None:
        super().__init__(f"成本 {spent:.4f} 元已超出预算 {budget:.4f} 元")
        self.spent = spent
        self.budget = budget
