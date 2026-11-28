"""AI-асистент аналітика: Pandas рахує, LLM пояснює."""
from .llm import LLMClient, LLMError
from .eda import auto_eda, profile
from .hypotheses import suggest_hypotheses, find_signals
from .nl2pandas import ask, run_code, check_code, describe_schema, UnsafeCode
from .anomaly import explain_anomaly, decompose
from .summary import executive_summary
from . import report

__all__ = ["LLMClient", "LLMError", "auto_eda", "profile", "suggest_hypotheses", "find_signals", "ask", "run_code",
           "check_code", "describe_schema", "UnsafeCode", "explain_anomaly", "decompose", "executive_summary", "report"]
