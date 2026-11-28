"""Функція 3. Natural Language -> pandas: LLM пише код, ми його перевіряємо, виконуємо й показуємо."""
from __future__ import annotations

import ast
import builtins

import numpy as np
import pandas as pd

from . import prompts
from .llm import LLMClient

FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
                   "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "help"}
FORBIDDEN_ATTRS = {"to_csv", "to_excel", "to_pickle", "to_parquet", "to_sql", "read_csv", "read_sql",
                   "read_excel", "read_pickle", "system", "popen", "remove", "unlink", "rmdir"}
SAFE_BUILTINS = {k: getattr(builtins, k) for k in
                 ["len", "range", "min", "max", "sum", "abs", "round", "sorted", "list", "dict", "set", "tuple",
                  "zip", "enumerate", "int", "float", "str", "bool", "any", "all", "map", "filter", "isinstance",
                  "print", "reversed"]}


class UnsafeCode(ValueError):
    pass


def check_code(code: str) -> None:
    """Статична перевірка: без імпортів, доступу до файлів, dunder-атрибутів."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise UnsafeCode("імпорти заборонені")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise UnsafeCode(f"заборонена функція {node.id}")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS:
                raise UnsafeCode(f"заборонений атрибут .{node.attr}")
    if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "result" for t in n.targets)
               for n in ast.walk(tree)):
        raise UnsafeCode("код не присвоює змінну result")


def run_code(code: str, tables: dict[str, pd.DataFrame]):
    check_code(code)
    env = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    env.update({k: v.copy() for k, v in tables.items()})
    exec(compile(code, "<ai_analyst>", "exec"), env)  # noqa: S102 — код пройшов AST-перевірку вище
    return env["result"]


def describe_schema(tables: dict[str, pd.DataFrame], max_values: int = 8) -> str:
    lines = []
    for name, df in tables.items():
        lines.append(f"DataFrame `{name}`: {len(df)} rows")
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                extra = f"from {s.min()} to {s.max()}"
            elif pd.api.types.is_numeric_dtype(s):
                extra = f"min {s.min()}, max {s.max()}"
            else:
                vals = s.dropna().astype(str).value_counts()
                extra = ("values: " + ", ".join(map(repr, vals.index[:max_values]))
                         if len(vals) <= 30 else f"{len(vals)} distinct, e.g. " + ", ".join(map(repr, vals.index[:3])))
            lines.append(f"  - {c} ({s.dtype}): {extra}")
    return "\n".join(lines)


def ask(question: str, tables: dict[str, pd.DataFrame], llm: LLMClient | None = None,
        lang: str = "Ukrainian", max_fixes: int = 2) -> dict:
    """Повертає {'question','code','result','explanation','assumptions','attempts','error'}."""
    if not question or not question.strip():
        return {"question": question, "cannot_answer": True, "reason": "Порожнє питання."}
    if not tables or all(df.empty for df in tables.values()):
        return {"question": question, "cannot_answer": True, "reason": "Немає даних: усі таблиці порожні."}
    llm = llm or LLMClient()
    system = prompts.NL2PD_SYSTEM.format(lang=lang)
    user = prompts.NL2PD_USER.format(schema=describe_schema(tables), question=question)
    out = llm.json(system, user, tag="nl2pandas")
    attempts = []
    for attempt in range(max_fixes + 1):
        if out.get("cannot_answer"):
            reason = out.get("reason") or out.get("explanation") or \
                "Питання не стосується наявних таблиць або на нього не можна відповісти з цих даних."
            return {"question": question, "cannot_answer": True, "reason": reason, "attempts": attempts}
        code = out.get("code", "")
        try:
            result = run_code(code, tables)
            return {"question": question, "code": code, "result": result, "explanation": out.get("explanation", ""),
                    "assumptions": out.get("assumptions", []), "attempts": attempts + [{"code": code, "error": None}]}
        except UnsafeCode as e:
            attempts.append({"code": code, "error": f"UnsafeCode: {e}"})
            if attempt == max_fixes:
                break
            out = llm.json(system, user + "\n\n" + prompts.NL2PD_FIX.format(code=code, error=f"Rejected by safety check: {e}"),
                           tag="nl2pandas:fix")
        except Exception as e:  # помилка виконання -> просимо модель виправити
            attempts.append({"code": code, "error": f"{type(e).__name__}: {e}"})
            if attempt == max_fixes:
                break
            out = llm.json(system, user + "\n\n" + prompts.NL2PD_FIX.format(code=code, error=f"{type(e).__name__}: {e}"),
                           tag="nl2pandas:fix")
    return {"question": question, "error": attempts[-1]["error"] if attempts else "unknown", "attempts": attempts}
