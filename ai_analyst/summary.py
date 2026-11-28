"""Функція 5. Executive summary з розрахованих метрик."""
from __future__ import annotations

from . import prompts
from .grounding import Facts, grounded
from .llm import LLMClient


def executive_summary(metrics: dict, audience: str = "a product manager", llm: LLMClient | None = None,
                      lang: str = "Ukrainian") -> dict:
    """metrics: {"назва метрики": значення або текст з числами}. Числа LLM не рахує, лише формулює."""
    facts = Facts()
    for name, value in metrics.items():
        facts.add(f"{name}: {value}", kind="metric")
    if not len(facts):
        return {"headline": "Немає метрик для підсумку.", "facts": {}}
    llm = llm or LLMClient()
    out = llm.json(prompts.SUM_SYSTEM.format(lang=lang),
                   prompts.SUM_USER.format(audience=audience, facts=facts.as_prompt()), tag="summary")
    res = {"headline": out.get("headline", ""), "facts": facts.items, "llm": {"provider": llm.provider, "model": llm.model}}
    for sec in ("what_happened", "why_it_matters", "what_to_do"):
        kept, dropped = grounded(out.get(sec, []), facts)
        res[sec], res[f"{sec}_dropped"] = kept, dropped
    return res
