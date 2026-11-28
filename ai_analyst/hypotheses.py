"""Функція 2. Генерація гіпотез: pandas шукає сильні сигнали, LLM пояснює їх і пропонує перевірку."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import prompts
from .grounding import Facts, grounded
from .llm import LLMClient


def _fmt_val(v: float, is_rate: bool) -> str:
    return f"{v:.1%}" if is_rate else f"{v:.2f}"


def _is_rate(s: pd.Series) -> bool:
    v = s.dropna()
    return len(v) > 0 and v.isin([0, 1, True, False]).all()


def find_signals(df: pd.DataFrame, metrics: list[str], dims: list[str], date_col: str | None = None,
                 freq: str = "W-MON", min_n: int = 50, top_k: int = 14) -> Facts:
    """Шукає сегменти й періоди, де метрика найбільше відхиляється. Повертає ранжовані факти."""
    cand = []  # (score, text, data)
    for m in metrics:
        s = df[m]
        rate = _is_rate(s)
        overall = s.mean()
        if pd.isna(overall):
            continue
        # --- 1. сегменти, що відхиляються від середнього
        for d in dims:
            g = df.groupby(d)[m].agg(["mean", "count"])
            g = g[g["count"] >= min_n]
            for lvl, row in g.iterrows():
                if rate:
                    p, n = row["mean"], row["count"]
                    se = np.sqrt(max(overall * (1 - overall), 1e-9) / n)
                else:
                    p, n = row["mean"], row["count"]
                    se = df[m].std() / np.sqrt(n) if df[m].std() > 0 else np.inf
                z = (p - overall) / se if se > 0 else 0
                rel = p / overall - 1 if overall else 0
                if abs(z) >= 3 and abs(rel) >= 0.15:
                    cand.append((abs(z), f"{m} for {d}={lvl}: {_fmt_val(p, rate)} vs {_fmt_val(overall, rate)} overall "
                                         f"({rel:+.0%}, n={int(n)}).", dict(kind="segment", metric=m, dim=d, level=lvl)))
        # --- 2. злам у часі
        if date_col:
            ts = df.dropna(subset=[m]).set_index(date_col)[m].resample(freq).agg(["mean", "count"])
            ts = ts[ts["count"] >= min_n / 5]
            if len(ts) >= 6:
                best = None
                for i in range(3, len(ts) - 2):
                    a, b = ts["mean"].iloc[:i], ts["mean"].iloc[i:]
                    pooled = np.sqrt((a.var() + b.var()) / 2) or 1e-9
                    score = abs(b.mean() - a.mean()) / pooled
                    if best is None or score > best[0]:
                        best = (score, i, a.mean(), b.mean())
                score, i, before, after = best
                start = ts.index[i].date()
                rel = after / before - 1 if before else 0
                if abs(rel) >= 0.15:
                    cand.append((score * 2, f"{m} by {date_col}: averaged {_fmt_val(before, rate)} in periods before {start} "
                                            f"and {_fmt_val(after, rate)} from {start} on ({rel:+.0%}).",
                                 dict(kind="break", metric=m, start=str(start))))
                    # --- 3. чи злам однаковий у всіх сегментах?
                    cut = pd.Timestamp(start)
                    for d in dims:
                        rows = []
                        for lvl, sub in df.groupby(d):
                            b0 = sub.loc[sub[date_col] < cut, m].dropna()
                            b1 = sub.loc[sub[date_col] >= cut, m].dropna()
                            if len(b0) >= min_n / 2 and len(b1) >= min_n / 2:
                                rows.append((lvl, b0.mean(), b1.mean(), len(b1)))
                        if len(rows) >= 2:
                            changes = [(r[2] / r[1] - 1) if r[1] else 0 for r in rows]
                            spread = max(changes) - min(changes)
                            desc = "; ".join(f"{lvl}: {_fmt_val(x0, rate)} -> {_fmt_val(x1, rate)}" for lvl, x0, x1, _ in rows)
                            if spread >= 0.4:
                                cand.append((score * 1.5 + spread, f"{m} before/after {start} differs by {d}: {desc}.",
                                             dict(kind="break_by_segment", metric=m, dim=d)))
                            else:
                                cand.append((score, f"{m} before/after {start} moved similarly in every {d}: {desc}.",
                                             dict(kind="break_uniform", metric=m, dim=d)))
    # --- 4. обсяг: зростання кількості рядків у часі
    if date_col:
        vol = df.set_index(date_col).resample(freq).size()
        if len(vol) >= 6:
            half = len(vol) // 2
            a, b = vol.iloc[:half].mean(), vol.iloc[half:-1].mean() if len(vol) > half + 1 else vol.iloc[half:].mean()
            if a and abs(b / a - 1) >= 0.3:
                cand.append((5, f"Volume of rows per period ({date_col}): {a:.0f} on average in the first half vs {b:.0f} "
                                f"in the second half ({b / a - 1:+.0%}).", dict(kind="volume")))
    cand.sort(key=lambda x: -x[0])
    facts = Facts()
    seen = set()
    for score, text, data in cand:
        if text in seen:
            continue
        seen.add(text)
        facts.add(text, score=round(float(score), 2), **data)
        if len(facts) >= top_k:
            break
    return facts


def suggest_hypotheses(df: pd.DataFrame, metrics: list[str], dims: list[str], date_col: str | None = None,
                       context: str = "", n: int = 7, llm: LLMClient | None = None, lang: str = "Ukrainian",
                       **kw) -> dict:
    if df.empty:
        return {"hypotheses": [], "facts": {}, "note": "Порожній датасет — гіпотез немає."}
    facts = find_signals(df, metrics, dims, date_col, **kw)
    if len(facts) == 0:
        return {"hypotheses": [], "facts": {}, "note": "Сильних відхилень не знайдено — гіпотези були б вигадкою."}
    llm = llm or LLMClient()
    out = llm.json(prompts.HYP_SYSTEM.format(lang=lang),
                   prompts.HYP_USER.format(context=context or "product analytics dataset", facts=facts.as_prompt(), n=n),
                   tag="hypotheses")
    kept, dropped = grounded(out.get("hypotheses", []), facts, text_keys=("title", "observation"))
    return {"hypotheses": kept, "dropped": dropped, "facts": facts.items,
            "llm": {"provider": llm.provider, "model": llm.model}}
