"""Функція 1. Автоматичний EDA: числа — pandas, інтерпретація — LLM."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import prompts
from .grounding import Facts, grounded
from .llm import LLMClient

DATE_FORMATS = ["%Y-%m-%d", "%d.%m.%Y", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M", "%m/%d/%Y"]


def _pattern(s: str) -> str:
    return re.sub(r"[A-Za-zА-Яа-яІіЇїЄєҐґ]", "a", re.sub(r"\d", "9", s))


def _fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.2f}" if abs(x) < 1000 else f"{x:,.0f}".replace(",", " ")
    return str(x)


def profile(df: pd.DataFrame, table: str = "table") -> tuple[dict, Facts]:
    """Рахує профіль якості даних. Повертає (структурований профіль, факти для LLM)."""
    facts = Facts()
    n = len(df)
    prof = {"table": table, "rows": n, "columns": {}}
    if n == 0:
        facts.add(f"Table {table} is empty: 0 rows, {df.shape[1]} columns.", kind="empty")
        return prof, facts

    dup = int(df.duplicated().sum())
    facts.add(f"Table {table}: {n} rows, {df.shape[1]} columns; {dup} fully duplicated rows ({dup / n:.1%}).",
              kind="table", col="*", value=dup)

    for col in df.columns:
        s = df[col]
        info = {"dtype": str(s.dtype), "missing": int(s.isna().sum()), "unique": int(s.nunique(dropna=True))}
        miss_share = info["missing"] / n
        if info["missing"]:
            facts.add(f"Column {col}: {info['missing']} missing values ({miss_share:.1%}).", kind="missing", col=col)

        nonnull = s.dropna()
        if nonnull.empty:
            prof["columns"][col] = info
            continue

        if pd.api.types.is_numeric_dtype(s):
            q1, q3 = nonnull.quantile([0.25, 0.75])
            iqr = q3 - q1
            out = int(((nonnull < q1 - 3 * iqr) | (nonnull > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            info.update(min=float(nonnull.min()), median=float(nonnull.median()), max=float(nonnull.max()),
                        mean=float(nonnull.mean()), outliers=out)
            facts.add(f"Column {col} (numeric): min {_fmt(info['min'])}, median {_fmt(info['median'])}, "
                      f"mean {_fmt(info['mean'])}, max {_fmt(info['max'])}; {out} extreme outliers (beyond 3*IQR).",
                      kind="numeric", col=col)
            neg = int((nonnull < 0).sum())
            if neg and nonnull.min() < 0 < nonnull.max():
                facts.add(f"Column {col}: {neg} negative values.", kind="negative", col=col)
        else:
            st = nonnull.astype(str)
            # 1) форматні шаблони (змішані формати дат/чисел)
            pats = st.map(_pattern).value_counts()
            looks_date = st.str.match(r"^\d{1,4}[-./]\d{1,2}[-./]\d{1,4}").mean() > 0.8
            if looks_date:
                parsed = pd.Series(pd.NaT, index=st.index)
                used = {}
                for fmt in DATE_FORMATS:
                    p = pd.to_datetime(st, format=fmt, errors="coerce")
                    hit = p.notna() & parsed.isna()
                    if hit.any():
                        used[fmt] = int(hit.sum())
                        parsed[hit] = p[hit]
                unparsed = int(parsed.isna().sum())
                info.update(date_formats=used, unparsed_dates=unparsed,
                            min_date=str(parsed.min().date()), max_date=str(parsed.max().date()))
                fmts = "; ".join(f"{k}: {v}" for k, v in used.items())
                facts.add(f"Column {col} holds dates in {len(used)} different formats ({fmts}); "
                          f"{unparsed} values match none. Range {info['min_date']} .. {info['max_date']}.",
                          kind="dates", col=col)
                # точка обриву: останні дати з дуже малою кількістю записів
                daily = parsed.dt.normalize().value_counts().sort_index()
                if len(daily) > 14:
                    typical = daily.median()
                    tail = daily[daily.index > daily[daily >= typical * 0.2].index.max()]
                    if len(tail):
                        facts.add(f"Column {col}: {int(tail.sum())} rows dated after {daily[daily >= typical * 0.2].index.max().date()}, "
                                  f"when daily volume drops from a median of {typical:.0f} to near zero (possible future/test dates).",
                                  kind="tail", col=col)
            elif (len(pats) > 1 and pats.iloc[1] / len(st) > 0.01 and info["unique"] > 50
                  and pd.to_numeric(st, errors="coerce").notna().mean() < 0.9):
                facts.add(f"Column {col}: values follow {len(pats)} different text patterns; "
                          f"most common {pats.index[0]!r} ({pats.iloc[0]}), second {pats.index[1]!r} ({pats.iloc[1]}).",
                          kind="patterns", col=col)

            # 2) варіанти написання однієї категорії (регістр / пробіли)
            if info["unique"] <= 200 and not looks_date:
                norm = st.str.strip().str.lower()
                groups = st.groupby(norm).agg(lambda x: sorted(set(x)))
                variants = {k: v for k, v in groups.items() if len(v) > 1}
                ws = int((st != st.str.strip()).sum())
                if variants:
                    ex = "; ".join(f"{k}: {v}" for k, v in list(variants.items())[:4])
                    facts.add(f"Column {col}: {len(variants)} categories are written in several ways "
                              f"(case/whitespace), e.g. {ex}. {ws} values have leading/trailing spaces.",
                              kind="variants", col=col)
                vc = st.value_counts()
                top = ", ".join(f"{k!r} {v / len(st):.1%}" for k, v in vc.head(6).items())
                if info["unique"] <= 25:
                    top += "; all values: " + ", ".join(repr(k) for k in vc.index)
                info["top"] = vc.head(10).to_dict()
                facts.add(f"Column {col}: {info['unique']} distinct values; top: {top}.", kind="categorical", col=col)
            elif not looks_date:
                info["examples"] = st.sample(min(3, len(st)), random_state=0).tolist()
                facts.add(f"Column {col}: {info['unique']} distinct values (high-cardinality text/id).",
                          kind="cardinality", col=col)
            # 3) числа, записані як текст (наприклад «8,99»)
            numeric_like = pd.to_numeric(st.str.replace(",", ".", regex=False), errors="coerce")
            if numeric_like.notna().mean() > 0.9 and not looks_date:
                comma = int(st.str.contains(",", regex=False).sum())
                neg = int((numeric_like < 0).sum())
                zero = int((numeric_like == 0).sum())
                if comma or neg or zero:
                    facts.add(f"Column {col} is numeric stored as text: {comma} values use a decimal comma, "
                          f"{neg} negative, {zero} zero; range {numeric_like.min():g} .. {numeric_like.max():g}.",
                              kind="numeric_text", col=col)
        prof["columns"][col] = info
    return prof, facts


def auto_eda(df: pd.DataFrame, table: str = "table", llm: LLMClient | None = None, lang: str = "Ukrainian") -> dict:
    prof, facts = profile(df, table)
    result = {"table": table, "profile": prof, "facts": facts.items, "llm": None}
    if len(df) == 0:
        result["summary"] = "Таблиця порожня — аналізувати нічого. Перевірте вивантаження."
        result["issues"] = []
        return result
    llm = llm or LLMClient()
    out = llm.json(prompts.EDA_SYSTEM.format(lang=lang),
                   prompts.EDA_USER.format(table=table, n_rows=len(df), n_cols=df.shape[1], facts=facts.as_prompt()),
                   tag=f"eda:{table}")
    issues, dropped = grounded(out.get("issues", []), facts, text_keys=("problem",))
    dists, _ = grounded(out.get("key_distributions", []), facts, text_keys=("insight",))
    result.update(summary=out.get("summary", ""), issues=issues, key_distributions=dists,
                  dropped=dropped, llm={"provider": llm.provider, "model": llm.model})
    return result
