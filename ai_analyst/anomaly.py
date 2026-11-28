"""Функція 4. Пояснення аномалій: декомпозиція зміни метрики за розрізами + гіпотеза від LLM."""
from __future__ import annotations

import pandas as pd

from . import prompts
from .grounding import Facts, grounded
from .llm import LLMClient


def _agg(df: pd.DataFrame, metric: str, how: str):
    if how == "sum":
        return df[metric].sum()
    if how == "count":
        return len(df)
    if how == "nunique":
        return df[metric].nunique()
    return df[metric].mean()


def decompose(df: pd.DataFrame, metric: str, date_col: str, baseline: tuple, current: tuple,
              dims: list[str], how: str = "mean") -> tuple[dict, Facts]:
    """Порівнює два періоди. Для середніх/ставок розкладає зміну на ефект ставки й ефект міксу сегментів."""
    b = df[(df[date_col] >= baseline[0]) & (df[date_col] <= baseline[1])]
    c = df[(df[date_col] >= current[0]) & (df[date_col] <= current[1])]
    facts = Facts()
    vb, vc = _agg(b, metric, how), _agg(c, metric, how)
    delta = vc - vb
    rel = delta / vb if vb else float("nan")
    fmt = (lambda v: f"{v:.1%}") if how == "mean" and df[metric].dropna().isin([0, 1]).all() else (lambda v: f"{v:,.2f}")
    facts.add(f"Overall {how}({metric}): {fmt(vb)} in baseline (n={len(b)}) vs {fmt(vc)} in current (n={len(c)}); "
              f"change {fmt(delta) if how != 'mean' else f'{delta * 100:+.1f} pp'} ({rel:+.0%}).", kind="total")
    table = []
    for d in dims:
        rows = []
        for lvl in sorted(set(b[d].dropna()) | set(c[d].dropna()), key=str):
            sb, sc = b[b[d] == lvl], c[c[d] == lvl]
            if how == "mean":
                wb, wc = len(sb) / max(len(b), 1), len(sc) / max(len(c), 1)
                mb = sb[metric].mean() if len(sb) else 0
                mc = sc[metric].mean() if len(sc) else 0
                rate_eff = wc * (mc - mb)          # зміна всередині сегмента
                mix_eff = (wc - wb) * mb           # зміна частки сегмента
                contrib = rate_eff + mix_eff
            else:
                mb, mc = _agg(sb, metric, how), _agg(sc, metric, how)
                rate_eff, mix_eff, contrib = mc - mb, 0.0, mc - mb
            rows.append(dict(dim=d, level=lvl, base=mb, cur=mc, n_base=len(sb), n_cur=len(sc),
                             contribution=contrib, share=contrib / delta if delta else 0,
                             rate_effect=rate_eff, mix_effect=mix_eff))
        rows.sort(key=lambda r: -abs(r["contribution"]))
        table += rows
        # концентрація: чи пояснює 1 сегмент більшість зміни, чи все розмазано
        top = rows[0] if rows else None
        if top:
            shares = ", ".join(f"{r['level']} {r['share']:.0%} ({fmt(r['base'])} -> {fmt(r['cur'])}, n={r['n_cur']})"
                               for r in rows[:6])
            facts.add(f"By {d}: share of the total change explained by each segment: {shares}.", kind="dim", dim=d)
            if top["share"] >= 0.6 and len(rows) > 2:
                facts.add(f"{d}={top['level']} alone explains {top['share']:.0%} of the change.", kind="driver", dim=d)
            rel_changes = [r["cur"] / r["base"] - 1 for r in rows if r["base"] and r["n_cur"] >= 30 and r["n_base"] >= 30]
            if rel_changes and how == "mean":
                same_dir = sum(1 for x in rel_changes if x * rel < 0) == 0
                facts.add(f"By {d}: relative change inside segments ranges from {min(rel_changes):+.0%} to "
                          f"{max(rel_changes):+.0%}; " + ("all segments moved in the same direction."
                                                         if same_dir else "segments moved in different directions."),
                          kind="spread", dim=d)
                mix_total = sum(r["mix_effect"] for r in rows)
                if delta:
                    facts.add(f"By {d}: mix effect (segments changing their share) explains {abs(mix_total / delta) if abs(mix_total / delta) < 0.005 else mix_total / delta:.0%} "
                              f"of the change; the rest is change inside segments.", kind="mix", dim=d)
    return {"baseline": vb, "current": vc, "delta": delta, "relative": rel,
            "segments": pd.DataFrame(table)}, facts


def explain_anomaly(df: pd.DataFrame, metric: str, date_col: str, baseline: tuple, current: tuple,
                    dims: list[str], how: str = "mean", llm: LLMClient | None = None, lang: str = "Ukrainian") -> dict:
    baseline = tuple(pd.Timestamp(x) for x in baseline)
    current = tuple(pd.Timestamp(x) for x in current)
    calc, facts = decompose(df, metric, date_col, baseline, current, dims, how)
    if not calc["delta"] or pd.isna(calc["delta"]):
        return {"calc": calc, "facts": facts.items, "headline": "Метрика не змінилась — пояснювати нічого."}
    llm = llm or LLMClient()
    out = llm.json(prompts.ANOM_SYSTEM.format(lang=lang),
                   prompts.ANOM_USER.format(metric=metric, baseline=f"{baseline[0].date()}..{baseline[1].date()}",
                                            current=f"{current[0].date()}..{current[1].date()}", facts=facts.as_prompt()),
                   tag="anomaly")
    drivers, dropped = grounded(out.get("main_drivers", []), facts, text_keys=("explanation",))
    not_drivers, _ = grounded(out.get("not_drivers", []), facts, text_keys=("explanation",))
    return {"calc": calc, "facts": facts.items, "headline": out.get("headline", ""), "main_drivers": drivers,
            "not_drivers": not_drivers, "hypothesis": out.get("hypothesis", ""), "next_checks": out.get("next_checks", []),
            "dropped": dropped, "llm": {"provider": llm.provider, "model": llm.model}}
