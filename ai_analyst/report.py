"""Перетворення результатів у Markdown (для Jupyter і CLI)."""
from __future__ import annotations

import pandas as pd

SEV = {"high": "🔴", "medium": "🟠", "low": "🟡"}


def _check_note(it: dict) -> str:
    c = it.get("check", {})
    ev = ", ".join(c.get("valid_ids", []))
    bad = c.get("unverified_numbers", [])
    note = f" `[{ev}]`" if ev else ""
    if bad:
        note += f" ⚠️ неперевірені числа: {', '.join(f'{x:g}' for x in bad)}"
    return note


def _dropped(res: dict) -> str:
    d = [x for k, v in res.items() if k.endswith("dropped") for x in (v or [])]
    if not d:
        return ""
    size = [x for x in d if isinstance(x, dict) and x.get("_reason")]
    out = []
    if len(d) - len(size):
        out.append(f"_Відкинуто {len(d) - len(size)} твердж. моделі без посилання на реальні факти._")
    if size:
        out.append("_Не показано як причини (зміна рівномірна, сегмент лише великий): "
                   + ", ".join(str(x.get("segment")) for x in size) + "._")
    return "\n" + "\n".join(out) + "\n"


def eda_md(r: dict) -> str:
    p = r["profile"]
    out = [f"### Auto-EDA: `{r['table']}` — {p['rows']} рядків, {len(p['columns'])} колонок", "", r.get("summary", ""), ""]
    rows = []
    for c, i in p["columns"].items():
        rows.append(f"| {c} | {i['dtype']} | {i['missing']} | {i['unique']} |")
    out += ["| Колонка | Тип | Пропуски | Унікальних |", "|---|---|---|---|", *rows, ""]
    if r.get("issues"):
        out.append("**Проблеми якості даних (інтерпретація LLM, числа перевірено):**")
        for it in r["issues"]:
            out.append(f"- {SEV.get(it.get('severity'), '•')} **{it.get('column')}** — {it.get('problem')} "
                       f"_Наслідок:_ {it.get('impact')} _Виправлення:_ `{it.get('fix')}`{_check_note(it)}")
    if r.get("key_distributions"):
        out.append("\n**Розподіли:**")
        for it in r["key_distributions"]:
            out.append(f"- **{it.get('column')}**: {it.get('insight')}{_check_note(it)}")
    out.append(_dropped(r))
    return "\n".join(out)


def hypotheses_md(r: dict) -> str:
    if not r.get("hypotheses"):
        return f"_{r.get('note', 'Гіпотез немає.')}_"
    out = ["### Гіпотези для перевірки", ""]
    for i, h in enumerate(r["hypotheses"], 1):
        out += [f"**{i}. {h.get('title')}** ({h.get('priority', '')}){_check_note(h)}",
                f"- _Що бачимо:_ {h.get('observation')}",
                f"- _Можлива причина:_ {h.get('possible_cause')}",
                f"- _Як перевірити:_ {h.get('how_to_check')}", ""]
    out.append(_dropped(r))
    return "\n".join(out)


def ask_md(r: dict) -> str:
    out = [f"### ❓ {r['question']}", ""]
    if r.get("cannot_answer"):
        return "\n".join(out + [f"🚫 Асистент відмовився: {r.get('reason')}"])
    if r.get("error"):
        out.append(f"❌ Не вдалося виконати код: `{r['error']}`")
        for a in r.get("attempts", []):
            out += ["```python", a["code"], "```"]
        return "\n".join(out)
    tries = len(r.get("attempts", []))
    out += [f"**Згенерований код** (спроб: {tries}):", "```python", r["code"], "```",
            f"**Пояснення:** {r.get('explanation', '')}"]
    if r.get("assumptions"):
        out.append("**Припущення:** " + "; ".join(r["assumptions"]))
    res = r["result"]
    out.append("\n**Результат:**\n")
    if isinstance(res, (pd.DataFrame, pd.Series)):
        out.append(res.head(20).to_markdown())
    else:
        out.append(f"`{res}`")
    return "\n".join(out)


def anomaly_md(r: dict) -> str:
    calc = r["calc"]
    out = [f"### Пояснення аномалії", "", f"**{r.get('headline', '')}**", ""]
    v = r.get("verdict")
    if v:
        out += [("🟦 **Вердикт коду: зміна рівномірна в усіх сегментах** — шукати глобальну причину." if v["uniform"] else
                 "🟧 **Вердикт коду: зміна сконцентрована в окремих сегментах:** "
                 + ", ".join(f"{d}={l} ({x:+.0%})" for d, l, x in v["segments"][:6])), ""]
    for it in r.get("main_drivers", []):
        out.append(f"- 📌 **{it.get('segment')}** — {it.get('explanation')}{_check_note(it)}")
    for it in r.get("not_drivers", []):
        out.append(f"- ✖️ не причина: **{it.get('segment')}** — {it.get('explanation')}{_check_note(it)}")
    if r.get("hypothesis"):
        out += ["", f"**Гіпотеза:** {r['hypothesis']}"]
    if r.get("next_checks"):
        out += ["", "**Що перевірити далі:**"] + [f"- {x}" for x in r["next_checks"]]
    out.append(_dropped(r))
    return "\n".join(out)


def summary_md(r: dict) -> str:
    out = [f"### Executive summary", "", f"**{r.get('headline', '')}**", ""]
    for sec, title in [("what_happened", "Що сталося"), ("why_it_matters", "Чому це важливо"), ("what_to_do", "Що робити")]:
        if r.get(sec):
            out.append(f"**{title}:**")
            out += [f"- {it.get('text')}{_check_note(it)}" for it in r[sec]]
            out.append("")
    out.append(_dropped(r))
    return "\n".join(out)
