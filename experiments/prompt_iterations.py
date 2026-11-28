"""Експеримент для prompts.md: як змінювалась якість відповіді від наївного промпту до поточного.

v1 — «наївний»: модель отримує df.head() + df.describe() і сама шукає проблеми й рахує числа.
v2 — профіль від pandas як текст, але без id фактів і без перевірки.
v4 — поточний: пронумеровані факти + evidence + програмна перевірка чисел (+ правила v4 для EDA).

Для кожної версії рахуємо, скільки чисел у відповіді моделі справді є в даних (за профілем pandas).
Результат: docs/prompt_experiment.md
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ai_analyst import LLMClient, auto_eda, profile
from ai_analyst.grounding import numbers_in, _close

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "users.csv", dtype=str)
prof, facts = profile(df, "users")
truth = facts.numbers()
llm = LLMClient()

V1_SYSTEM = "You are a data analyst. Answer in Ukrainian."
V1_USER = f"""Here is a sample of a table and its summary. Find all data quality problems and give numbers.

{df.head(30).to_string()}

{df.describe(include='all').to_string()}"""

V2_SYSTEM = "You are a data analyst. Use only numbers from the profile. Answer in Ukrainian as JSON {\"issues\": [\"...\"]}."
V2_USER = "Data quality profile computed with pandas:\n" + "\n".join(f["text"] for f in facts.items.values())


def score(text):
    nums = [n for n in numbers_in(text) if not (0 <= n <= 10 and float(n).is_integer())]
    ok = [n for n in nums if _close(n, truth)]
    return len(nums), len(ok)


rows, outs = [], {}
r1 = llm.chat(V1_SYSTEM, V1_USER, tag="exp:v1")
outs["v1"] = r1
rows.append(("v1: head()+describe(), вільний текст", *score(r1), "—"))
r2 = json.dumps(llm.json(V2_SYSTEM, V2_USER, tag="exp:v2"), ensure_ascii=False, indent=1)
outs["v2"] = r2
rows.append(("v2: профіль pandas, без id фактів", *score(r2), "—"))
r3 = auto_eda(df, "users", llm=llm)
text3 = " ".join(i.get("problem", "") + " " + i.get("insight", "") for i in r3["issues"] + r3["key_distributions"])
outs["v4"] = json.dumps({k: r3[k] for k in ("summary", "issues", "key_distributions", "dropped")}, ensure_ascii=False, indent=1, default=str)
n3, ok3 = score(text3)
rows.append(("v4 (поточна): факти з id + evidence + перевірка + правила v4", n3, ok3, f"відкинуто тверджень: {len(r3['dropped'])}"))

md = ["# Експеримент: ітерації промпту для Auto-EDA (таблиця users)", "",
      f"Модель: `{llm.model}` ({llm.provider}). Числа в кожній відповіді звірено з профілем, порахованим pandas.", "",
      "| Версія промпту | Чисел у відповіді | З них є в даних | Примітка |", "|---|---|---|---|"]
md += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
for k, v in outs.items():
    md += ["", f"## Відповідь {k}", "", "```", v[:6000], "```"]
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "prompt_experiment.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md[:8 + len(rows)]))
