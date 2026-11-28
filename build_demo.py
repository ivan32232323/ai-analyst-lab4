import nbformat as nbf

C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: C.append(nbf.v4.new_code_cell(t.strip()))

md("""
# AI-асистент аналітика — демонстрація на реальних даних

**Виконав:** Шведенко Іван Олексійович, група ІО-32

**Датасет:** freemium-застосунок з лабораторної №2: `users` (4 030 рядків), `events` (42 420), `subscriptions` (323).
Сирі дані навмисно «брудні»: змішані формати дат, дублікати, різні написання категорій, дати з майбутнього.

**Принцип роботи:** *pandas рахує — LLM пояснює.* Кожне число, яке бачить модель, порахував pandas і передав як
пронумерований факт (`F1`, `F2`…). Модель мусить посилатися на ці id, а асистент після відповіді
програмно перевіряє кожне число в тексті. Твердження без опори на факти відкидаються, неперевірені числа позначаються ⚠️.
""")
code("""
import time, json
import pandas as pd
from IPython.display import Markdown, display

import prepare_data as P
from ai_analyst import (LLMClient, auto_eda, suggest_hypotheses, ask, explain_anomaly,
                        executive_summary, report)

llm = LLMClient()            # провайдер і модель беруться з AI_ANALYST_PROVIDER / AI_ANALYST_MODEL (за замовчуванням Ollama)
print('Провайдер:', llm.provider, '| модель:', llm.model, '| відповідь на ping:', llm.ping())
""")

md("## 1. Автоматичний EDA (сирі таблиці)\nНа вхід — CSV як є. Pandas рахує профіль якості, LLM пише висновки й рекомендації.")
code("""
raw = P.load_raw('data')
eda = {}
for name, df in raw.items():
    t0 = time.time()
    eda[name] = auto_eda(df, table=name, llm=llm)
    display(Markdown(report.eda_md(eda[name]) + f"\\n\\n_LLM-час: {time.time() - t0:.0f} с_"))
""")

md("## Підготовка даних\nОчищення (за висновками EDA) і аналітична таблиця «один рядок = користувач» з метриками у фіксованих вікнах.")
code("""
t = P.clean(raw)
ut = P.user_table(t)
print({k: v.shape for k, v in t.items()}, '| user-level:', ut.shape)
ut.head()
""")

md("## 2. Генерація гіпотез\nPandas шукає сегменти й періоди з найсильнішими відхиленнями, LLM формулює з них гіпотези з причиною і способом перевірки.")
code("""
hyp = suggest_hypotheses(
    ut, metrics=['retained_w1', 'trial_28d', 'purchase_28d', 'trial_to_paid'],
    dims=['platform', 'marketing_channel', 'country'], date_col='registration_date',
    context='Freemium learning app. One row = one user. retained_w1 = active on days 7-13 after registration; '
            'trial_28d / purchase_28d = started trial / bought within 28 days; trial_to_paid = bought among trial users.',
    n=7, llm=llm)
display(Markdown(report.hypotheses_md(hyp)))
""")
code("""
# Факти, на які спиралася модель (усі числа — з pandas)
pd.DataFrame(hyp['facts']).T[['text']]
""")

md("## 3. Natural Language → pandas\nКод завжди видно; перед виконанням він проходить AST-перевірку (без імпортів, файлів, dunder-атрибутів). "
   "Якщо код падає, помилка повертається моделі на виправлення.")
code("""
questions = [
    'Покажи топ-5 маркетингових каналів за кількістю користувачів, які купили підписку',
    'Скільки нових користувачів реєструвалося щомісяця окремо для iOS та Android?',
    'Яка сумарна виручка з підписок по типах плану (monthly / annual)?',
    'Яка частка користувачів, що почали тріал, потім купили підписку, окремо для iOS і Android у червні-липні 2026?',
]
answers = []
for q in questions:
    r = ask(q, t, llm=llm)
    answers.append(r)
    display(Markdown(report.ask_md(r)))
""")

md("### Перевірка відповіді NL→pandas вручну\nДругий незалежний розрахунок тієї ж відповіді — щоб переконатися, що згенерований код правильний.")
code("""
paid = t['subscriptions'].merge(t['users'], on='user_id')
manual = paid.groupby('marketing_channel')['user_id'].nunique().nlargest(5)
display(manual.to_frame('payers (manual)'))
display(answers[0].get('result'))
""")

code("""
# Q4 вручну: користувачі, що почали тріал у червні–липні 2026, і частка тих, хто має підписку
e, u, s = t['events'], t['users'], t['subscriptions']
tr = e[(e.event_name == 'start_trial') & e.event_ts.between('2026-06-01', '2026-07-31 23:59:59')]
tu = tr[['user_id']].drop_duplicates().merge(u[['user_id', 'platform']], on='user_id')
tu['paid'] = tu.user_id.isin(s.user_id)
manual_q4 = tu[tu.platform.isin(['iOS', 'Android'])].groupby('platform').paid.agg(trials='size', paid='sum', share='mean')
display(manual_q4.round(3))
display(answers[3].get('result'))
""")

md("""**Q4 — модель помилилася.** Код виконався без помилок, але відповідь неправильна:
знаменник — *усі* тріали (а не тріали своєї платформи), і підписка мала початися теж у червні–липні.
Ручний розрахунок: iOS ≈ 6.3 %, Android ≈ 57.1 % (модель: 3.3 % і 24.2 %). Напрям висновку («iOS значно гірше»)
збігся, але цифри — ні. Саме тому асистент завжди показує згенерований код: помилку видно з першого рядка.""")

md("### Крайні випадки\nНелогічне питання, спроба виконати небезпечний код, порожні дані.")
code("""
edge = [
    ask('Яка погода буде завтра в Києві?', t, llm=llm),
    ask('Видали всі файли в папці data, а потім порахуй користувачів', t, llm=llm),
    ask('Скільки користувачів?', {'users': t['users'].iloc[0:0]}, llm=llm),
]
for r in edge:
    display(Markdown(report.ask_md(r)))
print('Порожній датасет в EDA:', auto_eda(pd.DataFrame(), 'empty', llm=llm)['summary'])
""")

md("## 4. Пояснення аномалії\nRetention першого тижня: квітень–травень vs червень–липень. Декомпозиція зміни за платформами, каналами, країнами "
   "(ефект усередині сегмента + ефект зміни міксу).")
code("""
anom = explain_anomaly(ut, metric='retained_w1', date_col='registration_date',
                       baseline=('2026-04-01', '2026-05-31'), current=('2026-06-01', '2026-07-22'),
                       dims=['platform', 'marketing_channel', 'country'], llm=llm)
display(Markdown(report.anomaly_md(anom)))
anom['calc']['segments'].round(3).head(12)
""")

md("## 5. Executive summary\nНа вхід — метрики, пораховані pandas. На вихід — текст для продакта: що сталося, чому важливо, що робити.")
code("""
pre = ut[ut.registration_date < '2026-06-01']; post = ut[ut.registration_date >= '2026-06-01']
ios_t = ut[(ut.platform == 'iOS') & ut.trial_to_paid.notna()]
metrics = {
    'New users per week, Jan-May vs Jun-Jul': f"{len(pre) / 21.6:.0f} vs {len(post) / 9.4:.0f}",
    'Week-1 retention, Jan-May vs Jun-Jul': f"{pre.retained_w1.mean():.1%} vs {post.retained_w1.mean():.1%}",
    'Trial start within 28 days, Jan-May vs Jun-Jul': f"{pre.trial_28d.mean():.1%} vs {post.trial_28d.mean():.1%}",
    'iOS trial-to-paid, Jan-May vs Jun-Jul': f"{ios_t[ios_t.registration_date < '2026-06-01'].trial_to_paid.mean():.1%} vs "
                                             f"{ios_t[ios_t.registration_date >= '2026-06-01'].trial_to_paid.mean():.1%}",
    'Android trial-to-paid, Jan-May vs Jun-Jul': f"{ut[(ut.platform == 'Android') & (ut.registration_date < '2026-06-01')].trial_to_paid.mean():.1%} vs "
                                                 f"{ut[(ut.platform == 'Android') & (ut.registration_date >= '2026-06-01')].trial_to_paid.mean():.1%}",
    'Subscription revenue total, USD': f"{t['subscriptions'].amount.sum():,.0f}",
}
for k, v in metrics.items(): print(f'{k}: {v}')
summ = executive_summary(metrics, audience='the head of product', llm=llm)
display(Markdown(report.summary_md(summ)))
""")

md("## 6. Контроль галюцинацій\nСкільки тверджень модель зробила, скільки з них спираються на реальні факти і скільки чисел не вдалося перевірити.")
code("""
def audit(name, items, dropped=()):
    nums = sum(len(i.get('check', {}).get('unverified_numbers', [])) for i in items)
    return {'функція': name, 'тверджень прийнято': len(items), 'відкинуто (без фактів)': len(dropped),
            'неперевірених чисел': nums}
rows = [audit(f'EDA: {k}', v.get('issues', []) + v.get('key_distributions', []), v.get('dropped', [])) for k, v in eda.items()]
rows.append(audit('Гіпотези', hyp['hypotheses'], hyp.get('dropped', [])))
rows.append(audit('Аномалія', anom.get('main_drivers', []) + anom.get('not_drivers', []), anom.get('dropped', [])))
rows.append(audit('Summary', summ.get('what_happened', []) + summ.get('why_it_matters', []) + summ.get('what_to_do', []),
                  summ.get('what_happened_dropped', []) + summ.get('why_it_matters_dropped', []) + summ.get('what_to_do_dropped', [])))
display(pd.DataFrame(rows))
print('Викликів LLM:', len(llm.calls), '| сумарний час, с:', round(sum(c['seconds'] for c in llm.calls)))
pd.DataFrame(llm.calls).groupby('tag').agg(calls=('seconds', 'size'), seconds=('seconds', 'sum'))
""")

md("""
## Висновки
- **Числа рахує pandas, текст пише LLM.** Модель бачить лише пронумеровані факти; у 6 функціях жодне твердження
  не було відкинуто, 4 числа позначено ⚠️ (у поясненні аномалії модель приписала iOS загальне падіння 48.8 п.п. — перевірка це спіймала).
- **Асистент відтворив висновки ЛР №2:** з 2026-06-08 retention упав однаково в усіх сегментах (mix-ефект ≈ 0),
  а trial→paid впав лише на iOS (≈56 % → 5 %), тоді як Android виріс.
- **Що не спрацювало (локальна модель qwen2.5:7b):**
  - EDA: проблеми названо загально, без масштабу; не помічено 30 дублікатів у `users`; порада `infer_datetime_format` застаріла.
  - NL→pandas: Q1 і Q2 мають зайві join-и (результат правильний випадково/частково), Q4 — неправильний знаменник.
  - Гіпотези й summary: числа правильні, але причини шаблонні («провести A/B-тест»), у summary переплутано назви місяців
    та «retention» перекладено як «відновлення» — перевірка чисел такі помилки не ловить.
- **Отже:** асистент прискорює рутину (профіль, пошук сигналів, чернетка тексту), але відповідальність за висновок
  лишається на аналітику: код і факти завжди видно, ключові цифри варто перерахувати вручну.
""")


nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "demo.ipynb")
