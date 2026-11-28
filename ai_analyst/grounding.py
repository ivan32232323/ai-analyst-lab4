"""Захист від галюцинацій.

Ідея: усі числа рахує pandas і записує як «факти» з ідентифікаторами (F1, F2, ...).
LLM бачить лише ці факти й мусить посилатися на їхні id. Після відповіді ми:
  1) відкидаємо твердження, що посилаються на неіснуючі факти;
  2) витягуємо всі числа з тексту моделі й перевіряємо, що кожне є серед чисел у фактах,
     на які вона послалась (з допуском на округлення). Неперевірені числа позначаємо.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d[\d\s ,]*(?:[.,]\d+)?\s*%?")


def _to_float(token: str):
    t = token.replace(" ", "").replace(" ", "").rstrip("%")
    if t.count(",") and not t.count("."):
        # "12,5" -> 12.5 ; "12,345" (тисячі) -> 12345
        parts = t.split(",")
        t = ".".join(parts) if len(parts) == 2 and len(parts[1]) != 3 else "".join(parts)
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM_RE.finditer(text or ""):
        v = _to_float(m.group(0).strip())
        if v is not None:
            out.append(v)
    return out


@dataclass
class Facts:
    items: dict = field(default_factory=dict)

    def add(self, text: str, **data) -> str:
        fid = f"F{len(self.items) + 1}"
        self.items[fid] = {"id": fid, "text": text, **data}
        return fid

    def as_prompt(self) -> str:
        return "\n".join(f"[{fid}] {f['text']}" for fid, f in self.items.items())

    def numbers(self, ids=None) -> list[float]:
        ids = ids or list(self.items)
        nums = []
        for fid in ids:
            if fid in self.items:
                nums += numbers_in(self.items[fid]["text"])
        return nums

    def __len__(self):
        return len(self.items)


def _close(v: float, pool: list[float]) -> bool:
    for p in pool:
        # точний збіг, округлення до цілого/десятих, відсотки 0.12 vs 12
        if abs(v - p) <= max(0.051, abs(p) * 0.01):
            return True
        if abs(v - p * 100) <= max(0.051, abs(p * 100) * 0.01) or abs(v * 100 - p) <= 0.51:
            return True
    return False


def verify_claim(text: str, fact_ids: list[str], facts: Facts) -> dict:
    """Повертає {'valid_ids': [...], 'unknown_ids': [...], 'unverified_numbers': [...]}."""
    fact_ids = [f.strip("[] ") for f in (fact_ids or [])]
    valid = [f for f in fact_ids if f in facts.items]
    unknown = [f for f in fact_ids if f not in facts.items]
    pool = facts.numbers(valid) if valid else []
    # невеликі «службові» числа (1..10, роки, номери тижнів) не вважаємо фактами для перевірки
    unverified = [v for v in numbers_in(text) if not _close(v, pool) and not (0 <= v <= 10 and float(v).is_integer())]
    return {"valid_ids": valid, "unknown_ids": unknown, "unverified_numbers": unverified}


def grounded(items: list[dict], facts: Facts, text_keys=("text",), ids_key="evidence") -> tuple[list, list]:
    """Розділяє твердження моделі на підтверджені фактами та відкинуті."""
    kept, dropped = [], []
    for it in items or []:
        text = " ".join(str(it.get(k, "")) for k in text_keys)
        check = verify_claim(text, it.get(ids_key, []), facts)
        it = {**it, "check": check}
        if not check["valid_ids"]:
            it["drop_reason"] = "немає посилання на жоден реальний факт"
            dropped.append(it)
        else:
            kept.append(it)
    return kept, dropped
