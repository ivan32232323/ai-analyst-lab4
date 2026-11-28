"""Підготовка демо-датасету (дані лабораторної №2: freemium-застосунок).

Сирі таблиці лишаються «брудними» — на них показуємо auto_eda.
Для гіпотез, NL->pandas та аномалій будуємо чисті таблиці й аналітичну таблицю на рівні користувача.
"""
from __future__ import annotations

import pandas as pd

DATA_END = pd.Timestamp("2026-08-06")
COUNTRY = {"ua": "UA", "ukraine": "UA", "україна": "UA", "poland": "PL", "germany": "DE", "usa": "US",
           "united states": "US", "uk": "GB", "united kingdom": "GB"}


def load_raw(path="data"):
    return {n: pd.read_csv(f"{path}/{n}.csv", dtype=str) for n in ("users", "events", "subscriptions")}


def clean(raw: dict) -> dict:
    u = raw["users"].drop_duplicates().copy()
    u["user_id"] = u["user_id"].astype(int)
    u["registration_date"] = (pd.to_datetime(u["registration_date"], format="%Y-%m-%d", errors="coerce")
                              .fillna(pd.to_datetime(u["registration_date"], format="%d.%m.%Y", errors="coerce")))
    u["country"] = u["country"].str.strip().map(lambda c: COUNTRY.get(c.lower(), c.upper()) if isinstance(c, str) else c).fillna("Unknown")
    u["platform"] = u["platform"].str.strip().str.lower().map({"ios": "iOS", "android": "Android"}).fillna("Unknown")
    u["marketing_channel"] = u["marketing_channel"].str.strip().fillna("unknown")
    u = u[u["registration_date"] < DATA_END]

    e = raw["events"].dropna(subset=["user_id"]).copy()
    e["user_id"] = e["user_id"].astype(int)
    e["event_name"] = e["event_name"].str.strip().str.lower().str.replace(" ", "_")
    e["event_ts"] = (pd.to_datetime(e["event_timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
                     .fillna(pd.to_datetime(e["event_timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")))
    e = e.drop(columns="event_timestamp").drop_duplicates(["user_id", "event_name", "event_ts"])
    e = e[(e["event_ts"] < DATA_END) & e["user_id"].isin(u["user_id"])]

    s = raw["subscriptions"].copy()
    s["user_id"] = s["user_id"].astype(int)
    s["amount"] = s["amount"].str.replace(",", ".").astype(float)
    s["currency"] = "USD"
    s["start_date"] = pd.to_datetime(s["start_date"])
    s["end_date"] = pd.to_datetime(s["end_date"])
    s = s.drop_duplicates("subscription_id")
    s = s[(s["start_date"] < DATA_END) & s["user_id"].isin(u["user_id"]) & (s["amount"] > 0)]
    return {"users": u.reset_index(drop=True), "events": e.reset_index(drop=True), "subscriptions": s.reset_index(drop=True)}


def user_table(t: dict) -> pd.DataFrame:
    """Одна строка = користувач; метрики у фіксованих вікнах, щоб пізні когорти не були занижені."""
    u, e = t["users"].copy(), t["events"].merge(t["users"][["user_id", "registration_date"]], on="user_id")
    e["day"] = (e["event_ts"].dt.normalize() - e["registration_date"]).dt.days

    def flag(mask, lo, hi):
        return u["user_id"].isin(e.loc[mask & e["day"].between(lo, hi), "user_id"]).astype(float)

    allm = pd.Series(True, index=e.index)
    u["retained_w1"] = flag(allm, 7, 13)
    u["trial_28d"] = flag(e["event_name"] == "start_trial", 0, 27)
    u["purchase_28d"] = flag(e["event_name"] == "purchase", 0, 27)
    for col, days in [("retained_w1", 14), ("trial_28d", 28), ("purchase_28d", 28)]:
        u.loc[u["registration_date"] > DATA_END - pd.Timedelta(days=days), col] = float("nan")
    u["trial_to_paid"] = u["purchase_28d"].where(u["trial_28d"] == 1)
    u["events_28d"] = u["user_id"].map(e[e["day"].between(0, 27)].groupby("user_id").size()).fillna(0)
    return u
