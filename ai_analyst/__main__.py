"""CLI: python -m ai_analyst <команда> ...

Приклади:
  python -m ai_analyst eda data/users.csv
  python -m ai_analyst ask data/users.csv data/subscriptions.csv -q "Топ-5 каналів за кількістю користувачів"
"""
import argparse
from pathlib import Path

import pandas as pd

from . import report
from .eda import auto_eda
from .nl2pandas import ask


def main():
    ap = argparse.ArgumentParser(prog="ai_analyst", description="AI-асистент аналітика")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eda", help="автоматичний EDA для CSV")
    e.add_argument("csv")
    a = sub.add_parser("ask", help="питання природною мовою до одного чи кількох CSV")
    a.add_argument("csv", nargs="+")
    a.add_argument("-q", "--question", required=True)
    args = ap.parse_args()

    if args.cmd == "eda":
        df = pd.read_csv(args.csv, dtype=str)
        print(report.eda_md(auto_eda(df, table=Path(args.csv).stem)))
    else:
        tables = {Path(p).stem: pd.read_csv(p) for p in args.csv}
        print(report.ask_md(ask(args.question, tables)))


if __name__ == "__main__":
    main()
