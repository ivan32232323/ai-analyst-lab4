"""Повний прогін для здачі (один запуск, ~40 хв на CPU з локальною моделлю):
  1) перебудовує demo.ipynb з build_demo.py (промпти v4);
  2) експеримент з версіями промпту EDA (experiments/prompt_iterations.py -> docs/prompt_experiment.md);
  3) виконує demo.ipynb (run_demo.py -> demo.ipynb, docs/demo.html).
Результати v3 збережено окремо: experiments/prompt_history/demo_v3.ipynb, docs/demo_v3.html.
Прогрес — у терміналі та logs/run_all.log."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
(ROOT / "logs").mkdir(exist_ok=True)


def step(name, args):
    t0 = time.time()
    msg = f"{time.strftime('%H:%M:%S')} >>> {name}"
    print(msg, flush=True)
    with open(ROOT / "logs" / "run_all.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    r = subprocess.run([sys.executable] + args, cwd=str(ROOT))
    msg = f"{time.strftime('%H:%M:%S')} <<< {name}: {'OK' if r.returncode == 0 else 'ПОМИЛКА ' + str(r.returncode)} ({time.time() - t0:.0f} с)"
    print(msg, flush=True)
    with open(ROOT / "logs" / "run_all.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    return r.returncode == 0


step("Перебудова demo.ipynb", ["build_demo.py"])
step("Експеримент з версіями промпту", ["experiments/prompt_iterations.py"])
ok = step("Виконання демо", ["run_demo.py"])
print("ГОТОВО" if ok else "Є помилки — див. logs/run_demo.log", flush=True)
