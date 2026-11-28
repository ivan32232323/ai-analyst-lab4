"""Готує середовище і виконує demo.ipynb.

    python run_demo.py                  # Ollama, модель за замовчуванням (qwen2.5:7b)
    python run_demo.py --model llama3.2 # інша локальна модель

Кроки: перевіряє Ollama -> за потреби завантажує модель -> виконує ноутбук -> зберігає demo.ipynb і docs/demo.html.
Прогрес пишеться в logs/run_demo.log.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).parent
LOG = ROOT / "logs" / "run_demo.log"


def log(msg):
    LOG.parent.mkdir(exist_ok=True)
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_model(host, model):
    try:
        tags = requests.get(f"{host}/api/tags", timeout=10).json()
    except requests.ConnectionError:
        log(f"ПОМИЛКА: Ollama не відповідає на {host}. Запустіть застосунок Ollama.")
        sys.exit(1)
    names = {m["name"] for m in tags.get("models", [])}
    if model in names or f"{model}:latest" in names:
        log(f"Модель {model} уже є")
        return
    log(f"Завантажую модель {model} (це може тривати кілька хвилин)...")
    with requests.post(f"{host}/api/pull", json={"model": model}, stream=True, timeout=None) as r:
        last = 0
        for line in r.iter_lines():
            if not line:
                continue
            st = json.loads(line)
            if st.get("total") and st.get("completed") and time.time() - last > 15:
                log(f"  {st.get('status')}: {st['completed'] / st['total']:.0%}")
                last = time.time()
            if st.get("error"):
                log(f"ПОМИЛКА завантаження: {st['error']}")
                sys.exit(1)
    log(f"Модель {model} завантажено")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("AI_ANALYST_MODEL", "qwen2.5:7b"))
    ap.add_argument("--skip-pull", action="store_true")
    args = ap.parse_args()
    os.environ["AI_ANALYST_MODEL"] = args.model
    os.environ.setdefault("AI_ANALYST_PROVIDER", "ollama")
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if os.environ["AI_ANALYST_PROVIDER"] == "ollama" and not args.skip_pull:
        ensure_model(host, args.model)

    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    os.chdir(ROOT)
    nb = nbformat.read(ROOT / "demo.ipynb", as_version=4)
    log(f"Виконую demo.ipynb з моделлю {args.model} ...")
    t0 = time.time()
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, ROOT / "demo.ipynb")
        (ROOT / "docs").mkdir(exist_ok=True)
        html, _ = HTMLExporter().from_notebook_node(nb)
        (ROOT / "docs" / "demo.html").write_text(html, encoding="utf-8")
    log(f"ГОТОВО за {time.time() - t0:.0f} с: demo.ipynb і docs/demo.html збережено")


if __name__ == "__main__":
    main()
