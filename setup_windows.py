"""Одноразове налаштування на Windows (запускається з IDLE або python):
встановлює залежності й стартує run_demo.py у фоновому процесі. Прогрес: logs/run_demo.log."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
PY = Path(sys.executable).with_name("python.exe")  # з IDLE sys.executable = pythonw.exe
(ROOT / "logs").mkdir(exist_ok=True)
log = open(ROOT / "logs" / "setup.log", "w", encoding="utf-8")
subprocess.run([str(PY), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], stdout=log, stderr=log)
subprocess.run([str(PY), "-m", "ipykernel", "install", "--user", "--name", "python3"], stdout=log, stderr=log)
log.close()
subprocess.Popen([str(PY), str(ROOT / "run_demo.py")] + sys.argv[1:], cwd=str(ROOT),
                 stdout=open(ROOT / "logs" / "run_demo.out", "w", encoding="utf-8"), stderr=subprocess.STDOUT,
                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
print("Залежності встановлено, демо запущено у фоні. Дивіться logs/run_demo.log")
