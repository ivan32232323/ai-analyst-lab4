"""Тонкий клієнт до LLM з підтримкою кількох провайдерів і структурованого JSON-виходу.

Провайдер обирається змінними оточення:
    AI_ANALYST_PROVIDER = ollama | openai | anthropic   (за замовчуванням ollama)
    AI_ANALYST_MODEL    = назва моделі                  (за замовчуванням залежить від провайдера)
    OLLAMA_HOST         = http://localhost:11434
    OPENAI_API_KEY / OPENAI_BASE_URL                    (будь-який OpenAI-сумісний API)
    ANTHROPIC_API_KEY
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

DEFAULT_MODELS = {
    "ollama": "qwen2.5:7b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}


class LLMError(RuntimeError):
    pass


def _extract_json(text: str):
    """Дістає перший JSON-об'єкт із відповіді (модель інколи обгортає його в ```json ... ```)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("у відповіді немає JSON-об'єкта")
    return json.loads(text[start:end + 1])


@dataclass
class LLMClient:
    provider: str = field(default_factory=lambda: os.getenv("AI_ANALYST_PROVIDER", "ollama"))
    model: str | None = field(default_factory=lambda: os.getenv("AI_ANALYST_MODEL"))
    temperature: float = 0.1
    timeout: int = 600
    log_dir: str | None = field(default_factory=lambda: os.getenv("AI_ANALYST_LOG_DIR", "logs"))
    calls: list = field(default_factory=list)

    def __post_init__(self):
        self.provider = self.provider.lower()
        if self.provider not in DEFAULT_MODELS:
            raise LLMError(f"Невідомий провайдер {self.provider!r}. Доступні: {list(DEFAULT_MODELS)}")
        self.model = self.model or DEFAULT_MODELS[self.provider]

    # ---------- провайдери ----------
    def _ollama(self, system: str, user: str, json_mode: bool) -> str:
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.temperature, "num_ctx": 8192},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{host}/api/chat", json=payload, timeout=self.timeout)
        except requests.ConnectionError as e:
            raise LLMError(f"Ollama недоступна за адресою {host}. Запустіть застосунок Ollama.") from e
        if r.status_code != 200:
            raise LLMError(f"Ollama повернула {r.status_code}: {r.text[:300]}")
        return r.json()["message"]["content"]

    def _openai(self, system: str, user: str, json_mode: bool) -> str:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise LLMError("Не задано OPENAI_API_KEY")
        base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = requests.post(f"{base}/chat/completions", json=payload, timeout=self.timeout,
                          headers={"Authorization": f"Bearer {key}"})
        if r.status_code != 200:
            raise LLMError(f"OpenAI API повернув {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"]

    def _anthropic(self, system: str, user: str, json_mode: bool) -> str:
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise LLMError("Не задано ANTHROPIC_API_KEY")
        payload = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": self.temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        r = requests.post("https://api.anthropic.com/v1/messages", json=payload, timeout=self.timeout,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
        if r.status_code != 200:
            raise LLMError(f"Anthropic API повернув {r.status_code}: {r.text[:300]}")
        return "".join(b.get("text", "") for b in r.json()["content"])

    # ---------- публічний інтерфейс ----------
    def chat(self, system: str, user: str, json_mode: bool = False, tag: str = "chat") -> str:
        fn = {"ollama": self._ollama, "openai": self._openai, "anthropic": self._anthropic}[self.provider]
        t0 = time.time()
        text = fn(system, user, json_mode)
        self.calls.append({"tag": tag, "seconds": round(time.time() - t0, 1),
                           "prompt_chars": len(system) + len(user), "response_chars": len(text)})
        self._log(tag, system, user, text)
        return text

    def json(self, system: str, user: str, tag: str = "json", retries: int = 2) -> dict:
        """Виклик зі структурованим виходом: якщо JSON зламаний, модель отримує помилку і пробує ще раз."""
        last_err = None
        prompt = user
        for _ in range(retries + 1):
            text = self.chat(system, prompt, json_mode=True, tag=tag)
            try:
                return _extract_json(text)
            except (ValueError, json.JSONDecodeError) as e:
                last_err = e
                prompt = (user + "\n\nYour previous answer was not valid JSON "
                          f"({e}). Reply again with ONE valid JSON object only.")
        raise LLMError(f"Модель не повернула валідний JSON після {retries + 1} спроб: {last_err}")

    def _log(self, tag, system, user, response):
        if not self.log_dir:
            return
        path = Path(self.log_dir)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "provider": self.provider,
                                "model": self.model, "tag": tag, "system": system, "user": user,
                                "response": response}, ensure_ascii=False) + "\n")

    def ping(self) -> str:
        return self.chat("You are a test.", "Reply with the single word OK.", tag="ping").strip()
