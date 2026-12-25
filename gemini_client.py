"""
ButcherAI — Unified Gemini Client (google.genai migration)
===============================================================
Replaces the deprecated google.generativeai package across the entire
project with the current google.genai SDK, plus adds automatic model
fallback so a future Google model retirement doesn't require manually
hunting for a new model name again.

Also supports local Ollama models (e.g. gemma3:9b, qwen3.5:9b) when
USE_OLLAMA=true is set in the environment — useful for offline/local
development without paying for Gemini API calls.

Two call patterns, matching what the new SDK actually recommends:
  - generate_text() / generate_json() — one-shot calls (RAG answers,
    marketing content). Uses client.models.generate_content() directly.
  - AgentChatSession — multi-turn tool-calling (the Agent). Uses
    client.chats.create() + send_message(), which is the SDK's own
    recommended pattern for function-calling and correctly handles
    thought_signature internally.

Integration — replace every occurrence of:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    resp = model.generate_content(prompt)

with:
    from gemini_client import generate_text
    result = generate_text(prompt, api_key=api_key)
    resp_text = result["text"]
"""

from __future__ import annotations

import json
import os
import sys
import io
import time
import json as json_lib
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Callable, Union

# Fix Windows console encoding for Arabic text
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ─────────────────────────────────────────────────────────────────────────────
# MODEL FALLBACK CHAINS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_FALLBACK_CHAIN = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite-001",
]

VISION_MODEL_FALLBACK_CHAIN = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]

# ─────────────────────────────────────────────────────────────────────────────
# CIRCUIT BREAKER  — Exercise 5.1
# ─────────────────────────────────────────────────────────────────────────────
class CircuitBreaker:
    """Prevents cascading failures when the Gemini API is down."""
    def __init__(self, failure_threshold: int = 5, cooldown_sec: float = 60.0,
                 half_open_max_calls: int = 1):
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self.half_open_max_calls = half_open_max_calls
        self._state = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at: Optional[float] = None
        self._half_open_calls = 0

    @property
    def state(self) -> str:
        if self._state == "OPEN" and self._opened_at:
            if time.time() - self._opened_at >= self.cooldown_sec:
                self._state = "HALF_OPEN"
                self._half_open_calls = 0
        return self._state

    def allow_request(self) -> bool:
        state = self.state
        if state == "CLOSED":
            return True
        elif state == "OPEN":
            return False
        elif state == "HALF_OPEN":
            if self._half_open_calls < self.half_open_max_calls:
                self._half_open_calls += 1
                return True
            return False
        return False

    def record_success(self):
        self._consecutive_failures = 0
        self._state = "CLOSED"
        self._half_open_calls = 0

    def record_failure(self):
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._state = "OPEN"
            self._opened_at = time.time()

    def get_status(self) -> Dict:
        return {
            "state": self.state,
            "consecutive_failures": self._consecutive_failures,
            "failure_threshold": self.failure_threshold,
            "cooldown_sec": self.cooldown_sec,
            "opened_at": self._opened_at,
        }


# Global circuit breaker instance
_circuit_breaker = CircuitBreaker()
get_circuit_breaker = lambda: _circuit_breaker


# ─────────────────────────────────────────────────────────────────────────────
# OLLAMA CLIENT (local Ollama server)
# ─────────────────────────────────────────────────────────────────────────────
class OllamaClient:
    """Client for Ollama server running local models like qwen3.5:9b."""

    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = (os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")

    def generate_text(self, prompt: str, api_key: str = "",
                      system_instruction: str = "",
                      temperature: float = 0.3, max_tokens: int = 8192,
                      model: str = None) -> Dict:
        """
        Generate text using a local Ollama model.
        Returns dict with keys: text, error, model_used, elapsed_sec.
        """
        model_name = model or self.model
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        if system_instruction:
            payload["system"] = system_instruction

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
                data = json.loads(body)
                return {
                    "text": data.get("response", ""),
                    "error": None,
                    "elapsed_sec": 0.0,
                    "model_used": model_name,
                    "model_used_full": model_name,
                }
        except Exception as exc:
            return {"text": "", "error": str(exc),
                    "model_used": None, "elapsed_sec": 0.0}

    def generate_json(self, prompt: str, temperature: float = 0.2,
                      max_tokens: int = 8192, system_instruction: str = "",
                      model: str = None) -> Dict:
        payload = {
            "model": model or self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        if system_instruction:
            payload["system"] = system_instruction

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
                data = json.loads(body)
                text = data.get("response", "")
                try:
                    parsed = json.loads(text)
                    return {"text": json.dumps(parsed), "error": None,
                            "model_used": model or self.model}
                except Exception:
                    return {"text": text, "error": None,
                            "model_used": model or self.model,
                            "raw_text": text}
        except Exception as exc:
            return {"text": "", "error": str(exc),
                    "model_used": None, "elapsed_sec": 0.0}


# ─────────────────────────────────────────────────────────────────────────────
# ONE-SHOT TEXT GENERATION (RAG answers, marketing content)
# ─────────────────────────────────────────────────────────────────────────────
def generate_text(
    prompt: str,
    api_key: str = "",
    system_instruction: str = "",
    temperature: float = 0.3,
    model: Optional[str] = None,
    db_path: Optional[str] = None,
    feature: str = "general",
) -> Dict:
    """
    One-shot text generation.
    If USE_OLLAMA=true env var is set, uses local Ollama (qwen3.5:9b by default).
    Otherwise uses Gemini API.
    """
    # Check if we should use Ollama locally
    use_ollama = os.environ.get("USE_OLLAMA", "false").lower() == "true"

    if use_ollama:
        client = OllamaClient()
        return client.generate_text(
            prompt=prompt,
            api_key=api_key,
            system_instruction=system_instruction,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model or os.environ.get("OLLAMA_MODEL", "qwen3.5:9b"),
        )

    if not api_key:
        return {"text": "", "error": "No API key provided",
                "model_used": None, "elapsed_sec": 0.0}

    # Circuit breaker check
    cb = get_circuit_breaker()
    if not cb.allow_request():
        return {
            "text": "",
            "error": f"Circuit breaker is OPEN. Service temporarily unavailable. "
                     f"Try again in {cb.cooldown_sec}s.",
            "model_used": None, "elapsed_sec": 0.0,
            "circuit_breaker": cb.get_status(),
        }

    from google.genai import types
    chain = [model] if model else MODEL_FALLBACK_CHAIN

    def _try_models(fn: Callable[[str], Dict], chain: List[str]) -> Dict:
        attempts = []
        for model_name in chain:
            result = fn(model_name)
            attempts.append({"model": model_name, "error": result.get("error")})
            if result.get("error") is None:
                result["model_used"] = model_name
                result["fallback_attempts"] = attempts
                return result
        return {
            "text": "", "error": "All models in fallback chain failed",
            "fallback_attempts": attempts, "model_used": None,
        }

    def _attempt(model_name: str) -> Dict:
        t0 = time.time()
        try:
            client = _get_client(api_key)
            config = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_instruction or None,
            )
            resp = client.models.generate_content(
                model=model_name, contents=prompt, config=config,
            )
            elapsed = round(time.time() - t0, 2)
            cb.record_success()
            if db_path:
                _log_observability(feature, model_name, db_path, resp, elapsed, success=True)
            return {"text": resp.text.strip(), "error": None,
                    "elapsed_sec": elapsed, "model_used": model_name}
        except Exception as exc:
            elapsed = round(time.time() - t0, 2)
            cb.record_failure()
            if db_path:
                _log_observability(feature, model_name, db_path, None,
                                   elapsed, success=False, error=str(exc))
            return {"text": "", "error": str(exc), "elapsed_sec": elapsed}

    return _try_models(_try_models, chain)


def generate_json(
    prompt: str,
    api_key: str = "",
    system_instruction: str = "",
    temperature: float = 0.2,
    model: Optional[str] = None,
    db_path: Optional[str] = None,
    feature: str = "general",
) -> Dict:
    """Same as generate_text but requests structured JSON output."""
    use_ollama = os.environ.get("USE_OLLAMA", "false").lower() == "true"

    if use_ollama:
        client = OllamaClient()
        return client.generate_json(
            prompt=prompt,
            api_key=api_key,
            system_instruction=system_instruction,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model or os.environ.get("OLLAMA_MODEL", "qwen3.5:9b"),
        )

    if not api_key:
        return {"text": "", "error": "No API key provided",
                "model_used": None, "elapsed_sec": 0.0}

    from google.genai import types
    chain = [model] if model else MODEL_FALLBACK_CHAIN

    def _try_models(fn: Callable[[str], Dict], chain: List[str]) -> Dict:
        attempts = []
        for model_name in chain:
            result = fn(model_name)
            attempts.append({"model": model_name, "error": result.get("error")})
            if result.get("error") is None:
                result["model_used"] = model_name
                result["fallback_attempts"] = attempts
                return result
        return {
            "text": "", "error": "All models in fallback chain failed",
            "fallback_attempts": attempts, "model_used": None,
        }

    def _try_models(fn: Callable[[str], Dict], chain: List[str]) -> Dict:
        attempts = []
        for model_name in chain:
            result = fn(model_name)
            attempts.append({"model": model_name, "error": result.get("error")})
            if result.get("error") is None:
                result["model_used"] = model_name
                result["fallback_attempts"] = attempts
                return result
        return {
            "text": "", "error": "All models in fallback chain failed",
            "fallback_attempts": attempts, "model_used": None,
        }

    def _try_models(fn: Callable[[str], Dict], chain: List[str]) -> Dict:
        attempts = []
        for model_name in chain:
            result = fn(model_name)
            attempts.append({"model": model_name, "error": result.get("error")})
            if result.get("error") is None:
                result["model_used"] = model_name
                result["fallback_attempts"] = attempts
                return result
        return {
            "text": "", "error": "All models in fallback chain failed",
            "fallback_attempts": attempts, "model_used": None,
        }

    def _try_models(fn: Callable[[str], Dict], chain: List[str]) -> Dict:
        attempts = []
        for model_name in chain:
            result = fn(model_name)
            attempts.append({"model": model_name, "error": result.get("error")})
            if result.get("error") is None:
                result["model_used"] = model_name
                result["fallback_attempts"] = attempts
                return result
        return {
            "text": "", "error": "All models in fallback chain failed",
            "fallback_attempts": attempts, "model_used": None,
        }

    def _try_models(fn: Callable[[str], Dict], chain: List[str]) -> Dict:
        attempts = []
        for model_name in chain:
            result = fn(model_name)
            attempts.append({"model": model_name, "error": result.get("error")})
            if result.get("error") is None:
                result["model_used"] = model_name
                result["fallback_attempts"] = attempts
                return result
        return {
            "text": "", "error": "All models in fallback chain failed",
            "fallback_attempts": attempts, "model_used": None,
        }

    return _try_models(_try_models, chain)

    def _attempt(model_name: str) -> Dict:
        t0 = time.time()
        try:
            client = _get_client(api_key)
            config = types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_instruction or None,
                response_mime_type="application/json",
            )
            resp = client.models.generate_content(
                model=model_name, contents=prompt, config=config,
            )
            elapsed = round(time.time() - t0, 2)
            cb.record_success()
            if db_path:
                _log_observability(feature, model_name, db_path, resp, elapsed, success=True)
            return {"text": resp.text.strip(), "error": None,
                    "elapsed_sec": elapsed}
        except Exception as exc:
            elapsed = round(time.time() - t0, 2)
            cb.record_failure()
            if db_path:
                _log_observability(feature, model_name, db_path, None,
                                   elapsed, success=False, error=str(exc))
            return {"text": "", "error": str(exc), "elapsed_sec": elapsed}

    return _try_models(_try_models, chain)