"""
A tiny, dependency-free client for the Ollama HTTP API.

Only the surface poolrun needs: list local models (with on-disk sizes for
footprint estimation), list resident models, non-streaming chat, and explicit
load/unload for the hot-swap. Uses urllib so there are zero pip dependencies.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict, timeout: float | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise OllamaError(f"ollama POST {path} failed: {e}") from e

    def _get(self, path: str, timeout: float | None = None) -> dict:
        req = urllib.request.Request(self.base_url + path, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout or 10.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise OllamaError(f"ollama GET {path} failed: {e}") from e

    def list_models(self) -> list[dict]:
        """Local models available on disk. Each has name + size (bytes)."""
        return self._get("/api/tags").get("models", [])

    def running_models(self) -> list[dict]:
        """Models currently resident in the pool (truthful residency)."""
        return self._get("/api/ps").get("models", [])

    def disk_size(self, model: str) -> int | None:
        for m in self.list_models():
            if m.get("name") == model or m.get("model") == model:
                return m.get("size")
        return None

    def chat(self, model: str, messages: list[dict], think: bool | None,
             options: dict | None, keep_alive: str) -> dict:
        """Non-streaming native chat. ``think=False`` strips reasoning."""
        payload: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": keep_alive,
        }
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think
        return self._post("/api/chat", payload)

    def load(self, model: str, keep_alive: str) -> dict:
        """Make a model resident with an empty generate (ollama loads on demand)."""
        return self._post("/api/generate", {"model": model, "keep_alive": keep_alive})

    def unload(self, model: str) -> dict:
        """Evict a model immediately (keep_alive=0)."""
        return self._post("/api/generate", {"model": model, "keep_alive": 0})
