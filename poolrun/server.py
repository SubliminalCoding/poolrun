"""
The OpenAI-compatible proxy server.

poolrun listens in FRONT of Ollama. Every chat completion passes through the
admission gate (:mod:`pool`) before any model load/switch happens, then is
forwarded to Ollama's native ``/api/chat`` with thinking-mode stripped, and the
response is translated back into the OpenAI chat-completion shape.

Endpoints:
  GET  /healthz               -> liveness
  GET  /status                -> truthful pool view (same as `poolrun status`)
  GET  /v1/models             -> OpenAI-shaped model list (proxied from ollama)
  POST /v1/chat/completions   -> admission-gated, thinking-stripped chat

Test/ops hook: send header ``X-Poolrun-Sim-Footprint-GB: <n>`` on a chat request
to run the admission ladder against a SIMULATED footprint WITHOUT loading a real
model — proves the refusal path without ever touching the pool.
"""
from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .admission import Decision
from .config import Config
from .ollama import OllamaClient, OllamaError
from .pool import PoolManager


def make_handler(cfg: Config, pool: PoolManager, client: OllamaClient):
    class Handler(BaseHTTPRequestHandler):
        server_version = "poolrun/0.1"

        # -- helpers --------------------------------------------------------
        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str, etype: str = "poolrun_error") -> None:
            self._send_json(code, {"error": {"message": message, "type": etype, "code": code}})

        def log_message(self, fmt, *args):  # quieter default logging
            pass

        # -- routing --------------------------------------------------------
        def do_GET(self):
            if self.path == "/healthz":
                self._send_json(200, {"ok": True, "service": "poolrun"})
            elif self.path in ("/status", "/v1/pool/status"):
                self._send_json(200, pool.status())
            elif self.path == "/v1/models":
                self._handle_models()
            else:
                self._error(404, f"no such route: {self.path}", "not_found")

        def do_POST(self):
            if self.path in ("/v1/chat/completions", "/chat/completions"):
                self._handle_chat()
            else:
                self._error(404, f"no such route: {self.path}", "not_found")

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        # -- /v1/models -----------------------------------------------------
        def _handle_models(self):
            try:
                models = client.list_models()
            except OllamaError as e:
                self._error(502, str(e), "upstream_error")
                return
            resident = pool.resident_model()
            data = [
                {
                    "id": m.get("name"),
                    "object": "model",
                    "created": 0,
                    "owned_by": "ollama",
                    "poolrun_resident": (m.get("name") == resident),
                }
                for m in models
            ]
            self._send_json(200, {"object": "list", "data": data})

        # -- /v1/chat/completions -------------------------------------------
        def _handle_chat(self):
            try:
                req = self._read_body()
            except json.JSONDecodeError:
                self._error(400, "request body is not valid JSON", "invalid_request")
                return

            model = req.get("model")
            messages = req.get("messages")
            if not model or not isinstance(messages, list):
                self._error(400, "must supply 'model' and a 'messages' array", "invalid_request")
                return

            # Test/ops hook: simulate an oversized footprint without loading.
            sim_hdr = self.headers.get("X-Poolrun-Sim-Footprint-GB")
            sim_fp = None
            if sim_hdr is not None:
                try:
                    sim_fp = float(sim_hdr)
                except ValueError:
                    self._error(400, "X-Poolrun-Sim-Footprint-GB must be a number", "invalid_request")
                    return

            # --- ADMISSION GATE ---
            result = pool.ensure_resident(model, sim_footprint_gb=sim_fp)
            if not result.admitted:
                code = 503
                etype = "admission_frozen" if result.decision is Decision.FROZEN else "admission_refused"
                self._error(code, "poolrun refused this load: " + result.reason, etype)
                return

            # A simulated request never reaches a real model — it exists only to
            # exercise the gate. Report the admit decision instead of proxying.
            if sim_fp is not None:
                self._send_json(200, {
                    "poolrun_simulation": True,
                    "decision": result.decision.value,
                    "reason": result.reason,
                    "footprint_gb": result.footprint_gb,
                    "projected_free_gb": round(result.projected_free_gb, 1),
                })
                return

            # --- FORWARD to ollama (thinking stripped) ---
            think = False if cfg.strip_thinking else None
            options = req.get("options") or {}
            for k in ("temperature", "top_p", "seed"):
                if k in req and k not in options:
                    options[k] = req[k]
            if "max_tokens" in req and "num_predict" not in options:
                options["num_predict"] = req["max_tokens"]

            try:
                resp = client.chat(model, messages, think=think,
                                   options=options or None, keep_alive=cfg.keep_alive)
            except OllamaError as e:
                self._error(502, str(e), "upstream_error")
                return

            self._send_json(200, self._to_openai(model, resp))

        @staticmethod
        def _to_openai(model: str, resp: dict) -> dict:
            msg = resp.get("message", {}) or {}
            prompt_tok = resp.get("prompt_eval_count", 0) or 0
            compl_tok = resp.get("eval_count", 0) or 0
            return {
                "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": msg.get("role", "assistant"), "content": msg.get("content", "")},
                    "finish_reason": "stop" if resp.get("done") else "length",
                }],
                "usage": {
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": compl_tok,
                    "total_tokens": prompt_tok + compl_tok,
                },
                "poolrun": {"thinking_stripped": True},
            }

    return Handler


def serve(cfg: Config) -> None:
    client = OllamaClient(cfg.ollama_url)
    pool = PoolManager(cfg, client)
    pool.start_watchdog()
    handler = make_handler(cfg, pool, client)
    httpd = ThreadingHTTPServer((cfg.listen_host, cfg.listen_port), handler)
    print(f"poolrun listening on http://{cfg.listen_host}:{cfg.listen_port}  ->  {cfg.ollama_url}")
    print(f"  headroom={cfg.min_headroom_gb:g}G floor={cfg.floor_gb:g}G swap_min={cfg.swap_min_gb:g}G "
          f"strip_thinking={cfg.strip_thinking} watchdog={cfg.watchdog_enabled}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pool.stop_watchdog()
        httpd.shutdown()
