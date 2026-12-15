"""Chat client for a local OpenAI-compatible vLLM endpoint."""
from http.client import IncompleteRead
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..session.protocol import REPLY_TOKENS, THINKING_TOKENS
from ..session.conversation import ContextLimit
from .requests import chat_history, is_context_error, request_seed, sampling_seed, thinking_options


class ModelServerError(RuntimeError):
    """A transient endpoint failure. The runner may restart this editing session."""

    def __init__(self, message, *, disconnected_route=None):
        super().__init__(message)
        self.disconnected_route = disconnected_route

    def wait_before_retry(self, seconds=90):
        """Probe a broken route using GET only; the next trial owns all inference requests."""
        if self.disconnected_route is None:
            return None
        url, alias = self.disconnected_route
        start = time.monotonic()
        deadline, probes, ready = start + seconds, 0, False
        while time.monotonic() < deadline:
            probes += 1
            try:
                with urlopen(url, timeout=min(4, max(.1, deadline - time.monotonic()))) as response:
                    models = json.load(response)["data"]
                ready = any(row.get("id") == alias for row in models)
            except (OSError, IncompleteRead, ValueError, KeyError, TypeError):
                pass
            if ready:
                break
            time.sleep(max(0, min(3, deadline - time.monotonic())))
        return {"ready": ready, "probes": probes, "seconds": time.monotonic() - start}


def sampling_defaults(model_directory):
    config = json.loads((Path(model_directory) / "generation_config.json").read_text(encoding="utf-8"))
    # The vLLM server loads the model's remaining generation defaults on startup.
    keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
    values = {key: config[key] for key in keys if key in config}
    if config.get("do_sample") is False:
        values["temperature"] = 0.0
    return values


class ModelChat:
    def __init__(self, endpoint, model, sampling, seed, *, use_thinking_budget=True, request_index=0):
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.session_seed = seed
        self.request_index = request_index
        self.options = {**sampling, "model": model, "max_tokens": REPLY_TOKENS,
                        **thinking_options(THINKING_TOKENS, native=use_thinking_budget)}
        self.response_metadata = []
        self.context_error = None
        self.last_prompt_token_ids = None

    def __call__(self, messages, tools):
        history = chat_history(messages)
        seed = request_seed(self.session_seed, self.request_index)
        body = {**self.options, "messages": history, "tools": tools, "seed": seed}
        request = Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=900) as response:
                data = json.load(response)
        except HTTPError as exc:
            reason = exc.read().decode("utf-8", errors="replace")
            if is_context_error(exc.code, reason):
                self.context_error = reason
                raise ContextLimit(reason) from exc
            if exc.code in (408, 429) or 500 <= exc.code < 600:
                raise ModelServerError(f"vLLM HTTP {exc.code}: {reason}") from exc
            raise RuntimeError(f"vLLM HTTP {exc.code}: {reason}") from exc
        except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
            raise ModelServerError(f"vLLM request failed: {exc}", disconnected_route=(
                self.url.removesuffix("/chat/completions") + "/models", self.options["model"])) from exc
        choice = data["choices"][0]
        message = choice["message"]
        if message.get("role") != "assistant":
            raise ValueError("vLLM returned a malformed assistant message")
        # Response-level fields never enter the model's conversation history.
        self.response_metadata.append({"usage": data.get("usage"), "finish_reason": choice["finish_reason"],
                                       "request_index": self.request_index, "request_seed": seed,
                                       **({"served_model": data["model"]} if "model" in data else {})})
        # A cut reply consumed a draw. A failed request must replay at the same index.
        self.request_index += 1
        self.last_prompt_token_ids = data.get("prompt_token_ids")
        return message, choice["finish_reason"] == "length"
