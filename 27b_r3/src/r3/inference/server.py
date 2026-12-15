"""Start a loopback vLLM service and verify its reasoning behavior."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..session.protocol import PROTOCOL, THINKING_TOKENS
from .client import thinking_options


def request(url, payload=None, timeout=240, *, discard_body=False):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read()
            if discard_body:
                return None
            if response.headers.get_content_type() == "application/json":
                return json.loads(raw) if raw else None
            return raw.decode()
    except HTTPError as exc:
        raise RuntimeError(f"{url}: {exc.code} {exc.read().decode(errors='replace')}") from exc


def check_reasoning_budget(url, cache, reasoning_config, *, base_model=PROTOCOL.model, verify_off=False):
    budget = min(4, THINKING_TOKENS)
    vocab = json.loads((cache / "tokenizer.json").read_text(encoding="utf-8"))
    special = {t["content"]: t["id"] for t in vocab["added_tokens"]}
    end_id = special[reasoning_config["reasoning_end_str"]]
    start_id = special[reasoning_config["reasoning_start_str"]]

    if budget:
        response = request(url + "/v1/chat/completions", {
            "model": base_model, "messages": [{"role": "user", "content": "What is 397 times 241?"}],
            "temperature": 0.0, "max_tokens": 32, "return_token_ids": True, **thinking_options(budget),
        })
        generated = response["choices"][0]["token_ids"]
        if end_id not in generated[:budget + 1]:
            raise RuntimeError(f"vLLM budget check failed: no end-of-thinking token in first {budget + 1} tokens")
        print(f"vLLM budget check: reasoning ended after {generated.index(end_id)} tokens (limit {budget})", flush=True)

    if verify_off or not budget:
        response = request(url + "/v1/chat/completions", {
            "model": base_model,
            "messages": [{"role": "user", "content": "What is 2 plus 2? Answer with just the digit."}],
            "temperature": 0.0, "max_tokens": 32, "return_token_ids": True, **thinking_options(0),
        })
        choice = response["choices"][0]
        generated = choice["token_ids"]
        message = choice["message"]
        content = (message.get("content") or "").strip()
        usage = (response.get("usage") or {}).get("completion_tokens_details") or {}
        if (not generated or choice["finish_reason"] != "stop" or not re.search(r"\b(?:4|four)\b", content, re.I)
                or message.get("reasoning") or message.get("reasoning_content")
                or start_id in generated or end_id in generated or usage.get("reasoning_tokens")):
            raise RuntimeError("vLLM thinking-off check failed: expected a direct answer with zero reasoning")
        print("vLLM thinking-off check: direct answer verified with no reasoning or generated thinking delimiters",
              flush=True)


@contextmanager
def serve(cache, config, output, *, base_model=PROTOCOL.model, child_env=None,
          api_server="vllm.entrypoints.openai.api_server", verify_thinking_off=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    max_loras = int(config.get("max_loras", 1))
    max_cpu_loras = max(max_loras, int(config.get("max_cpu_loras", max_loras)))
    flags = ["--host", "127.0.0.1", "--port", str(port), "--model", str(cache),
             "--served-model-name", base_model, "--enable-auto-tool-choice",
             "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
             "--enable-lora", "--max-lora-rank", str(config.get("max_lora_rank", 64)),
             "--max-loras", str(max_loras),
             "--max-cpu-loras", str(max_cpu_loras),
             "--max-model-len", str(config["max_model_len"]),
             "--max-num-seqs", str(config.get("max_num_seqs", 32)),
             "--gpu-memory-utilization", str(config["gpu_memory_utilization"])]
    if config.get("lora_target_modules"):
        flags.extend(["--lora-target-modules", *config["lora_target_modules"]])
    if config.get("attention_backend"):
        flags.extend(["--attention-backend", config["attention_backend"]])
    if config.get("reasoning_config"):
        flags.extend(["--reasoning-config", json.dumps(config["reasoning_config"])])
    if config.get("enable_prefix_caching") is False:
        flags.append("--no-enable-prefix-caching")
    cmd = [sys.executable, "-m", api_server, *flags]
    env = dict(os.environ if child_env is None else child_env, VLLM_ALLOW_RUNTIME_LORA_UPDATING="True", HF_HUB_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    log_path = Path(output) / "vllm.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        start = monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited with status {proc.returncode}; see {log_path}")
                try:
                    request(url + "/health", timeout=3)
                    break
                except (URLError, TimeoutError, RuntimeError):
                    if monotonic() - start >= 900:
                        raise TimeoutError(f"vLLM readiness timed out; see {log_path}")
                    sleep(2)
            if config.get("reasoning_config"):
                check_reasoning_budget(url, cache, config["reasoning_config"], base_model=base_model,
                                       verify_off=verify_thinking_off)
            yield url, monotonic() - start
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
