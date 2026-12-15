"""Start a loopback vLLM service and verify its reasoning behavior."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..session.protocol import PROTOCOL, THINKING_TOKENS
from .client import thinking_options


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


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


def check_reasoning_budget(url, cache, reasoning_config):
    budget = min(4, THINKING_TOKENS)
    vocab = json.loads((cache / "tokenizer.json").read_text(encoding="utf-8"))
    special = {t["content"]: t["id"] for t in vocab["added_tokens"]}
    prompt = "What is 397 times 241?"
    response = request(url + "/v1/chat/completions", {
        "model": PROTOCOL.model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": 32, "return_token_ids": True, **thinking_options(budget),
    })
    choice = response["choices"][0]
    generated = choice["token_ids"]
    end_id = special[reasoning_config["reasoning_end_str"]]
    if end_id not in generated[:budget + 1]:
        raise RuntimeError(f"vLLM budget check failed: no end-of-thinking token in first {budget + 1} tokens")
    print(f"vLLM budget check: reasoning ended after {generated.index(end_id)} tokens (limit {budget})", flush=True)


@contextmanager
def serve(cache, config, output):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    flags = ["--host", "127.0.0.1", "--port", str(port), "--model", str(cache),
             "--served-model-name", PROTOCOL.model, "--enable-auto-tool-choice",
             "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
             "--enable-lora", "--max-lora-rank", str(config.get("max_lora_rank", 64)),
             "--max-loras", str(config.get("max_loras", 1)),
             "--max-model-len", str(config["max_model_len"]), "--max-num-seqs", "32",
             "--gpu-memory-utilization", str(config["gpu_memory_utilization"])]
    if config.get("lora_target_modules"):
        flags.extend(["--lora-target-modules", *config["lora_target_modules"]])
    if config.get("reasoning_config"):
        flags.extend(["--reasoning-config", json.dumps(config["reasoning_config"])])
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", *flags]
    env = dict(os.environ, VLLM_ALLOW_RUNTIME_LORA_UPDATING="True", HF_HUB_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "vllm.log"
    with log_path.open("w") as log:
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
                check_reasoning_budget(url, cache, config["reasoning_config"])
            yield url, monotonic() - start
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
