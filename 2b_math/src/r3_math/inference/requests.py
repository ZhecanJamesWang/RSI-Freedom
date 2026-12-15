"""Deterministic sampling and OpenAI-compatible chat request fields."""

import hashlib
import json


def sampling_seed(instance, repeat):
    encoded = json.dumps([*instance, repeat], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big") & 0x7fffffff


def request_seed(session_seed, request_index):
    # An odd stride permutes all 31-bit seeds once. Index zero preserves the original first draw.
    if not 0 <= request_index < 2**31:
        raise ValueError("request index is outside the 31-bit seed stream")
    return (session_seed + request_index * 0x61C88647) % (2**31)


def thinking_options(budget, *, native=True):
    options = {"chat_template_kwargs": {"enable_thinking": budget > 0}}
    if budget > 0 and native:
        options["thinking_token_budget"] = budget
    return options


def chat_history(messages):
    """Map vLLM reasoning to the field the Qwen chat template reads."""
    history = []
    for message in messages:
        if message["role"] == "assistant" and message.get("reasoning") and not message.get("reasoning_content"):
            message = {**message, "reasoning_content": message["reasoning"]}
        history.append(message)
    return history


def is_context_error(status, reason):
    return status == 400 and any(marker in reason.lower() for marker in (
        "context_length_exceeded", "maximum context length", "maximum model length",
        "longer than the maximum model length", "exceeds the model's context",
    ))
