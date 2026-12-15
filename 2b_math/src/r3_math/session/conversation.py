"""Validate Python tool calls and cap their visible output."""

import json

from .protocol import OUTPUT_CAP, REPLY_TOKENS


BAD_CALL = "error: the only tool is python(code), with the code as one string"
CUT_REPLY = (f"Your last reply was cut off at the limit of {REPLY_TOKENS:,} tokens, so nothing in it was run. "
             "Continue with a shorter reply.")


class ContextLimit(Exception):
    """The conversation exceeds the model's context window."""


class SessionDead(Exception):
    """The Python session cannot run more code."""


def cut(text: str, cap: int = OUTPUT_CAP) -> str:
    if len(text) <= cap:
        return text
    head = cap * 3 // 4
    return f"{text[:head]}\n... [{len(text) - cap} characters cut] ...\n{text[len(text) - (cap - head):]}"


def _code(call: dict) -> str | None:
    function = call.get("function") or {}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    code = arguments.get("code") if isinstance(arguments, dict) else None
    return code if function.get("name") == "python" and isinstance(code, str) else None
