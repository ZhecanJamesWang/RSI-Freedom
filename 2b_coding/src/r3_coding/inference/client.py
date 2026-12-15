"""Sampling seeds and request settings for local inference."""

from .requests import request_seed, sampling_seed, thinking_options


__all__ = ["ModelServerError", "request_seed", "sampling_seed", "thinking_options"]


class ModelServerError(RuntimeError):
    """A transient failure in local model inference."""
