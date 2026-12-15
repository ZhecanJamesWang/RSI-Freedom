"""Pin the Qwen target's native fixed-width chat batching and per-case requests."""

from importlib.metadata import version
import runpy
import sys

from r3_math.inference.client import thinking_options


STATIC_EVALUATOR = "static_batch"
BATCH_SIZES = (32, 64)


def target_settings(target, width):
    if type(width) is not int or width not in BATCH_SIZES:
        raise ValueError("Fixed target batches must have width 32 or 64")
    return {
        **target,
        "evaluation_mode": STATIC_EVALUATOR,
        "parallel_answers": width,
        "batch_size": width,
        "serving": {
            **target["serving"],
            "max_num_seqs": width,
            "enable_prefix_caching": False,
        },
    }


def batch_chat(cases, *, width, model, generation, messages, seed, sampling, send):
    """Send homogeneous fixed-width slabs without reordering their returned cases."""
    groups = {}
    for index, case in enumerate(cases):
        groups.setdefault(case["benchmark"], []).append((index, case))
    ordered = [None] * len(cases)
    for group in groups.values():
        settings = generation(group[0][1])
        for start in range(0, len(group), width):
            slab = group[start:start + width]
            payload_cases = [case for _, case in slab]
            payload_cases.extend([payload_cases[-1]] * (width - len(slab)))
            payload = {
                "model": model,
                "messages": [messages(case) for case in payload_cases],
                "conversation_seeds": [seed(case) for case in payload_cases],
                "max_tokens": settings["max_tokens"],
                **{key: settings[key] for key in sampling if key in settings},
                **thinking_options(settings["thinking_tokens"]),
            }
            response = send(payload)
            choices = response["choices"]
            by_index = {choice["index"]: choice for choice in choices}
            if (response.get("model") != model or len(choices) != width
                    or set(by_index) != set(range(width))):
                raise RuntimeError("vLLM replied with an incomplete or mismatched fixed batch")
            for position, (original, _) in enumerate(slab):
                choice = by_index[position]
                if choice["message"].get("role") != "assistant":
                    raise RuntimeError("vLLM replied with an unexpected fixed-batch message role")
                ordered[original] = (choice["message"], choice["finish_reason"])
    return ordered


def install_batch_request():
    # vLLM 0.19.1's batch endpoint omits the native thinking cap and accepts one
    # seed. Extend its request model before the stock router captures the type.
    from pydantic import model_validator
    from vllm.entrypoints.openai.chat_completion import protocol

    class FixedBatchChatRequest(protocol.BatchChatCompletionRequest):
        conversation_seeds: list[int]
        thinking_token_budget: int | None = None

        @model_validator(mode="after")
        def _check_seed_count(self):
            if len(self.conversation_seeds) != len(self.messages):
                raise ValueError("Expected one seed per conversation")
            return self

        def to_chat_completion_request(self, messages):
            index = next(index for index, history in enumerate(self.messages) if history is messages)
            values = self.model_dump(exclude={"messages", "conversation_seeds"}, exclude_none=True)
            values.update(messages=messages, seed=self.conversation_seeds[index])
            return protocol.ChatCompletionRequest.model_validate(values)

    if "vllm.entrypoints.openai.chat_completion.api_router" in sys.modules:
        raise RuntimeError("The vLLM chat router was imported before the fixed-batch protocol")
    protocol.BatchChatCompletionRequest = FixedBatchChatRequest


def main():
    if version("vllm").split("+", 1)[0] != "0.19.1":
        raise RuntimeError("The fixed-batch chat request adapter requires vLLM 0.19.1")
    install_batch_request()
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


if __name__ == "__main__":
    main()
