"""Use the stock vLLM chat endpoint for both serial and continuous scoring."""


def target_settings(target, mode, width):
    if (mode, width) not in {("serial", 1), ("continuous", 8)}:
        raise ValueError("Expected the serial or 8-request coding evaluator")
    return {**target, "evaluation_mode": mode, "parallel_answers": width, "batch_size": width,
            "serving": {**target["serving"], "max_num_seqs": width, "enable_prefix_caching": False}}


def parallel_answers(config, deadline):
    # Trial evaluations share a wall-clock budget and must stay serial in both profiles.
    return config["parallel_answers"] if deadline is None else 1
