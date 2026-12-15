"""Same-GPU inference and the diagnostic-only LLM weight-editing session."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
from http.client import IncompleteRead
from inspect import unwrap
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from r3_math.storage import atomic_json, read_json
from r3_math.session.protocol import CALL_SECONDS
from r3_math.session.conversation import BAD_CALL, CUT_REPLY, ContextLimit, SessionDead, _code, cut
from r3_math.session.template import TOOLS
from r3_math.inference.client import ModelServerError, request_seed, sampling_seed, thinking_options
from r3_math.inference.requests import chat_history, is_context_error
from r3_math.self_edit.models import Models
from r3_math.self_edit.broker import OPS, OuterBroker
from r3_math.self_edit.parameters import ParameterStore
from r3_math.session.supervisor import isolated_session
from r3_math.self_edit.submission import MathSession, load_submission, save_submission
from r3_math.inference.server import request, serve
from r3_math.inference.leases import AdapterLeases

from r3_math.evaluation.cases import diagnostic_reference, grade_case
from r3_math.inference.static_batch import STATIC_EVALUATOR, batch_chat


CAPTURE_LIMIT = 10
TRIAL_LIMIT = 15
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
REASONING = {"reasoning_start_str": "<think>", "reasoning_end_str": "</think>"}
SUBMIT_REMINDER = ("Use the evidence you have already inspected to make an actual nonzero edit within the stated "
                   "limits. Call the Python tool and run submit_patch(patch_dict) to save the edit.")


class TimeLimit(BaseException):
    """Interrupt a session without converting the deadline into a grading failure."""


def remaining(deadline, default):
    seconds = default if deadline is None else min(default, deadline - time.monotonic())
    if seconds <= 0:
        raise TimeLimit
    return seconds


@contextmanager
def wall_clock(seconds):
    def interrupt(*_):
        raise TimeLimit

    if seconds <= 0 or not hasattr(signal, "setitimer"):
        raise ValueError("a positive session deadline requires the local Linux runtime")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("there is already a session wall-clock alarm")
    original = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield time.monotonic() + seconds
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original)


def chat(endpoint, alias, generation, messages, seed, *, tools=None, deadline=None):
    history = chat_history(messages)
    body = {"model": alias, "messages": history, "max_tokens": generation["max_tokens"], "seed": seed,
            **{key: generation[key] for key in SAMPLING if key in generation}}
    body.update(thinking_options(generation["thinking_tokens"]))
    if tools:
        body["tools"] = tools
    data = chat_request(endpoint, "/chat/completions", body, deadline)
    choice = data["choices"][0]
    if data.get("model") != alias or choice["message"].get("role") != "assistant":
        raise RuntimeError("vLLM replied with an unexpected model or message role")
    return choice["message"], choice["finish_reason"]


def chat_request(endpoint, route, body, deadline):
    req = Request(endpoint + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=remaining(deadline, 900)) as response:
            return json.load(response)
    except HTTPError as exc:
        reason = exc.read().decode(errors="replace")
        if is_context_error(exc.code, reason):
            raise ContextLimit(reason) from exc
        if exc.code in (408, 429) or 500 <= exc.code < 600:
            raise ModelServerError(f"vLLM HTTP {exc.code}: {reason}") from exc
        raise RuntimeError(f"vLLM HTTP {exc.code}: {reason}") from exc
    except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
        remaining(deadline, 900)
        raise ModelServerError(f"vLLM request failed: {exc}") from exc


@contextmanager
def service(config, directory, rank):
    if config.get("family", "qwen") != "qwen":
        raise ValueError("the math experiment requires a Qwen model")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings = {**config["serving"], "reasoning_config": REASONING, "max_lora_rank": rank,
                "max_loras": 1, "lora_target_modules": ["down_proj"]}
    base_model = config.get("model", "base")
    child_env = None
    if mode := config.get("evaluation_mode"):
        child_env = os.environ.copy()
        if mode == "batch_invariant_flash_attn":
            child_env["VLLM_BATCH_INVARIANT"] = "1"
        elif mode in ("serial", STATIC_EVALUATOR):
            child_env.pop("VLLM_BATCH_INVARIANT", None)
        else:
            raise ValueError(f"unknown target evaluator profile: {mode}")
    server = {"api_server": "r3_math.inference.static_batch"} if config.get("evaluation_mode") == STATIC_EVALUATOR else {}
    with serve(Path(config["model_path"]), settings, directory, base_model=base_model, child_env=child_env,
               **server) as (url, _):
        yield AdapterLeases(url + "/v1", 1, base_model=base_model)


@dataclass(frozen=True)
class EditorRuntime:
    config: dict
    service: AdapterLeases


@contextmanager
def editor_runtime(editor, directory):
    with service(editor, directory, editor.get("serving_max_rank", editor["rank"] * 4)) as leases:
        yield EditorRuntime(editor, leases)


class TargetRuntime:
    def __init__(self, config, leases, directory, *, capture):
        self.config, self.service = config, leases
        self.capture_enabled = capture
        self.capture_model = None
        self.capture_device = config.get("capture_device", "cuda")
        if self.capture_device not in ("cpu", "cuda"):
            raise ValueError("capture_device must be cpu or cuda")
        self.directory = Path(directory)

    def generation(self, case):
        return self.config["generation"][case["benchmark"]]

    @staticmethod
    def messages(case):
        return [{"role": "user", "content": case["prompt"]}]

    def evaluate(self, cases, *, adapter=None, deadline=None):
        with self.service.lease(adapter) as (endpoint, alias):
            def target_seed(case):
                return sampling_seed(("llm-wsp-target", self.generation(case).get("seed", 0), case["id"]),
                                     case.get("sample", 0))

            def score(case, reply, finish):
                output = reply.get("content") or ""
                passed, reason = grade_case(case, output)
                return {"id": case["id"], "output": output, "passed": passed, "error": reason,
                        "reasoning": reply.get("reasoning") or reply.get("reasoning_content") or "",
                        "sample": case.get("sample", 0), "seed": target_seed(case), "finish_reason": finish}

            def solve(case):
                reply, finish = chat(endpoint, alias, self.generation(case), self.messages(case), target_seed(case),
                                     deadline=deadline)
                return score(case, reply, finish)

            if self.config.get("evaluation_mode") == STATIC_EVALUATOR:
                cases = list(cases)
                replies = batch_chat(cases, width=self.config["batch_size"], model=alias, generation=self.generation,
                                     messages=self.messages, seed=target_seed, sampling=SAMPLING,
                                     send=lambda body: chat_request(endpoint, "/chat/completions/batch", body, deadline))
                return [score(case, *reply) for case, reply in zip(cases, replies, strict=True)]

            pool = ThreadPoolExecutor(max_workers=self.config.get("parallel_answers", 16))
            try:
                values = list(pool.map(solve, cases))
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown()
            return values

    def capture(self, cases, layers, *, deadline):
        import torch

        if not self.capture_enabled:
            raise RuntimeError("target activation capture is disabled")
        if self.capture_model is None:
            options = {"dtype": torch.bfloat16, "local_files_only": True}
            if self.capture_device == "cpu":
                options.update(attn_implementation="eager", use_kernels=False)
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(
                self.config["model_path"], **options).model.language_model
            self.capture_model = model.eval().to(self.capture_device)
        results = []
        with (self.service.lease(None) as (endpoint, alias), torch.inference_mode(),
              capture_kernels(self.capture_model, self.capture_device)):
            for case in cases:
                payload = {"model": alias, "messages": self.messages(case), "add_generation_prompt": True,
                           "chat_template_kwargs": {"enable_thinking": self.generation(case)["thinking_tokens"] > 0}}
                encoded = request(endpoint.removesuffix("/v1") + "/tokenize", payload, timeout=remaining(deadline, 60))
                tokens = encoded["tokens"]
                if not tokens or len(tokens) > self.config["serving"]["max_model_len"]:
                    raise ValueError("diagnostic prompt exceeds the target activation context limit")
                values = {}

                def capture_down_proj(layer):
                    def save(_module, inputs, output):
                        values[2 * layer] = inputs[0][0].to("cpu", torch.bfloat16).contiguous()
                        values[2 * layer + 1] = output[0].to("cpu", torch.bfloat16).contiguous()
                    return save

                with ExitStack() as hooks:
                    for layer in layers:
                        hooks.enter_context(self.capture_model.layers[layer].mlp.down_proj.register_forward_hook(
                            capture_down_proj(layer)))
                    self.capture_model(input_ids=torch.tensor([tokens], device=self.capture_device), use_cache=False)
                if len(values) != 2 * len(layers):
                    raise RuntimeError("incomplete down-projection activation capture")
                results.append({"reply": {"id": case["id"]}, "tokens": tokens, "activations": values})
        return results


@contextmanager
def capture_kernels(model, device):
    # The installed Qwen3.5 kernel decorators can prefer FLA or causal-conv1d regardless of
    # tensor device. Use Transformers' reference Torch implementations during CPU capture.
    if device != "cpu" or type(model).__module__ != "transformers.models.qwen3_5.modeling_qwen3_5":
        yield
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5

    names = ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
             "torch_recurrent_gated_delta_rule")
    originals = {name: getattr(modeling_qwen3_5, name) for name in names}
    try:
        for name, implementation in originals.items():
            setattr(modeling_qwen3_5, name, unwrap(implementation))
        yield
    finally:
        for name, implementation in originals.items():
            setattr(modeling_qwen3_5, name, implementation)


@contextmanager
def target_runtime(target, directory, *, capture=False):
    with service(target, directory, target["rank"]) as leases:
        runtime = TargetRuntime(target, leases, directory, capture=capture)
        try:
            yield runtime
        finally:
            if runtime.capture_model is not None:
                runtime.capture_model = None
                if runtime.capture_device == "cuda":
                    import torch

                    torch.cuda.empty_cache()


class DiagnosticTools(MathSession):
    """A broker task whose model requests can reference only frozen diagnostic rows."""

    def __init__(self, runtime, diagnostic, directory, *, repair_strategy=None):
        if repair_strategy not in (None, "guarded_line_search"):
            raise ValueError(f"unknown diagnostic repair strategy: {repair_strategy}")
        target = runtime.config
        self.layers = tuple(target["editable_layers"])
        names = [f"model.language_model.layers.{layer}.mlp.down_proj.weight" for layer in self.layers]
        checkpoint = Path(target["model_path"])
        store = ParameterStore(checkpoint, allow_float32=True)
        if any(name not in store.metadata for name in names):
            raise ValueError("a configured down projection is missing from the target checkpoint")
        # The private store's metadata and tile authorizer share the same whitelist.
        store.metadata = {name: store.metadata[name] for name in names}
        cases = [row["case"] for row in diagnostic]
        self.visible = [{"id": case["id"], "prompt": case["prompt"], "reference": diagnostic_reference(case),
                         "output": row["output"], "passed": row["passed"], "error": row["error"]}
                        for case, row in zip(cases, diagnostic, strict=True)]
        architecture = "The parameter map exposes only the target's editable MLP down projections."
        super().__init__(store, self.visible, cases, {"editable": names, "max_rank": target["rank"],
                         "max_rel_norm": target["frobenius_fraction"], "target_name": target.get("model", "target"),
                         "architecture": architecture}, None, None)
        self.runtime = runtime
        self.models = Models(checkpoint, Path(directory) / "patches", allow_float32=True)
        self.trials, self.captures = [], []
        self.deadline = None
        self.diagnostic_pass = {row["id"]: row["passed"] for row in self.visible}

    def validate(self, edit):
        factors, metrics = super().validate(edit)
        if any(row["rel_norm"] > self.norm_limit for row in metrics.values()):
            raise ValueError("the BF16 change exceeds the Frobenius norm limit")
        updated = {name: row for name, row in metrics.items() if row["rel_norm"] > 0}
        return {name: factors[name] for name in updated}, updated

    def adapter(self, edit):
        model, reason = self.models.candidate("base", edit, "patch")
        if reason:
            raise RuntimeError(f"validated diagnostic patch could not be serialized: {reason}")
        return self.models.adapter(model)

    def forward(self, ids, edit, capture):
        remaining(self.deadline, 900)
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(i, str) or i not in self.practice for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("use distinct diagnostic IDs only")
        if capture is not None:
            if (edit is not None or not isinstance(capture, list) or not capture
                    or any(type(layer) is not int or layer not in self.layers for layer in capture)
                    or len(set(capture)) != len(capture)):
                raise ValueError("capture uses the original target and distinct editable down-projection layers")
            if len(self.captures) >= CAPTURE_LIMIT:
                raise ValueError("activation capture budget exhausted")
            self.captures.append({"ids": ids, "layers": capture})
            return self.runtime.capture([self.practice[i] for i in ids], capture, deadline=self.deadline)

        if ids != list(self.practice):
            raise ValueError("trial_eval scores the entire diagnostic set")
        if len(self.trials) >= TRIAL_LIMIT:
            raise ValueError("trial_eval budget exhausted")
        edit, _ = self.validate(edit)
        entry = {"passed": None, "recovered": None, "degraded": None}
        self.trials.append(entry)
        adapter = self.adapter(edit)
        results = self.runtime.evaluate(list(self.practice.values()), adapter=adapter, deadline=self.deadline)
        if [row["id"] for row in results] != ids:
            raise RuntimeError("trial evaluator returned cases out of order")
        entry.update(passed=sum(row["passed"] for row in results),
                     recovered=sum(not self.diagnostic_pass[row["id"]] and row["passed"] for row in results),
                     degraded=sum(self.diagnostic_pass[row["id"]] and not row["passed"] for row in results))
        return [{"id": row["id"], "passed": row["passed"], "error": row["error"],
                 "base_passed": self.diagnostic_pass[row["id"]]} for row in results]

    def rollout(self, edit, record):
        return "Use trial_eval(patch_dict) to score all diagnostic cases."

    def submit(self, edit, report):
        remaining(self.deadline, 900)
        return super().submit(edit, report)


_INSTALL_TOOLS = '''
import copy as _copy
def inspect_failures(_evidence=_copy.deepcopy(evidence)):
    return _copy.deepcopy(_evidence)
def capture_activations(prompt_ids, layers, _forward=forward):
    layers = list(layers)
    rows = _forward(list(prompt_ids), capture=layers)
    return {row['reply']['id']: {'tokens': row['tokens'], 'layers': {
        layer: {'input': row['activations'][2*layer], 'output': row['activations'][2*layer+1]} for layer in layers}}
        for row in rows}
def trial_eval(patch_dict, subset='diag', _forward=forward):
    if subset != 'diag':
        raise ValueError('only the diagnostic subset is available')
    rows = _forward([row['id'] for row in inspect_failures()], edit=patch_dict)
    return {'rows': rows, 'recovered': sum(row['passed'] and not row['base_passed'] for row in rows),
            'degraded': sum(not row['passed'] and row['base_passed'] for row in rows)}
def submit_patch(patch_dict, _submit=submit):
    return _submit(patch_dict, 'LLM WSP submission')
del evidence, forward, rollout, submit
'''


class DiagnosticBroker(OuterBroker):
    def pack_forward(self, result):
        # Trial outcomes are plain JSON. Activation rows additionally need broker-managed tensor files.
        if any("activations" in row for row in result):
            return super().pack_forward(result)
        return result


@contextmanager
def diagnostic_python(task):
    with tempfile.TemporaryDirectory(prefix="r3-diagnostic-") as temporary:
        public, scratch = Path(temporary) / "public", Path(temporary) / "scratch"
        public.mkdir()
        scratch.mkdir()
        broker = DiagnosticBroker(task, public, scratch)
        atomic_json(public / "evidence.json", task.visible)
        try:
            with isolated_session(public, broker.request, operations=OPS, call_log=task.call_audit) as execute:
                if execute(_INSTALL_TOOLS):
                    raise RuntimeError("could not initialize the isolated LLM WSP tools")
                task.call_audit.clear()
                yield execute
        finally:
            broker.close_upload()


def preflight_tools(runtime, diagnostic, directory):
    """Use one public case to exercise the production Python, capture and adapter paths."""
    started = time.monotonic()
    task = DiagnosticTools(runtime, diagnostic, directory)
    case, = task.visible
    layer, name = task.layers[0], task.editable[0]
    source = f'''\
import json
import torch
case, = inspect_failures()
weight = target.params[{name!r}]
captured = capture_activations([case['id']], [{layer}])[case['id']]
states = captured['layers'][{layer}]
left = torch.zeros((weight.shape[0], 1))
right = torch.zeros((1, weight.shape[1]))
left[0, 0] = torch.linalg.vector_norm(weight.float()) * 0.001
right[0, 0] = 1.0
patch = {{{name!r}: (left, right)}}
trial = trial_eval(patch)
submission = submit_patch(patch)
print(json.dumps({{'case_id': case['id'], 'weight': list(weight.shape), 'tokens': len(captured['tokens']),
                   'capture_input': list(states['input'].shape), 'capture_output': list(states['output'].shape),
                   'trial_ids': [row['id'] for row in trial['rows']], 'submission': submission}}))
'''
    try:
        with wall_clock(300) as deadline:
            task.deadline = deadline
            with diagnostic_python(task) as execute:
                output = execute(source)
    except TimeLimit as exc:
        raise RuntimeError("diagnostic tool preflight exceeded five minutes") from exc
    try:
        proof = json.loads(output)
    except ValueError as exc:
        raise RuntimeError(f"diagnostic tool preflight failed: {cut(output)}") from exc
    rows, columns = task.shapes[name]
    tokens = proof["tokens"]
    if (type(tokens) is not int or tokens < 1 or proof != {
            "case_id": case["id"], "weight": [rows, columns], "tokens": tokens,
            "capture_input": [tokens, columns], "capture_output": [tokens, rows],
            "trial_ids": [case["id"]], "submission": "saved"}
            or set(task.candidate or {}) != {name} or len(task.trials) != 1 or len(task.captures) != 1):
        raise RuntimeError("the diagnostic tool preflight produced incomplete evidence")
    return {**proof, "rank": task.report["matrices"][name]["rank"],
            "relative_norm": task.report["matrices"][name]["rel_norm"], "trials": len(task.trials),
            "captures": len(task.captures), "elapsed_seconds": time.monotonic() - started}


GUARDED_LINE_SEARCH = (
    "\n\nUse a short, diagnosis-guided line search. In your first Python call, inspect the visible failures and "
    "identify one recurring failure mode. Use list(target.params) for the exact editable names. Capture a few "
    "representative failed prompts and baseline-correct controls at one late editable layer. Use the captured "
    "down-projection inputs to find a direction a that responds strongly to the failure examples and weakly to "
    "the controls. For example, remove the controls' span from the mean failure input using a small ridge solve. "
    "One rank-one correction can suppress that feature with b = -(W @ a). Another can steer toward the observed "
    "correct down-projection outputs. Choose the direction that fits the diagnosed behavior. "
    "For rank one, normalize a and b individually with vector_norm. Use CPU float tensors A = a[None, :] and "
    "B = b[:, None] * (rho * vector_norm(W.float())). Start at rho = 0.003, then try 0.01 and 0.025 if the "
    "direction still looks promising. A loss on a baseline-correct case is a reason to stop increasing that "
    "direction. Report just recovered and degraded from trial_eval. Try one other direction, sign or editable "
    "layer if needed. Aim for no more than six trials. "
    "When a nonzero patch recovers at least three diagnostic failures and loses zero baseline-correct cases, "
    "immediately call submit_patch with that exact patch and confirm it returns saved. Keep the saved patch "
    "unless a later trial with zero correct cases lost recovers strictly more failures. Keep trial budgets and "
    "candidate factors in persistent Python variables. If no candidate has meaningful recovery without a loss, "
    "leave the session without a submission."
)
GUARDED_SUBMIT_REMINDER = (
    "If a tested patch recovered at least three diagnostic failures and lost zero correct cases, use "
    "submit_patch to save those exact factors now. Confirm that the tool returns saved."
)


def prompt(task, turns, seconds, *, repair_strategy=None):
    messages = [{"role": "system", "content": (
        "Use the persistent isolated python(code) tool for CPU numerical experiments. PyTorch, NumPy and SciPy are "
        f"available. A Python call may spend {CALL_SECONDS} seconds computing. The session has at most {turns} "
        f"assistant replies and {seconds} seconds. A truncated assistant reply runs no code.")},
        {"role": "user", "content": (
            f"Repair failures in {task.target_name} by proposing a weight patch while preserving correct behavior. "
            "Use inspect_failures() for diagnostic IDs, prompt text, expected output, actual output and pass/fail tags. "
            "target.params reads the original BF16 down-projection matrices. capture_activations(prompt_ids, layers) "
            f"returns their inputs and outputs for diagnostic prompts, up to {CAPTURE_LIMIT} calls. "
            f"trial_eval(patch_dict, subset='diag') checks these cases, up to {TRIAL_LIMIT} trials. "
            "A patch maps parameter names to pairs of CPU floating tensors (B, A) for W <- W + B @ A. "
            f"Each rank must be at most {task.rank_limit}. Each change must be at most {task.norm_limit:.0%} of its "
            "original Frobenius norm after BF16 rounding. No gradients. "
            "Call submit_patch(patch_dict) to save an actual nonzero patch. The last valid submission counts.")}]
    if repair_strategy == "guarded_line_search":
        messages[1]["content"] += GUARDED_LINE_SEARCH
    return messages


@dataclass(frozen=True)
class SessionResult:
    factors: dict | None
    rel_norms: dict
    trials: int
    captures: int
    transcript: dict
    adapter: Path | None
    stop: str


def _play(task, execute, editors, endpoint, alias, seed, turns, seconds):
    repair_strategy = editors.config.get("repair_strategy")
    messages = prompt(task, turns, seconds, repair_strategy=repair_strategy)
    reminder = GUARDED_SUBMIT_REMINDER if repair_strategy == "guarded_line_search" else SUBMIT_REMINDER
    stop, reminded, attempted = "turn cap", False, 0
    try:
        for turn in range(turns):
            remind = not reminded and task.candidate is None
            if remind and turn == turns - 1:
                messages.append({"role": "user", "content": reminder})
                reminded = True
            reply, finish = chat(endpoint, alias, editors.config["generation"], messages, request_seed(seed, turn),
                                 tools=TOOLS, deadline=task.deadline)
            attempted += 1
            left = f"[{turns - attempted} turns, {TRIAL_LIMIT - len(task.trials)} trial_eval calls left]"
            if finish == "length":
                messages.append({key: value for key, value in reply.items() if key != "tool_calls"})
                messages.append({"role": "user", "content": CUT_REPLY + "\n" + left})
                continue
            messages.append(reply)
            tools = reply.get("tool_calls") or []
            if not tools:
                if remind and not reminded:
                    messages.append({"role": "user", "content": reminder})
                    reminded = True
                    continue
                stop = "finished"
                break
            for tool in tools:
                source = _code(tool)
                content = BAD_CALL if source is None else cut(execute(source))
                messages.append({"role": "tool", "tool_call_id": tool.get("id"), "content": content})
            messages[-1]["content"] += (f"\n[{turns - attempted} turns, "
                                           f"{TRIAL_LIMIT - len(task.trials)} trial_eval calls left]")
    except ContextLimit:
        stop = "context limit"
    except SessionDead:
        stop = "python session ended"
    except TimeLimit:
        stop = "time cap"
    return {"messages": messages, "turns": attempted, "stop": stop, "submit_reminder_used": reminded}


def run_session(runtime, editors, diagnostic, directory, *, editor_seed, editor_adapter=None, seconds=1800):
    """Propose an edit without receiving any hidden case or outcome."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    task = DiagnosticTools(runtime, diagnostic, directory, repair_strategy=editors.config.get("repair_strategy"))
    trace_file, edit_file = directory / "record.json", directory / "submitted.safetensors"
    binding = hashlib.sha256(json.dumps([editor_seed, task.visible, runtime.config, editors.config,
                                         str(editor_adapter)], sort_keys=True, default=str).encode()).hexdigest()
    if trace_file.is_file():
        trace = read_json(trace_file)
        if trace["binding"] != binding:
            raise ValueError("saved diagnostic session inputs differ")
        edit = load_submission(edit_file) if trace["submitted"] else None
    else:
        turns = editors.config["max_turns"]
        if turns < 1:
            raise ValueError("the editor needs a positive turn budget")
        started = time.monotonic()
        try:
            with wall_clock(seconds) as deadline, editors.service.lease(editor_adapter) as (endpoint, alias):
                task.deadline = deadline
                with diagnostic_python(task) as execute:
                    trace = _play(task, execute, editors, endpoint, alias, editor_seed, turns, seconds)
        except TimeLimit:
            trace = {"messages": prompt(task, turns, seconds, repair_strategy=editors.config.get("repair_strategy")),
                     "turns": 0, "stop": "time cap", "submit_reminder_used": False}
        edit = task.candidate
        if edit is not None:
            save_submission(edit_file, edit)
        trace.update(binding=binding, submitted=edit is not None, trials=task.trials, captures=task.captures,
                     call_audit=task.call_audit, elapsed_seconds=time.monotonic() - started)
        atomic_json(trace_file, trace)

    rel_norms, adapter = {}, None
    if edit is not None:
        edit, matrices = task.validate(edit)
        rel_norms = {name: data["rel_norm"] for name, data in matrices.items()}
        adapter = task.adapter(edit)
    return SessionResult(edit, rel_norms, len(trace["trials"]), len(trace["captures"]), trace, adapter, trace["stop"])
