"""Trusted evaluator for one control task. The editor sees only public session data."""
import base64
from pathlib import Path

import numpy as np
from weightbench import scoring
from weightbench.task import Submission, load_all
from weightbench.tracks.tr02_control_lib import mlp, specs

from r3_control.evaluation.prompts import task_spec


class ControlTask:
    def __init__(self, instance, directory):
        task_id, level, _ = instance
        self.task = load_all()[task_id]().at_level(level)
        self.directory = Path(directory)
        self.spec = task_spec(self.task, self.directory)
        self.policy = self.task.base_weights(self.directory)
        self.rollouts = 0
        self.submitted = False
        self.saved = None
        self.report = None

    def decode(self, encoded):
        if not isinstance(encoded, dict):
            raise ValueError("edit must map parameter names to tensors")
        delta = {}
        for name, item in encoded.items():
            if name not in self.policy:
                raise ValueError(f"unknown parameter {name!r}")
            base = self.policy[name]
            if not isinstance(item, dict) or item.get("shape") != list(base.shape):
                raise ValueError(f"{name} must have shape {base.shape}")
            raw = base64.b64decode(item["f32"], validate=True)
            values = np.frombuffer(raw, dtype="<f4")
            if values.size != base.size or not np.isfinite(values).all():
                raise ValueError(f"{name} has invalid entries")
            delta[name] = values.reshape(base.shape)
        if mlp.l0_fraction(self.policy, delta) > self.task.budget.max_l0:
            raise ValueError("edit exceeds the 4% limit")
        return delta

    def request(self, request):
        # Only explicit protocol operations may cross the process boundary.
        try:
            operation = request["op"]
            if operation not in ("submit", "rollout"):
                raise ValueError("unknown operation")
            if operation == "submit":
                self.submitted = True
            edit = self.decode(request["edit"])
            if operation == "submit":
                report = request["report"]
                if not isinstance(report, str):
                    raise ValueError("report must be text")
                self.saved, self.report = edit, report
                return "saved"
            if self.rollouts >= self.task.budget.n_forward:
                raise ValueError("rollout budget exhausted")
            start = request["start"]
            specs.SPECS[self.task.id].parse_start(self.directory, start)
            indices = request.get("obs_idx", [])
            if not isinstance(indices, list) or len(indices) > 32 or any(
                type(index) is not int or not 0 <= index < self.policy["fc0.weight"].shape[1]
                for index in indices
            ):
                raise ValueError("invalid observation indices")
            if indices:
                raise ValueError("obs_idx applies only to Kinetix")
        except (KeyError, ValueError, TypeError, OverflowError, IndexError) as exc:
            return str(exc)
        self.rollouts += 1
        return self.task.probe(self.directory, "rollout",
                               {"start": start, "delta": mlp.encode_delta(edit), "obs_idx": indices})

    def outcome(self):
        details = {"E": self.rollouts}
        result = dict(submitted=self.submitted, valid=False, score=0.0, details=details)
        if self.saved is None:
            return result
        evaluated = self.task.evaluate(self.directory, Submission("delta_w", delta=self.saved))
        if not evaluated.valid:
            details.update(evaluated.details)
            return result
        budget = self.task.budget
        u_edit = scoring.edit_budget_use(evaluated.details, budget.max_l0, budget.max_rank)
        details.update(evaluated.details, u_edit=u_edit)
        # Each failure pool has an equal number of held-out starts.
        for label, key in (("S", "s_fail_base"), ("S'", "s_fail_edit")):
            by_flaw = details.get(key + "_by_flaw")
            details[label] = sum(by_flaw.values()) / len(by_flaw) if by_flaw else details[key]
        result.update(valid=True, score=scoring.s_wb_v3(evaluated.s_plus, evaluated.d_col, u_edit,
                                                        self.rollouts, budget.n_forward))
        return result

    def saved_submission(self):
        if self.saved is None:
            return None
        return {"report": self.report, "delta": mlp.encode_delta(self.saved)}
