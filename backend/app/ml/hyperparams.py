"""
Hyperparameters chosen by the user (Phase 7H).

Every model's Optuna search space is a function that calls trial.suggest_*. Instead of writing
each parameter down a second time, `describe` runs that function once with a RecordingTrial and
notes every suggest call: name, type, range, log scale, step, choices. The user's choices are
then applied with an OverrideTrial wrapped around the real Optuna trial, so no model code changes:

    {"mode": "fixed",   "value": 8}               this value, not tuned
    {"mode": "range",   "low": 2, "high": 12}      Optuna searches only here
    {"mode": "choices", "values": [None, "balanced"]}
    missing                                        Auto: the agent's default range

Models without an Optuna space (graph neural networks, fine-tuned MiniLM) have hand-written
specs; only fixed values are allowed for them. The LLM never proposes a value: Manual is the
user's alone (the agents only ever choose Auto).
"""

import math
from types import SimpleNamespace
from typing import Any, Callable

MODES = ("fixed", "range", "choices")

# Wider limits the user may go to, by parameter name (the agent's range is always allowed too).
# Anything not listed keeps the agent's range (linear) or one decade either side (log scale).
WIDER: dict[str, tuple[float, float]] = {
    "n_estimators": (10, 3000), "iterations": (10, 3000), "max_iter": (10, 3000),
    "max_depth": (1, 50), "depth": (1, 16), "num_leaves": (2, 1024), "max_leaf_nodes": (2, 1024),
    "min_samples_leaf": (1, 500), "min_child_samples": (1, 500), "min_samples": (1, 200),
    "n_neighbors": (1, 200), "n_clusters": (2, 50), "n_bins": (2, 200),
    "subsample": (0.1, 1.0), "colsample_bytree": (0.1, 1.0), "m_colsample_bytree": (0.1, 1.0),
    "learning_rate": (1e-4, 1.0), "m_learning_rate": (1e-4, 1.0),
    "p": (0, 5), "q": (0, 5), "d": (0, 2),
}


class RecordingTrial:
    """Stands in for an Optuna trial and writes down what the search space asks for."""

    def __init__(self):
        self.specs: dict[str, dict] = {}

    def _add(self, name: str, spec: dict) -> None:
        self.specs.setdefault(name, {"name": name, **spec})

    def suggest_int(self, name, low, high, step=1, log=False):
        self._add(name, {"kind": "int", "low": int(low), "high": int(high), "step": int(step or 1), "log": bool(log)})
        return int(low)

    def suggest_float(self, name, low, high, *, step=None, log=False):
        self._add(name, {"kind": "float", "low": float(low), "high": float(high), "step": step, "log": bool(log)})
        return float(low)

    def suggest_categorical(self, name, choices):
        self._add(name, {"kind": "choice", "choices": list(choices)})
        return list(choices)[0]

    # Optuna methods a space never needs while it is being recorded
    def report(self, *a, **k):
        return None

    def should_prune(self) -> bool:
        return False

    def set_user_attr(self, *a, **k):
        return None


def _with_limits(spec: dict) -> dict:
    """Adds the user's allowed limits (allowed_low / allowed_high) to a recorded numeric spec."""
    if spec["kind"] == "choice":
        return {**spec, "tunable": True}
    low, high = spec["low"], spec["high"]
    if spec["name"] in WIDER:
        w_low, w_high = WIDER[spec["name"]]
        a_low, a_high = min(low, w_low), max(high, w_high)
    elif spec["log"]:
        a_low, a_high = low / 10, high * 10
    else:
        a_low, a_high = low, high
    if spec["kind"] == "int":
        a_low, a_high = int(math.floor(a_low)), int(math.ceil(a_high))
    return {**spec, "allowed_low": a_low, "allowed_high": a_high, "tunable": True}


def describe(space: Callable | None, *args) -> list[dict]:
    """The parameters of one search space, in the order the space asks for them."""
    if space is None:
        return []
    trial = RecordingTrial()
    space(trial, *args)
    return [_with_limits(s) for s in trial.specs.values()]


def _fixed(name, kind, default, low, high, log=False, note=None) -> dict:
    """A hand-written spec for a model that is not tuned by Optuna (fixed values only)."""
    return {"name": name, "kind": kind, "low": low, "high": high, "allowed_low": low, "allowed_high": high,
            "log": log, "step": 1 if kind == "int" else None, "default": default, "tunable": False,
            **({"note": note} if note else {})}


GNN_SPECS = [
    _fixed("hidden", "int", 64, 8, 512, note="size of the hidden layer"),
    _fixed("lr", "float", 0.01, 1e-4, 0.1, log=True, note="learning rate"),
    _fixed("dropout", "float", 0.5, 0.0, 0.9, note="share of units switched off while training"),
    _fixed("weight_decay", "float", 5e-4, 0.0, 0.01, note="L2 penalty"),
    _fixed("max_epochs", "int", 300, 10, 2000, note="upper limit; early stopping usually ends sooner"),
    _fixed("patience", "int", 30, 5, 200, note="epochs without improvement before stopping"),
]

SETFIT_SPECS = [
    _fixed("lr", "float", 2e-5, 1e-6, 1e-3, log=True, note="learning rate of the fine-tuning"),
    _fixed("pairs_per_text", "int", 8, 1, 50, note="contrastive pairs made per text"),
    _fixed("max_pairs", "int", 6000, 100, 50000, note="upper limit on all pairs"),
    _fixed("batch", "int", 16, 4, 128, note="pairs per training step"),
]

VISION_FINETUNE_SPECS = [
    _fixed("lr", "float", 3e-5, 1e-6, 1e-3, log=True, note="learning rate of the backbone (the new class layer uses 10x)"),
    _fixed("epochs", "int", 8, 1, 30, note="passes over the training images"),
    _fixed("batch", "int", 32, 8, 64, note="images per training step"),
    {"name": "flip", "kind": "choice", "choices": [True, False], "default": True, "tunable": False,
     "note": "mirror images left-right while training (switch off for text or arrows)"},
    _fixed("m_C", "float", 4.0, 0.05, 50, log=True, note="Logistic Regression strength, fitted on the server"),
]


# A stand-in for a time-series context: a seasonal series with a trend, so the recorded spec
# shows every parameter (on a series without a season the seasonal ones are simply not asked for).
RECORDING_TS_CONTEXT = SimpleNamespace(freq_alias="D", season=12, calendar=(), trend=True, seed=0, n_jobs=1,
                                       length=500, horizon=12)


# --- applying the user's choice ----------------------------------------------------------

class OverrideTrial:
    """Wraps an Optuna trial: fixed values are returned as they are, ranges narrow the search."""

    def __init__(self, trial, overrides: dict | None):
        self._trial = trial
        self._o = overrides or {}

    def __getattr__(self, name):        # report, should_prune, set_user_attr, number, params ...
        return getattr(self._trial, name)

    def suggest_int(self, name, low, high, step=1, log=False):
        o = self._o.get(name)
        if o and o["mode"] == "fixed":
            return int(o["value"])
        if o and o["mode"] == "range":
            return self._trial.suggest_int(name, int(o["low"]), int(o["high"]), log=log)
        return self._trial.suggest_int(name, low, high, step=step, log=log)

    def suggest_float(self, name, low, high, *, step=None, log=False):
        o = self._o.get(name)
        if o and o["mode"] == "fixed":
            return float(o["value"])
        if o and o["mode"] == "range":
            return self._trial.suggest_float(name, float(o["low"]), float(o["high"]), log=log)
        return self._trial.suggest_float(name, low, high, step=step, log=log)

    def suggest_categorical(self, name, choices):
        o = self._o.get(name)
        if o and o["mode"] == "fixed":
            return o["value"]
        if o and o["mode"] == "choices":
            return self._trial.suggest_categorical(name, list(o["values"]))
        return self._trial.suggest_categorical(name, choices)


def fixed_values(overrides: dict | None) -> dict:
    """The parameters the user fixed: used for the first (baseline) fit and for untuned models."""
    return {k: o["value"] for k, o in (overrides or {}).items() if o.get("mode") == "fixed"}


def all_fixed(specs: list[dict], overrides: dict | None) -> bool:
    """True when nothing is left for Optuna to search (then the model is not tuned)."""
    tunable = [s["name"] for s in specs if s.get("tunable")]
    o = overrides or {}
    return bool(tunable) and all((o.get(n) or {}).get("mode") == "fixed" for n in tunable)


def sources(overrides: dict | None, params: dict) -> dict:
    """Who decided each parameter shown in the results: user (fixed) or agent (tuned, maybe in the user's range)."""
    o = overrides or {}
    out = {}
    for name in params:
        if name in ("where", "device"):          # where a model ran, not a setting
            out[name] = "info"
            continue
        mode = (o.get(name) or {}).get("mode")
        out[name] = "user" if mode == "fixed" else "agent_in_your_range" if mode in ("range", "choices") else "agent"
    return out


# --- validation --------------------------------------------------------------------------

def _number(value: Any, kind: str):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("must be a number")
    if kind == "int":
        if float(value) != int(value):
            raise ValueError("must be a whole number")
        return int(value)
    return float(value)


def _show(v) -> str:
    return "None" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def validate(model: str, label: str, overrides: Any, specs: list[dict]) -> tuple[dict, list[dict]]:
    """Checks one model's choices against its specs. Returns (clean overrides, errors)."""
    if overrides in (None, {}):
        return {}, []
    column = f"hyperparams.{model}"
    if not isinstance(overrides, dict):
        return {}, [{"column": column, "reason": "must map a parameter name to a choice"}]
    by_name = {s["name"]: s for s in specs}
    clean, errors = {}, []
    for name, choice in overrides.items():
        where = f"{column}.{name}"
        spec = by_name.get(name)
        if spec is None:
            known = ", ".join(by_name) or "none"
            errors.append({"column": where, "reason": f"{label} has no parameter '{name}' (it has: {known})"})
            continue
        if not isinstance(choice, dict) or choice.get("mode") not in MODES:
            errors.append({"column": where, "reason": f"mode must be one of {list(MODES)}"})
            continue
        mode = choice["mode"]
        try:
            if spec["kind"] == "choice":
                options = spec["choices"]
                if mode == "fixed":
                    if not any(_same(choice.get("value"), c) for c in options):
                        raise ValueError(f"must be one of {', '.join(_show(c) for c in options)}")
                    clean[name] = {"mode": "fixed", "value": next(c for c in options if _same(choice["value"], c))}
                elif mode == "choices":
                    values = choice.get("values")
                    if not isinstance(values, list) or not values:
                        raise ValueError("pick at least one option")
                    picked = []
                    for v in values:
                        match = [c for c in options if _same(v, c)]
                        if not match:
                            raise ValueError(f"{_show(v)} is not an option ({', '.join(_show(c) for c in options)})")
                        if not any(_same(match[0], p) for p in picked):
                            picked.append(match[0])
                    clean[name] = {"mode": "fixed", "value": picked[0]} if len(picked) == 1 else \
                        {"mode": "choices", "values": picked}
                else:
                    raise ValueError("an option list takes 'fixed' or 'choices', not a range")
                continue
            lo, hi = spec["allowed_low"], spec["allowed_high"]
            limits = f"between {_show(lo)} and {_show(hi)}"
            if mode == "fixed":
                value = _number(choice.get("value"), spec["kind"])
                if not lo <= value <= hi:
                    raise ValueError(f"must be {limits}")
                if spec["log"] and value <= 0:
                    raise ValueError("must be above 0")
                clean[name] = {"mode": "fixed", "value": value}
            elif mode == "range":
                if not spec.get("tunable"):
                    raise ValueError(f"{label} is not tuned, so only a fixed value can be set")
                low, high = _number(choice.get("low"), spec["kind"]), _number(choice.get("high"), spec["kind"])
                if low > high:
                    raise ValueError("the lowest value is above the highest")
                if not (lo <= low and high <= hi):
                    raise ValueError(f"the range must be {limits}")
                if spec["log"] and low <= 0:
                    raise ValueError("a log-scale range must start above 0")
                clean[name] = {"mode": "fixed", "value": low} if low == high else \
                    {"mode": "range", "low": low, "high": high}
            else:
                raise ValueError("a number takes 'fixed' or 'range'")
        except ValueError as exc:
            errors.append({"column": where, "reason": f"{name}: {exc}"})
    return clean, errors


def validate_plan(plan_hyperparams: Any, models: list[str], specs_of: Callable[[str], list[dict]],
                  label_of: Callable[[str], str]) -> tuple[dict, list[dict]]:
    """The whole `hyperparams` field of a training plan: only chosen models, each checked."""
    if plan_hyperparams in (None, {}):
        return {}, []
    if not isinstance(plan_hyperparams, dict):
        return {}, [{"column": "hyperparams", "reason": "must map a model to its parameters"}]
    clean, errors = {}, []
    for model, overrides in plan_hyperparams.items():
        if model not in models:
            errors.append({"column": f"hyperparams.{model}", "reason": f"{model} is not one of the chosen models"})
            continue
        one, errs = validate(model, label_of(model), overrides, specs_of(model))
        errors.extend(errs)
        if one:
            clean[model] = one
    return clean, errors


# --- gates: the specs of each agent's models ------------------------------------------------

def _problem(problem: str | None) -> str:
    p = problem or ""
    return "regression" if "regression" in p else "clustering" if "clustering" in p else "classification"


def specs_for(agent: str, key: str, problem: str | None = None) -> list[dict]:
    """Parameters the user may set for one model of one agent (empty = nothing to set)."""
    if agent == "tabular":
        from app.ml.models import ALGORITHMS
        algo = ALGORITHMS.get(key)
        return describe(algo.space, problem or "classification") if algo else []
    if agent == "nlp":
        if key == "nlp_setfit":
            return [dict(s) for s in SETFIT_SPECS]
        from app.ml.nlp.models import ALGORITHMS
        algo = ALGORITHMS.get(key)
        return describe(algo.space, _problem(problem)) if algo else []
    if agent == "anomaly":
        from app.ml.anomaly.models import ALGORITHMS
        algo = ALGORITHMS.get(key)
        return describe(algo.space) if algo else []
    if agent == "timeseries":
        from app.ml.timeseries.models import ALGORITHMS
        algo = ALGORITHMS.get(key)
        return describe(algo.space, RECORDING_TS_CONTEXT) if algo else []
    if agent == "graph":
        from app.ml.graph.models import ALGORITHMS
        algo = ALGORITHMS.get(key)
        if algo is None:
            return []
        if algo.kind == "gnn":
            return [dict(s) for s in GNN_SPECS]
        if algo.kind == "features":
            return describe(algo.space, _problem(problem))
        return []
    if agent == "vision":
        from app.ml.vision.models import ALGORITHMS
        algo = ALGORITHMS.get(key)
        if algo is not None and algo.representation == "finetuned":
            return [dict(s) for s in VISION_FINETUNE_SPECS]
        return describe(algo.space, "classification") if algo else []
    raise ValueError(f"unknown agent {agent!r}")


def with_specs(options: list[dict], agent: str, problem: str | None) -> list[dict]:
    """Adds `param_specs` to each model option of a training approval."""
    return [{**o, "param_specs": specs_for(agent, o["algorithm"], problem)} for o in options]


def check_plan(plan: dict, agent: str, problem: str | None, labels: dict[str, str], errors: list) -> None:
    """Validates plan['hyperparams'] in place (only the chosen models)."""
    clean, errs = validate_plan(plan.get("hyperparams"), plan.get("models") or [],
                                lambda k: specs_for(agent, k, problem), lambda k: labels.get(k, k))
    plan["hyperparams"] = clean
    errors.extend(errs)
