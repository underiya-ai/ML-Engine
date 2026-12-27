"""
Fit check: is a trained model overfitting, underfitting, or a good fit?

Three numbers, all from real training, never estimated:
    train     the model's score on the rows it was fitted on
    cv        its cross-validated score (rows it did not see while fitting)
    baseline  a model that always guesses the most common answer / the average

    overfitting   train is clearly better than cv: the model learned the training rows by heart
    underfitting  cv is barely better than the baseline: the model is too simple for the data
    good fit      train and cv are close, and clearly better than the baseline

Fixes are hyperparameter ranges in the Phase 7H format ({"mode": "range", "low", "high"}):
simpler models against overfitting, stronger ones against underfitting. They go into a new run's
training plan and are validated there like any user edit.
"""

import math
import time

import numpy as np

from app.ml import metrics as M

# metrics on a 0-1 scale: gaps are compared as plain differences; error metrics (rmse, mae ...) relatively
BOUNDED = {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "r2", "pr_auc", "precision_at_k",
           "average_precision", "hits_at_20"}
OVERFIT_MIN_GAP = 0.05      # train at least 5 points (or 5%) above cv ...
OVERFIT_STRONG_GAP = 0.15   # ... 15 or more is strong
UNDERFIT_LIFT = 0.02        # cv less than 2 points (or 2%) above the baseline: barely learned anything
UNDERFIT_WEAK_LIFT = 0.05
ERROR_SCALE = 3.0           # error metrics (rmse, mae ...) are compared relatively: 15% / 45% instead

# Hyperparameters by what a larger value does (names without the "m_" prefix of text / image models)
MORE_CAPACITY = {"C", "max_depth", "depth", "num_leaves", "max_leaf_nodes", "n_estimators", "iterations",
                 "max_iter", "max_features", "colsample_bytree", "subsample", "gamma", "p", "q", "P", "Q",
                 "changepoint_prior_scale", "seasonality_prior_scale", "hidden", "max_epochs", "epochs"}
MORE_REGULARIZATION = {"alpha", "l2", "l2_leaf_reg", "reg_lambda", "min_child_samples", "min_child_weight",
                       "min_samples_leaf", "n_neighbors", "epsilon", "dropout", "weight_decay"}
DIRECTIONS = ("overfitting", "underfitting")


def _higher(metric: str, value: float) -> float:
    return -value if metric in M.LOWER_IS_BETTER else value


def _norm(metric: str, diff: float, scale: float | None) -> float:
    """A difference on the higher-is-better scale, made comparable across metrics."""
    if metric in BOUNDED or not scale:
        return diff
    return diff / max(abs(scale), 1e-9)


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.4g}"


SEEN, UNSEEN = "the rows it trained on", "rows it did not see"


def diagnose(metric: str, train: float | None, cv: float | None, baseline: float | None = None,
             cv_std: float | None = None, test: float | None = None, seen: str = SEEN, unseen: str = UNSEEN) -> dict:
    """All inputs as people see them (RMSE positive). Returns the verdict and plain-language advice.
    `seen` / `unseen` name what train and cv were measured on (forecasts: backtests vs the hidden end)."""
    out = {"metric": metric, "train": train, "cv": cv, "test": test, "baseline": baseline, "cv_std": cv_std,
           "lower_is_better": metric in M.LOWER_IS_BETTER, "seen": seen, "unseen": unseen}
    if cv is None or train is None:
        return {**out, "verdict": "unknown", "severity": None, "gap": None, "fix": None,
                "message": "Not enough scores to check the fit of this model.", "advice": []}
    gap = _norm(metric, _higher(metric, train) - _higher(metric, cv), cv)
    noise = _norm(metric, cv_std or 0.0, cv)
    lift = None if baseline is None else _norm(metric, _higher(metric, cv) - _higher(metric, baseline), baseline)
    out["gap"] = round(gap, 4)
    out["lift"] = None if lift is None else round(lift, 4)
    show = f"{_fmt(train)} on {seen}, {_fmt(cv)} on {unseen}"

    scale = 1.0 if metric in BOUNDED else ERROR_SCALE
    if gap >= max(OVERFIT_MIN_GAP * scale, 2 * noise):
        severity = "strong" if gap >= OVERFIT_STRONG_GAP * scale else "mild"
        return {**out, "verdict": "overfitting", "severity": severity, "fix": "overfitting",
                "message": f"The model learned the training rows too closely: it scores {show}. "
                           "On new data it will do about as well as the second number, not the first.",
                "advice": ["Make the model simpler (Fix & retrain does this: smaller trees, more regularization)",
                           "Remove columns that do not help (see feature importance)",
                           "Get more rows, if you can"]}
    if lift is not None and lift < UNDERFIT_WEAK_LIFT:
        severity = "strong" if lift < UNDERFIT_LIFT else "mild"
        return {**out, "verdict": "underfitting", "severity": severity, "fix": "underfitting",
                "message": f"The model is too simple for this data: it scores {_fmt(cv)}, close to the baseline "
                           f"{_fmt(baseline)} (a guess without looking at the data).",
                "advice": ["Make the model stronger (Fix & retrain does this: deeper trees, less regularization)",
                           "Try a stronger model, for example LightGBM or XGBoost",
                           "Add useful columns or features; check that the target can be predicted from them"]}
    return {**out, "verdict": "good", "severity": None, "fix": None,
            "message": f"Good fit: it scores {show}, and clearly beats the baseline.",
            "advice": []}


# ---------------------------------------------------------------------------
# Fixes: new hyperparameter ranges
# ---------------------------------------------------------------------------

def _direction_of(name: str) -> int:
    base = name[2:] if name.startswith("m_") else name
    if base in MORE_CAPACITY:
        return 1
    if base in MORE_REGULARIZATION:
        return -1
    return 0


def _clip(value, low, high):
    return min(max(value, low), high)


def fix_overrides(specs: list[dict], best: dict | None, direction: str) -> dict:
    """New ranges for every parameter whose direction is known, moved away from the current best value:
    simpler against overfitting, stronger against underfitting. {} = nothing to change."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    best = best or {}
    out = {}
    for spec in specs:
        sign = _direction_of(spec["name"])
        if not sign or spec.get("kind") not in ("int", "float"):
            continue
        # which way the value moves: +1 up, -1 down (up = more capacity for MORE_CAPACITY names)
        move = sign if direction == "underfitting" else -sign
        low, high = float(spec["low"]), float(spec["high"])
        a_low, a_high = float(spec.get("allowed_low", low)), float(spec.get("allowed_high", high))
        current = best.get(spec["name"], spec.get("default"))
        if current is None and direction == "overfitting":
            # not tuned (the model kept its defaults): defaults are the least regularized end
            current = high if sign > 0 else low
        if current is None or isinstance(current, bool) or not isinstance(current, (int, float)):
            continue
        current = float(current)
        if spec.get("tunable") is False:  # fixed-value models (graph networks, fine-tuning): one gentle step
            if spec["name"] == "dropout":
                value = current + 0.15 * move
            elif current == 0:
                value = (a_high - a_low) * 0.1 if move > 0 else 0
            else:
                value = current * (2.0 if move > 0 else 0.5)
            value = _clip(value, a_low, a_high)
            value = int(round(value)) if spec["kind"] == "int" else round(float(value), 6)
            if value != current:
                out[spec["name"]] = {"mode": "fixed", "value": value}
            continue
        log = bool(spec.get("log")) and current > 0
        span = (high - low) or abs(current) or 1.0
        if move < 0:   # lower: from the floor up to clearly below the current value
            top = current / 3 if log else current - max((current - low) * 0.4, span * 0.15)
            new_low, new_high = (low if top > low else a_low), top
        else:          # higher: from clearly above the current value up to the ceiling
            bottom = current * 3 if log else current + max((high - current) * 0.4, span * 0.15)
            new_low, new_high = bottom, (high if bottom < high else a_high)
        new_low, new_high = _clip(new_low, a_low, a_high), _clip(new_high, a_low, a_high)
        if spec["kind"] == "int":
            new_low, new_high = int(math.ceil(new_low)), int(math.floor(new_high))
            if move < 0 and new_high >= current:
                new_high = int(current) - 1
            if move > 0 and new_low <= current:
                new_low = int(current) + 1
            new_low, new_high = max(new_low, int(a_low)), min(new_high, int(a_high))
        if new_low > new_high:
            continue  # already at the limit in that direction
        if spec.get("tunable") is False or new_low == new_high:
            value = new_high if move < 0 else new_low
            out[spec["name"]] = {"mode": "fixed", "value": int(value) if spec["kind"] == "int" else float(value)}
        else:
            out[spec["name"]] = {"mode": "range", "low": new_low, "high": new_high}
    return out


IGNORES = "ignores_small_class"


def fix_label(direction: str) -> str:
    return {"overfitting": "less overfitting", "underfitting": "less underfitting",
            IGNORES: "find the rare class"}.get(direction, direction)


def rare_class_check(result: dict, holdout: dict | None, imbalance_fix: bool) -> dict:
    """A model that (almost) never predicts a rare class: its accuracy hides that it is useless for it."""
    from app.ml import imbalance

    worst = imbalance.ignored_class((holdout or {}).get("per_class"))
    if worst is None:
        return result
    found = f"{worst['recall']:.0%}"
    advice = ["Train with class weights, so mistakes on the rare class cost more.",
              "Or create more rare-class rows with SMOTE (only inside the training folds).",
              "Lower the decision threshold, so the model says the rare class sooner.",
              "If the rare class has very few rows, collect more of them, or try 'Find unusual rows'."]
    return {**result, "verdict": IGNORES, "severity": "strong" if worst["recall"] == 0 else "mild",
            "fix": IGNORES if imbalance_fix else None, "rare_class": worst,
            "earlier_verdict": result.get("verdict"),
            "message": f"It almost never predicts '{worst['label']}', the rare class: it found {found} of the "
                       f"{worst['support']} '{worst['label']}' rows in the holdout. A high accuracy here is "
                       "misleading.",
            "advice": advice + [a for a in result.get("advice") or [] if a not in advice]}


# ---------------------------------------------------------------------------
# Train score and learning curve (models trained by app.ml.train.Trainer and its subclasses)
# ---------------------------------------------------------------------------

TRAIN_SCORE_ROWS = 5000
CURVE_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
CURVE_FOLDS = 3
CURVE_SECONDS = 90


def train_score(trainer, pipe) -> float | None:
    """The fitted model's score on (a sample of) its own training rows, as people see it."""
    X, y = trainer.X, trainer.y
    if X is None or y is None or trainer.problem == "clustering" or len(X) == 0:
        return None
    if len(X) > TRAIN_SCORE_ROWS:
        idx = np.random.default_rng(trainer.data.seed).choice(len(X), size=TRAIN_SCORE_ROWS, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    try:
        return M.to_display(trainer.plan.metric, M.score(trainer.plan.metric, pipe, X, y, trainer.n_classes))
    except (ValueError, ArithmeticError):
        return None


def learning_curve(trainer, algorithm: str, params: dict, seconds: float = CURVE_SECONDS) -> dict:
    """Train and cv score at 20% ... 100% of the training rows (the best model only).
    Two lines far apart = overfitting; both low = underfitting; close and high = good fit."""
    if trainer.problem == "clustering":
        return {"points": [], "note": "Not available for clustering"}
    metric, started = trainer.plan.metric, time.monotonic()
    splits = _splits(trainer)[:CURVE_FOLDS]
    rng = np.random.default_rng(trainer.data.seed)
    points, note = [], None
    for fraction in CURVE_FRACTIONS:
        train_scores, cv_scores, rows = [], [], []
        for train_idx, test_idx in splits:
            if time.monotonic() - started > seconds:
                note = f"Stopped early to stay within {int(seconds)} seconds"
                break
            k = max(int(len(train_idx) * fraction), 2)
            part = train_idx if fraction >= 1.0 else rng.permutation(train_idx)[:k]
            X_part, y_part = trainer.X.iloc[part], trainer.y.iloc[part]
            if trainer.problem == "classification" and y_part.nunique() < 2:
                continue
            try:
                model = trainer._pipeline(algorithm, params).fit(X_part, y_part)
                train_scores.append(M.score(metric, model, X_part, y_part, trainer.n_classes))
                cv_scores.append(M.score(metric, model, trainer.X.iloc[test_idx], trainer.y.iloc[test_idx],
                                         trainer.n_classes))
                rows.append(len(part))
            except (ValueError, ArithmeticError):
                continue
        if train_scores:
            points.append({"fraction": fraction, "rows": int(np.mean(rows)),
                           "train": round(M.to_display(metric, float(np.mean(train_scores))), 6),
                           "cv": round(M.to_display(metric, float(np.mean(cv_scores))), 6),
                           "cv_std": round(float(np.std(cv_scores)), 6)})
        if note:
            break
    return {"metric": metric, "lower_is_better": metric in M.LOWER_IS_BETTER, "points": points,
            **({"note": note} if note else {})}


def _splits(trainer):
    return getattr(trainer, "splits", None) or trainer._splits()


def dummy_score(trainer) -> float | None:
    """The cross-validated score of a guess without looking at the data: the most common class
    (classification) or the average (regression), as people see it."""
    from sklearn.dummy import DummyClassifier, DummyRegressor

    if trainer.problem not in ("classification", "regression") or trainer.y is None:
        return None
    metric, scores = trainer.plan.metric, []
    for train_idx, test_idx in _splits(trainer):
        model = (DummyClassifier(strategy="prior") if trainer.problem == "classification" else DummyRegressor())
        model.fit(trainer.X.iloc[train_idx], trainer.y.iloc[train_idx])
        try:
            scores.append(M.score(metric, model, trainer.X.iloc[test_idx], trainer.y.iloc[test_idx], trainer.n_classes))
        except (ValueError, ArithmeticError):
            return None
    return round(M.to_display(metric, float(np.mean(scores))), 6) if scores else None


def check(trainer, pipe, candidate, baseline: float | None, holdout: dict | None, curve: bool = False,
          imbalance_fix: bool = False) -> dict:
    """The fit check of one model trained by app.ml.train.Trainer (tables, text, images).
    imbalance_fix: the agent's training approval can change the imbalance strategy (Fix & retrain)."""
    metric = trainer.plan.metric
    result = diagnose(metric, train_score(trainer, pipe), candidate.cv_mean, baseline, candidate.cv_std,
                      test=(holdout or {}).get(metric))
    if trainer.problem == "classification":
        result = rare_class_check(result, holdout, imbalance_fix)
    if curve and result["verdict"] != "unknown":
        result["curve"] = learning_curve(trainer, candidate.algorithm, candidate.params or {})
    return result
