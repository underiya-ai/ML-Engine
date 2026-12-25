"""
Vision Problem agent (rules): what to do with the images.

    classification  two or more classes have enough labelled images (folders = labels)
    explore         no labels (or too few): groups of similar images, duplicates, odd images

Rules only: images never go to an LLM, and the choice follows from counts.
"""

from app.agents.base import AgentSpec
from app.agents.schemas import VisionProblem
from app.agents.tabular.context import output
from app.agents.vision import context
from app.ml.vision import pretrained


def analyze(state) -> dict:
    evidence = (state.agents.get("vision_profiler") or {}).get("evidence") or {}
    classes = evidence.get("classes", {})
    enough = [c for c, n in classes.items() if n >= context.MIN_PER_CLASS]
    installed = [k for k, ok in evidence.get("installed", {}).items() if ok]
    return {"classes": classes, "enough": enough, "installed": installed, "labelled": evidence.get("labelled", 0),
            "unlabelled": evidence.get("unlabelled", 0), "usable": evidence.get("usable", 0)}


def fallback(state, evidence: dict) -> VisionProblem:
    backbones = evidence["installed"] or [pretrained.DEFAULT]
    if len(evidence["enough"]) >= 2:
        left = [c for c in evidence["classes"] if c not in evidence["enough"]]
        reason = f"{len(evidence['enough'])} classes from the folder names" + \
            (f"; {len(left)} class(es) with fewer than {context.MIN_PER_CLASS} images left out" if left else "")
        return VisionProblem(task="classification", classes=evidence["enough"], backbones=backbones, reason=reason)
    return VisionProblem(task="explore", backbones=backbones,
                         reason="no class folders with enough images: find groups, duplicates and odd images")


def validate(state, evidence: dict, plan: VisionProblem):
    return plan, []


SPEC = AgentSpec(name="vision_problem", version=1, output_model=VisionProblem, analyze=analyze, fallback=fallback,
                 validate=validate)


def proposed(state) -> dict:
    out = output(state, "vision_problem")
    return {"task": out.get("task"), "classes": list(out.get("classes") or []),
            "backbones": list(out.get("backbones") or []), "drop_duplicates": bool(out.get("drop_duplicates", True))}
