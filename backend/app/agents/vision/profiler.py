"""
Vision Profiler (rules): what the image dataset holds. Classes and their sizes, broken files,
exact duplicates (and the dangerous kind: one picture under two labels), tiny images, sizes.
"""

from app.agents.base import AgentSpec
from app.agents.schemas import VisionProfile
from app.agents.vision import context
from app.ml.vision import pretrained


EXAMPLES_PER_CLASS = 4


def analyze(state) -> dict:
    frame = context.load_manifest(state)
    broken = frame["broken"].fillna(False).astype(bool)
    usable = frame[~broken]
    labels = usable["label"].dropna().astype(str)
    classes = labels.value_counts()
    dup = usable["sha256"].duplicated(keep=False)
    by_sha = usable[usable["label"].notna()].groupby("sha256")["label"].nunique()
    conflicting = int((by_sha > 1).sum())
    small = int(((usable["width"] < context.SMALL_SIDE) | (usable["height"] < context.SMALL_SIDE)).sum())
    examples = {str(c): [int(i) for i in usable.index[usable["label"] == c][:EXAMPLES_PER_CLASS]] for c in classes.index}
    if not len(classes):
        examples = {"(no label)": [int(i) for i in usable.index[:EXAMPLES_PER_CLASS * 2]]}
    sizes = {k: int(usable[k].median()) if len(usable) else None for k in ("width", "height")}
    return {
        "images": int(len(frame)), "usable": int(len(usable)), "broken": int(broken.sum()),
        "broken_examples": [{"row": int(i), "name": str(frame.at[i, "original_name"]),
                             "reason": str(frame.at[i, "broken_reason"])} for i in frame.index[broken][:5]],
        "labelled": int(len(labels)), "unlabelled": int(usable["label"].isna().sum()),
        "classes": {str(k): int(v) for k, v in classes.items()},
        "exact_duplicates": int(dup.sum()), "conflicting_duplicates": conflicting, "small_images": small,
        "median_size": sizes, "formats": {str(k): int(v) for k, v in usable["format"].value_counts().items()},
        "examples": examples, "installed": {k: pretrained.available(k) for k in pretrained.BACKBONES},
    }


def fallback(state, evidence: dict) -> VisionProfile:
    return VisionProfile(**{k: evidence[k] for k in VisionProfile.model_fields})


def validate(state, evidence: dict, out: VisionProfile):
    if not evidence["usable"]:
        raise ValueError("None of the images can be opened")
    return out, []


SPEC = AgentSpec(name="vision_profiler", version=1, output_model=VisionProfile, analyze=analyze, fallback=fallback,
                 validate=validate)
