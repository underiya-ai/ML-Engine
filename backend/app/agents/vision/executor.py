"""
Vision executors (deterministic; run in the worker).

    vision_prepare   the approved review: drop broken images, classes left out, exact duplicates
                     (a picture under two labels is dropped entirely: its label is unknown).
                     Writes the new dataset version "images_prepared"; the original never changes.
    vision_features  every approved backbone embeds every kept image once (cached, stoppable,
                     real counts in the log); exact + near copies become duplicate groups.
"""

from pathlib import Path

import numpy as np

from app.agents.base import step_run
from app.agents.vision import context
from app.core.json_utils import to_jsonable
from app.jobs import events, signals
from app.ml.vision import features as F, pretrained, train as VT
from app.services.tabular_io import write_table


NEAR_EXAMPLES = 6


def vision_prepare(state) -> dict:
    review = context.choice(state)
    with step_run("vision_prepare", state) as step:
        frame = context.load_manifest(state)
        frame[context.SOURCE_ROW] = range(len(frame))
        before = len(frame)
        broken = frame["broken"].fillna(False).astype(bool)
        frame = frame[~broken]
        left_out = 0
        if review["task"] == "classification":
            keep = frame["label"].astype("string").isin(review["classes"])
            left_out = int((~keep).sum())
            frame = frame[keep]
        conflicts = copies = 0
        if review["drop_duplicates"]:
            labelled = frame[frame["label"].notna()]
            by_sha = labelled.groupby("sha256")["label"].nunique()
            ambiguous = set(by_sha[by_sha > 1].index)
            conflicts = int(frame["sha256"].isin(ambiguous).sum())
            frame = frame[~frame["sha256"].isin(ambiguous)]
            dup = frame["sha256"].duplicated(keep="first")
            copies = int(dup.sum())
            frame = frame[~dup]
        frame = frame.reset_index(drop=True)
        if len(frame) < 2:
            raise ValueError(f"Only {len(frame)} image(s) are left after preparation")
        path = write_table(frame, Path(state.output_dir), context.PREPARED_STAGE)
        report = {"images_before": before, "images": len(frame), "dropped_broken": int(broken.sum()),
                  "dropped_classes": left_out, "dropped_copies": copies, "dropped_conflicting": conflicts,
                  "task": review["task"], "classes": review["classes"] if review["task"] == "classification" else []}
        events.emit_for(state, f"Images prepared: {len(frame):,} of {before:,} kept ({int(broken.sum())} broken, "
                               f"{copies} copies, {conflicts} under two labels, {left_out} in classes left out)",
                        step="vision_prepare")
        step.output = report
    return {"artifacts": {context.PREPARED_STAGE: {"path": str(path), "report": to_jsonable(report)}}}


def vision_features(state) -> dict:
    review = context.choice(state)
    with step_run("vision_features", state) as step:
        frame = context.load_prepared(state)
        root = context.storage_root()
        paths = [str(root / key) for key in frame["image"]]
        emit = lambda m, level="info", data=None: events.emit_for(state, m, step="vision_features",  # noqa: E731
                                                                  level=level, data=data)
        seconds = {}
        for backbone in review["backbones"]:
            if not pretrained.available(backbone):
                raise RuntimeError(pretrained.missing_reason(backbone))
            seconds[backbone] = round(F.precompute(paths, backbone, Path(context.cache_file(state, backbone)), root,
                                                   emit, lambda: signals.stop_reason(state.workflow_id)), 1)
        main = context.main_backbone(state)
        vectors = F.embed(paths, main, Path(context.cache_file(state, main)), root)
        groups, pairs = VT.duplicate_groups(frame["sha256"].tolist(), vectors)
        np.save(context.groups_file(state), groups)
        rows = frame[context.SOURCE_ROW].tolist()
        near = [{"a": int(rows[i]), "b": int(rows[j]), "similarity": s,
                 "same_label": bool(frame.at[i, "label"] == frame.at[j, "label"])}
                for i, j, s in sorted(pairs, key=lambda p: -p[2])[:NEAR_EXAMPLES]]
        report = {"images": len(frame), "backbones": review["backbones"], "seconds": seconds,
                  "groups": int(len(set(groups.tolist()))), "near_copies": len(pairs), "near_examples": near,
                  "threshold": VT.NEAR_DUPLICATE, "group_backbone": main}
        if pairs:
            events.emit_for(state, f"{len(pairs)} near-copy pair(s) found: each pair stays on one side of every "
                                   "split", step="vision_features")
        step.output = report
    return {"artifacts": {context.FEATURES: {"report": to_jsonable(report)}}}
