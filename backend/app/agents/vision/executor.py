"""
Vision executors (deterministic; run in the worker).

    vision_prepare   the approved review: drop broken images, classes left out, exact duplicates
                     (a picture under two labels is dropped entirely: its label is unknown); and
                     the approved preparation (Phase 7e3): augmented copies dropped, large images
                     shrunk into the run's own folder. Writes the new dataset version
                     "images_prepared"; the original images and version 1 never change.
    vision_features  every approved backbone embeds every kept image once (cached, stoppable,
                     real counts in the log); exact + near copies become duplicate groups.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from app.agents.base import step_run
from app.agents.vision import context
from app.core.json_utils import to_jsonable
from app.jobs import events, signals
from app.jobs.signals import JobStopped
from app.ml.vision import features as F, images, pretrained, train as VT
from app.services.tabular_io import write_table


NEAR_EXAMPLES = 6
RESIZE_CHUNK = 256
JPEG_QUALITY = 95


def _shrink(state, frame, max_side: int) -> tuple[int, float]:
    """Images longer than max_side: a smaller copy in the run's folder (images/000123.jpg). The
    manifest points at the copy; the uploaded file is never touched. Returns (count, MB saved)."""
    root = context.storage_root()
    folder = Path(state.output_dir) / "images"
    longest = frame[["width", "height"]].max(axis=1).fillna(0)
    todo = list(frame.index[longest > max_side])
    saved = 0
    for start in range(0, len(todo), RESIZE_CHUNK):
        reason = signals.stop_reason(state.workflow_id)
        if reason:
            raise JobStopped(reason)
        for i in todo[start:start + RESIZE_CHUNK]:
            source = (root / frame.at[i, "image"]).resolve()
            if not source.is_relative_to(root):
                raise ValueError("an image path points outside the storage folder")
            image = images.open_rgb(source.read_bytes())
            w, h = image.size
            scale = max_side / max(w, h)
            image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
            out = io.BytesIO()
            image.save(out, "JPEG", quality=JPEG_QUALITY)
            data = out.getvalue()
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{int(frame.at[i, context.SOURCE_ROW]):06d}.jpg"
            target.write_bytes(data)
            saved += int(frame.at[i, "bytes"] or 0) - len(data)
            frame.loc[i, ["image", "width", "height", "bytes", "sha256", "format", "mode"]] = [
                target.resolve().relative_to(root).as_posix(), image.size[0], image.size[1], len(data),
                hashlib.sha256(data).hexdigest(), "JPEG", "RGB"]
        done = min(start + RESIZE_CHUNK, len(todo))
        events.emit_for(state, f"Shrinking large images: {done:,} / {len(todo):,}", step="vision_prepare",
                        level="progress", data={"resized": done, "total": len(todo)})
    return len(todo), round(saved / 2 ** 20, 1)


def vision_prepare(state) -> dict:
    review = context.choice(state)
    prep = context.prepare_plan(state)
    with step_run("vision_prepare", state) as step:
        frame = context.load_manifest(state)
        frame[context.SOURCE_ROW] = range(len(frame))
        before = len(frame)
        broken = frame["broken"].fillna(False).astype(bool)
        frame = frame[~broken]
        augmented = 0
        if prep["drop_augmented"]:
            augmented = int(frame["augmented"].sum())
            frame = frame[~frame["augmented"]]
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
        resized, saved_mb = _shrink(state, frame, int(prep["max_side"])) if prep["max_side"] else (0, 0.0)
        path = write_table(frame, Path(state.output_dir), context.PREPARED_STAGE)
        report = {"images_before": before, "images": len(frame), "dropped_broken": int(broken.sum()),
                  "dropped_classes": left_out, "dropped_copies": copies, "dropped_conflicting": conflicts,
                  "dropped_augmented": augmented, "resized": resized, "max_side": prep["max_side"],
                  "saved_mb": saved_mb, "test_split": prep["test_split"],
                  "task": review["task"], "classes": review["classes"] if review["task"] == "classification" else []}
        events.emit_for(state, f"Images prepared: {len(frame):,} of {before:,} kept ({int(broken.sum())} broken, "
                               f"{copies} copies, {conflicts} under two labels, {left_out} in classes left out, "
                               f"{augmented} augmented); {resized:,} shrunk to {prep['max_side'] or '-'} px",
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
