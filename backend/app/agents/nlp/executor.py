"""
NLP preparation executor (deterministic): applies the approved cleaning plan and writes the
new dataset version "text_prepared". The original file is never changed.
"""

from pathlib import Path

from app.agents.base import step_run
from app.agents.nlp import context
from app.core.json_utils import to_jsonable
from app.jobs import events
from app.ml.nlp import text as T
from app.services.tabular_io import write_table


def nlp_prep_executor(state) -> dict:
    review = context.choice(state)
    prep = context.prep(state)
    columns = review["text_columns"]
    with step_run("nlp_prep_executor", state) as step:
        frame = context.load_original(state)
        before = len(frame)
        for column in columns:
            frame[column] = T.clean(frame[column], prep)
        joined = T.join_columns(frame, columns).str.strip()
        short = joined.str.len() < max(prep.min_chars, 1)
        frame, joined = frame[~short], joined[~short]
        duplicates = conflicts = 0
        if prep.drop_duplicates:
            dup = joined.duplicated(keep="first")
            duplicates = int(dup.sum())
            target = review.get("target_column")
            if target and duplicates:  # same text, different labels: worth telling the user
                labels = frame.assign(_t=joined).groupby("_t")[target].nunique()
                conflicts = int((labels > 1).sum())
            frame, joined = frame[~dup], joined[~dup]
        frame = frame.reset_index(drop=True)
        masks = {tag: int(joined.str.count(tag).sum()) for tag in T.MASKS}
        entities = T.entities(joined, prep.ner_model) if prep.ner_model else None
        path = write_table(frame, Path(state.output_dir), context.PREPARED_STAGE)
        report = {"rows_before": before, "rows": len(frame), "dropped_short": int(short.sum()),
                  "dropped_duplicates": duplicates, "duplicate_label_conflicts": conflicts, "masked": masks,
                  "text_columns": columns, "prep": prep.as_dict(), "entities": entities,
                  "names_note": "Names are masked on a best-effort basis: the small name model misses some."
                  if prep.mask_names else None}
        events.emit_for(state, f"Text prepared: {len(frame):,} of {before:,} rows kept "
                               f"({int(short.sum()):,} too short, {duplicates:,} duplicates)",
                        step="nlp_prep_executor")
        if len(frame) < 10:
            raise ValueError(f"Only {len(frame)} rows are left after preparation; check the minimum length")
        step.output = {k: v for k, v in report.items() if k != "entities"}
    return {"artifacts": {context.PREPARED_STAGE: {"path": str(path), "report": to_jsonable(report)}}}
