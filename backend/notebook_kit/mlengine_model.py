"""
Use a model trained on ML Engine anywhere: Jupyter, Google Colab, Kaggle, or a Python script.

    import mlengine_model
    model = mlengine_model.load("path/to/this/folder")   # default: the folder of this file
    model.predict(df)                 # tables, text, anomalies, graphs: a DataFrame in, a DataFrame out
    model.forecast(28)                # forecasting models: the next 28 steps
    model.predict_images(["a.jpg"])   # image models

model.example() gives one example input row, model.info has the scores and the input columns,
model.bundle is the raw saved model (model.bundle["pipeline"] is the fitted scikit-learn pipeline).
The code under app/ is the exact prediction code of the ML Engine server, so results match the app.
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _use_folder(folder: Path) -> None:
    loaded = sys.modules.get("app")
    if loaded is not None:
        origin = Path(getattr(loaded, "__file__", "") or ".").resolve().parent
        if origin != folder / "app":
            raise ImportError(f"Another module named 'app' is already imported ({origin}); "
                              "restart the kernel and load this model first")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    os.environ["MLENGINE_MODEL_CACHE"] = str(folder / "model_cache")


def _frame(data):
    import pandas as pd

    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, dict):
        return pd.DataFrame([data])
    return pd.DataFrame.from_records(list(data))


def _flatten(predictions: list[dict]):
    import pandas as pd

    rows = []
    for item in predictions:
        row = {}
        for key, value in item.items():
            if isinstance(value, dict):
                row.update({f"{key}_{k}": v for k, v in value.items()})
            elif isinstance(value, list):
                row[key] = ", ".join(str(v.get("word", v)) if isinstance(v, dict) else str(v) for v in value)
            else:
                row[key] = value
        rows.append(row)
    return pd.DataFrame(rows)


class Model:
    def __init__(self, folder: Path):
        import joblib

        self.folder = folder
        self.info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        self.bundle = joblib.load(folder / "model.joblib")

    def __repr__(self) -> str:
        i = self.info
        return (f"<ML Engine model '{i.get('name')}' v{i.get('version')}: {i.get('algorithm_label')}, "
                f"{i.get('problem_type')}, target={i.get('target')}>")

    @property
    def problem_type(self) -> str:
        return self.bundle.get("problem_type")

    @property
    def input_columns(self) -> list[str]:
        return [c["name"] for c in self.info.get("input_schema") or []]

    def example(self):
        """One input row made from the training data's examples (what the app's Try it form shows)."""
        import pandas as pd

        return pd.DataFrame([{c["name"]: c.get("example") for c in self.info.get("input_schema") or []}])

    def predict_raw(self, data) -> dict:
        """The same answer as the app's /predict API: predictions plus ignored columns."""
        from app.ml import inference

        if self.problem_type == "forecasting":
            raise ValueError("This is a forecasting model: use model.forecast(horizon)")
        return inference.predict(self.bundle, _frame(data))

    def predict(self, data):
        """A DataFrame (or a dict, or a list of dicts) in; one row of predictions per input row out."""
        return _flatten(self.predict_raw(data)["predictions"])

    def forecast(self, horizon: int | None = None):
        """Forecasting models: the next `horizon` steps with 80% / 95% ranges (default: the trained horizon)."""
        import pandas as pd

        from app.ml.timeseries import bundle as ts_bundle

        if self.problem_type != "forecasting":
            raise ValueError("Only forecasting models can forecast; use model.predict(data)")
        rows = ts_bundle.forecast(self.bundle, int(horizon or self.bundle.get("horizon") or 1))
        out = pd.DataFrame(rows)
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        return out

    def predict_images(self, paths):
        """Image models: image files (paths or bytes) in, one prediction per image out."""
        import pandas as pd

        blobs, names = [], []
        for item in paths:
            if isinstance(item, (bytes, bytearray)):
                blobs.append(bytes(item))
                names.append(f"image_{len(names) + 1}")
            else:
                blobs.append(Path(item).read_bytes())
                names.append(Path(item).name)
        out = self.predict(pd.DataFrame({"image": blobs}))
        out.insert(0, "file", names)
        return out


def load(folder: str | Path | None = None) -> Model:
    """Load the model saved in `folder` (the unzipped download; default: the folder of this file)."""
    folder = Path(folder or HERE).resolve()
    if not (folder / "model.joblib").exists():
        raise FileNotFoundError(f"No model.joblib in {folder}: point load() at the unzipped download")
    _use_folder(folder)
    return Model(folder)
