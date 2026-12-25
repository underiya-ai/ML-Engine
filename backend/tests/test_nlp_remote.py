"""
Phase 7R2: the fine-tuned MiniLM (SetFit) trained on a remote GPU, with the offline fake of Kaggle.

A tiny random BERT (made here, ~1 MB, same layout as MiniLM: 384-wide, mean pooling) stands in for
MiniLM, so the real template runs end to end without a download: package, fine-tune per fold,
embeddings and weights back, checks, CV scored here, the final model loaded without fine-tuning
again, and a holdout score. Units: nothing from the test split is uploaded, the pairs are the
CPU ones, and bad weights or embeddings are refused.
"""

import json

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.ml.graph.remote import RemoteContext
from app.ml.nlp import featurize, pretrained, remote as NR
from app.ml.nlp import train as text_train
from app.ml.train import TrainingPlan
from app.services.remote_gpu.fake import FakeProvider
from app.services.remote_gpu.provider import Credentials

TOKEN = "KGAT_fake_token_alice"
WORDS = ("great love perfect happy excellent awful hate broken terrible refund slow fast price box delivery "
         "phone screen battery support again never always product quality ok fine").split()


def _frame(rows=90, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    good, bad = WORDS[:5], WORDS[5:10]
    out = []
    for i in range(rows):
        label = "pos" if i % 2 else "neg"
        words = list(rng.choice(good if label == "pos" else bad, 3)) + list(rng.choice(WORDS[10:], 4))
        out.append({"review": " ".join(words) + f" order {i}", "sentiment": label})
    return pd.DataFrame(out)


@pytest.fixture
def tiny_minilm(tmp_path, monkeypatch):
    """A random 384-wide BERT saved as a sentence-transformer, installed as 'minilm_en'."""
    torch = pytest.importorskip("torch")
    from sentence_transformers import SentenceTransformer, models as st_models
    from transformers import BertConfig, BertModel, BertTokenizerFast

    root = tmp_path / "models"
    folder = root / "minilm_en"
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS, "order", *[str(i) for i in range(10)]]
    (raw / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(raw / "vocab.txt")).save_pretrained(raw)
    torch.manual_seed(0)
    config = BertConfig(vocab_size=len(vocab), hidden_size=384, num_hidden_layers=1, num_attention_heads=6,
                        intermediate_size=64, max_position_embeddings=260)
    BertModel(config).save_pretrained(raw)
    word = st_models.Transformer(str(raw), max_seq_length=featurize.MAX_TOKENS)
    model = SentenceTransformer(modules=[word, st_models.Pooling(384, "mean"), st_models.Normalize()], device="cpu")
    model.save(str(folder))
    revision = pretrained.EMBEDDERS["minilm_en"].revision
    (root / pretrained.MANIFEST).write_text(json.dumps({"minilm_en": {"version": revision}}), encoding="utf-8")
    monkeypatch.setattr(get_settings(), "nlp_model_dir", root)
    monkeypatch.setenv("MLE_MODEL_DIR", str(folder))
    for cached in (pretrained.available, pretrained.load_embedder):  # other tests may hold another model
        getattr(cached, "cache_clear", lambda: None)()
    yield folder
    for cached in (pretrained.available, pretrained.load_embedder):  # other tests may hold another model
        getattr(cached, "cache_clear", lambda: None)()


def _data(frame=None):
    frame = _frame() if frame is None else frame
    return text_train.make_data(frame, problem="classification", target="sentiment", text_columns=["review"],
                                numeric=[], categorical=[], embed_key="minilm_en", prep={}, seed=3)


def _trainer(data):
    return text_train.TextTrainer(data, TrainingPlan([], "f1_macro", 3, 60), 1, on_event=lambda *a, **k: None,
                                  on_result=lambda r: None, should_stop=lambda: None)


def test_package_holds_only_training_texts_and_the_cpu_pairs(tmp_path):
    data = _data()
    trainer = _trainer(data)
    splits = trainer._splits()
    texts = data.texts_train.tolist()
    NR.package(texts, data.y_train.to_numpy(), splits, "minilm_en", data.seed, {"pairs_per_text": 3}, tmp_path, 300)
    uploaded = [json.loads(line) for line in (tmp_path / "texts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert uploaded == texts
    assert not set(data.texts_test) & set(uploaded)                     # no test text leaves the server
    everything = "".join(p.read_text(encoding="latin-1") for p in tmp_path.iterdir())
    assert "pos" not in everything.replace("positions", "") and "neg" not in everything   # no class names
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["folds"] == 3 and config["revision"] == pretrained.EMBEDDERS["minilm_en"].revision
    train_idx = np.asarray(splits[0][0])
    pairs = np.load(tmp_path / "pairs_0.npy", allow_pickle=False)
    local = featurize.contrastive_pairs(data.y_train.to_numpy()[train_idx], data.seed, 3, featurize.SETFIT_MAX_PAIRS)
    assert pairs.tolist() == [[int(train_idx[i]), int(train_idx[j]), int(s)] for i, j, s in local]
    assert set(pairs[:, :2].ravel()) <= set(train_idx.tolist())         # a fold never trains on its own val rows


def test_setfit_on_the_fake_gpu_is_scored_here(tiny_minilm, tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    data = _data()
    trainer = _trainer(data)
    splits = trainer._splits()
    saved, events = {}, []
    ctx = RemoteContext(provider=FakeProvider(), creds=Credentials(kind="api_token", token=TOKEN),
                        root=tmp_path / "gpu", run_id="abcd1234", load_state=lambda k: saved.get(k, {}),
                        save_state=lambda k, v: saved.__setitem__(k, v),
                        on_event=lambda m, **k: events.append(m), should_stop=lambda: None)
    info = NR.train(ctx, data.texts_train.tolist(), data.y_train.to_numpy(), splits, "minilm_en", data.seed,
                    {"pairs_per_text": 2, "batch": 8}, 300)
    assert info["rescored_here"] and info["settings"]["batch"] == 8 and info["steps"] > 0
    assert ctx.provider.runs[next(iter(ctx.provider.runs))]["internet"] is True     # the run may download MiniLM
    output = NR.resolve(ctx.root, info["output"])
    embeddings = NR.fold_embeddings(output, 3, len(data.X_train), 384)
    mean, std = NR.cv_score(trainer, NR.KEY, info["settings"], data.texts_train.tolist(), embeddings, splits)
    assert 0.0 <= mean <= 1.0 and std >= 0.0

    trainer.remote[NR.KEY] = {"path": str(NR.resolve(ctx.root, info["weights"])), "sha256": info["sha256"],
                              "steps": info["steps"], "pairs": info["pairs"], "epochs": info["epochs"]}
    calls = []
    monkeypatch.setattr(featurize.SetFitText, "fit", lambda self, X, y=None: calls.append(1) or self)
    from app.ml import evaluate as ml_eval
    pipe, report = ml_eval.final_fit(trainer, NR.KEY, info["settings"])
    assert not calls                                                    # never fine-tuned again here
    assert "f1_macro" in report
    tuned = pipe.named_steps["features"].named_transformers_["text"]
    assert isinstance(tuned, featurize.RemoteSetFitText) and tuned.steps_ == info["steps"]


def test_bad_weights_and_embeddings_are_refused(tiny_minilm, tmp_path):
    import torch
    from safetensors.torch import save_file

    model = pretrained.load_embedder("minilm_en")
    state = {k: v.clone().contiguous() for k, v in model[0].auto_model.state_dict().items()}
    good = tmp_path / "good.safetensors"
    save_file(state, str(good))
    assert NR.load_finetuned("minilm_en", good) is not None
    key = next(iter(state))
    cases = {"missing": {k: v for k, v in state.items() if k != key},
             "shape": {**state, key: torch.zeros(3, 3)},
             "nan": {**state, key: torch.full_like(state[key], float("nan"))}}
    for name, bad in cases.items():
        path = tmp_path / f"{name}.safetensors"
        save_file(bad, str(path))
        with pytest.raises(NR.WeightsRejected):
            NR.load_finetuned("minilm_en", path)
    (tmp_path / "o").mkdir()
    np.save(tmp_path / "o" / "emb_0.npy", np.zeros((5, 10), dtype=np.float16))
    with pytest.raises(NR.WeightsRejected, match="shape"):
        NR.fold_embeddings(tmp_path / "o", 1, 5, 384)
    with pytest.raises(NR.WeightsRejected, match="did not finish"):
        NR.fold_embeddings(tmp_path / "o", 2, 5, 10)


def test_only_the_fine_tuned_minilm_may_run_remotely(monkeypatch):
    from app.agents import remote_plan
    from app.services.remote_gpu import access

    monkeypatch.setattr(access, "workspace_allows", lambda state: True)
    capable = lambda k: k == "nlp_setfit"  # noqa: E731
    for where, consent, text in [({"nlp_tfidf_logreg": "kaggle"}, True, "only the fine-tuned MiniLM"),
                                 ({"nlp_setfit": "kaggle"}, False, "tick the box"),
                                 ({"nlp_setfit": "gpu"}, True, "must be 'cpu' or 'kaggle'")]:
        plan, errors = {"models": ["nlp_setfit", "nlp_tfidf_logreg"], "where": where, "remote_consent": consent}, []
        remote_plan.validate_where(None, plan, capable, "the fine-tuned MiniLM", errors)
        assert errors and text in errors[0]["reason"], (where, errors)
    plan, errors = {"models": ["nlp_setfit"], "where": {"nlp_setfit": "kaggle"}, "remote_consent": True}, []
    remote_plan.validate_where(None, plan, capable, "the fine-tuned MiniLM", errors)
    assert not errors and plan["where"] == {"nlp_setfit": "kaggle"}


def test_api_run_with_setfit_on_kaggle_and_tfidf_on_cpu(client, register, tiny_minilm, monkeypatch):
    """The whole path: gate choice, Kaggle run in a thread while TF-IDF trains here, CV scored here,
    holdout from the downloaded weights, and the leaderboard badge."""
    from app.agents.nlp import training as nlp_training
    from app.api.v1 import connections as connections_api
    from tests.test_nlp import _decide, _reviews, _start
    from tests.test_remote_gpu import _allow_remote, _connect

    provider = FakeProvider()
    monkeypatch.setattr(nlp_training, "get_provider", lambda: provider)
    monkeypatch.setattr(connections_api, "get_provider", lambda: provider)
    monkeypatch.setattr(get_settings(), "remote_poll_seconds", 0.01)
    alice = register()
    _allow_remote(client, alice)
    _connect(client, alice)
    _, snap = _start(client, alice, _reviews(rows=120))
    snap = _decide(client, alice, snap)
    snap = _decide(client, alice, snap)
    plan = snap["interrupt"]
    assert plan["kind"] == "nlp_training_plan" and plan["remote"]["capable"] == ["nlp_setfit"]
    error = _decide(client, alice, snap, expect=400, plan={"models": ["nlp_setfit"], "where": {"nlp_setfit": "kaggle"}})
    assert any("tick the box" in d["reason"] for d in error["error"]["details"])
    done = _decide(client, alice, snap, plan={
        "models": ["nlp_setfit", "nlp_tfidf_logreg"], "budget_minutes": 1, "where": {"nlp_setfit": "kaggle"},
        "remote_consent": True, "hyperparams": {"nlp_setfit": {"pairs_per_text": {"mode": "fixed", "value": 2}}}})
    assert done["status"] == "completed", done.get("error")
    rows = client.get(f"/api/v1/workflows/{done['id']}/models", headers=alice.headers()).json()
    board = {r["algorithm"]: r for r in (rows["items"] if isinstance(rows, dict) else rows)}
    setfit = board["nlp_setfit"]
    assert setfit["status"] == "trained" and setfit["params"]["where"] == "kaggle"
    assert setfit["params"]["pairs_per_text"] == 2 and setfit["params_source"]["pairs_per_text"] == "user"
    assert setfit["cv_mean"] is not None and setfit["test_metrics"].get("f1_macro") is not None
    assert board["nlp_tfidf_logreg"]["status"] == "trained"
    assert len(provider.runs) == 1 and all(r["internet"] for r in provider.runs.values())
    assert provider.deleted                                              # the run and the data were cleaned up
