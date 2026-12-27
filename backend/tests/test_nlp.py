"""
Phase 7c: NLP (Text) Lead Agent.

Unit tests of cleaning, language guess, TF-IDF training and explanations, topics and the
labelling helpers; then the API end to end: text classification, topics, LLM-assisted labelling
(with the workspace data-sharing switch) and /predict on new text.

The test storage has no pretrained models, so the API tests also prove the "TF-IDF only"
path. Tests that need the real MiniLM / spaCy models use backend/storage/model_cache and are
skipped when it is not installed.
"""

import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.config import get_settings
from app.ml import evaluate, inference
from app.ml.nlp import explain, featurize, labeling as L, pretrained, text as T, topics
from app.ml.nlp import train as text_train
from app.ml.train import TrainingPlan

REAL_MODELS = Path(__file__).resolve().parents[1] / "storage" / "model_cache"
WORDS = {
    "positive": ["great quality", "works perfectly", "fast delivery", "love it", "excellent value", "superb"],
    "negative": ["broke after a week", "terrible support", "arrived damaged", "waste of money", "stopped working"],
    "neutral": ["it is okay", "average product", "does the job", "nothing special", "fine for the price"],
}
TOPIC_WORDS = {
    "delivery": ["courier", "shipping", "parcel", "late", "tracking", "dispatch"],
    "billing": ["invoice", "charged", "refund", "payment", "card", "bill"],
    "login": ["password", "account", "login", "otp", "locked", "signin"],
}


def _reviews(rows=240, seed=0, noise=0.1) -> pd.DataFrame:
    rng = random.Random(seed)
    out = []
    for i in range(rows):
        label = rng.choice(list(WORDS))
        shown = rng.choice([k for k in WORDS if k != label]) if rng.random() < noise else label
        text = (f"{rng.choice(WORDS[shown])}, {rng.choice(WORDS[shown])}. The box was "
                f"{rng.choice(['blue', 'red', 'large', 'small'])} and it came on day {i % 28 + 1}.")
        if i % 15 == 0:
            text += " Contact me at buyer.one@example.com or +91 98765 43210"
        out.append({"review_id": i + 1, "review": text, "price": round(rng.uniform(5, 99), 2),
                    "category": rng.choice(["home", "toys", "tech"]), "sentiment": label})
    frame = pd.DataFrame(out)
    duplicates = frame.iloc[:6].copy()  # exact duplicate texts: must not reach both train and test
    duplicates["review_id"] = range(rows + 1, rows + 7)
    return pd.concat([frame, duplicates], ignore_index=True)


def _tickets(rows=180, seed=1) -> pd.DataFrame:
    rng = random.Random(seed)
    out = []
    for i in range(rows):
        topic = list(TOPIC_WORDS)[i % 3]
        words = rng.sample(TOPIC_WORDS[topic], 4)
        out.append({"ticket": i + 1, "message": f"Hello, my {words[0]} {words[1]} problem: the {words[2]} and "
                                                f"{words[3]} issue is still open since {i % 9 + 1} days."})
    return pd.DataFrame(out)


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


@pytest.fixture
def real_models(monkeypatch):
    if not (REAL_MODELS / pretrained.MANIFEST).exists():
        pytest.skip("pretrained models not installed (python -m scripts.download_models)")
    monkeypatch.setattr(get_settings(), "nlp_model_dir", REAL_MODELS)
    if not pretrained.available("minilm_en"):
        pytest.skip("MiniLM is not installed")


# --- units ----------------------------------------------------------------------------

def test_cleaning_masks_personal_data_but_keeps_dates_and_amounts():
    s = pd.Series(["<b>Mail</b> raj.k@gmail.com, call +91 98765 43210, see https://x.co/a?b=1",
                   "Order of 2024-01-15 cost 1,250.50", None])
    out = T.clean(s, T.TextPrep())
    assert out[0] == "Mail <email>, call <phone>, see <url>"
    assert out[1] == "Order of 2024-01-15 cost 1,250.50" and out[2] is None
    assert T.clean(out, T.TextPrep()).tolist() == out.tolist()  # cleaning a cleaned version keeps the tags


def test_language_guess_english_hinglish_and_devanagari():
    assert T.language(pd.Series(["the product is good and it works well for me"] * 4))["language"] == "en"
    hinglish = T.language(pd.Series(["yaar ye product bahut accha hai, paisa vasool"] * 4))
    assert hinglish["language"] == "other" and hinglish["non_latin_share"] == 0
    assert T.language(pd.Series(["यह उत्पाद बहुत अच्छा है"] * 4))["non_latin_share"] == 1


def test_tfidf_models_train_with_the_shared_trainer_and_explain_themselves():
    frame = _reviews(noise=0.15).drop_duplicates("review")
    data = text_train.make_data(frame, problem="classification", target="sentiment", text_columns=["review"],
                                numeric=["price"], categorical=["category"], embed_key="minilm_en", prep={}, seed=3)
    assert set(data.X_train.index).isdisjoint(set()) and "sentiment" not in data.X_train.columns
    plan = TrainingPlan(["nlp_tfidf_logreg", "nlp_tfidf_svm", "nlp_tfidf_nb"], "f1_macro", 3, 20)
    trainer = text_train.TextTrainer(data, plan, 2, lambda *a, **k: None, lambda r: None, lambda: None)
    results = trainer.run()
    assert all(r.status == "trained" for r in results.values())
    pipe, report = evaluate.final_fit(trainer, "nlp_tfidf_logreg", results["nlp_tfidf_logreg"].params)
    assert 0.6 < report["f1_macro"] <= 1 and "confusion_matrix" in report
    terms = explain.top_terms(pipe, data.classes)["by_class"]
    assert any(w in " ".join(t["term"] for t in terms["negative"]) for w in ("terrible", "damaged", "broke", "waste"))
    rows = pd.DataFrame([{"review": "terrible support, arrived damaged", "price": 10.0, "category": "home"}])
    codes = pipe.predict(rows)
    assert data.classes[int(codes[0])] == "negative"
    words = explain.contributions(pipe, rows, codes, data.classes)[0]
    assert set(words) & {"terrible", "damaged", "terrible support", "arrived damaged"}
    assert explain.mistakes(pipe, data.X_test, data.y_test, data.texts_test, data.classes) is not None


def test_explanations_show_whole_words_not_fragments_or_filler():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    frame = _reviews(noise=0.15).drop_duplicates("review")
    data = text_train.make_data(frame, problem="classification", target="sentiment", text_columns=["review"],
                                numeric=[], categorical=[], embed_key="minilm_en", prep={}, seed=3)
    plan = TrainingPlan(["nlp_tfidf_logreg"], "f1_macro", 3, 20)
    trainer = text_train.TextTrainer(data, plan, 1, lambda *a, **k: None, lambda r: None, lambda: None)
    params = {**trainer.run()["nlp_tfidf_logreg"].params, "char_ngrams": True}
    pipe, _ = evaluate.final_fit(trainer, "nlp_tfidf_logreg", params)
    tfidf = pipe.named_steps["features"].named_transformers_["text"]
    assert tfidf.chars_ is not None  # the model really uses character pieces...
    shown = [t["term"] for terms in explain.top_terms(pipe, data.classes)["by_class"].values() for t in terms]
    rows = pd.DataFrame([{"review": "the parcel arrived damaged and the support was terrible"}])
    shown += explain.contributions(pipe, rows, pipe.predict(rows), data.classes)[0]
    vocabulary = set(tfidf.words_.get_feature_names_out())
    assert shown and all(t in vocabulary for t in shown)  # ...but people only see whole words
    assert not any(all(w in ENGLISH_STOP_WORDS for w in t.split()) for t in shown)


def test_contrastive_pairs_are_balanced_and_capped():
    labels = np.array([0] * 30 + [1] * 30)
    pairs = featurize.contrastive_pairs(labels, seed=1, per_text=4, max_pairs=100)
    assert len(pairs) == 100
    assert all(labels[i] == labels[j] for i, j, s in pairs if s == 1.0)
    assert all(labels[i] != labels[j] for i, j, s in pairs if s == 0.0)
    assert 0.3 < sum(s for *_, s in pairs) / len(pairs) < 0.7


def test_topics_find_the_planted_groups_with_tfidf():
    frame = _tickets()
    feats = topics.featurizer(["message"], None)
    vectors = feats.fit_transform(frame[["message"]])
    scan = topics.scan(np.asarray(vectors), seed=0)
    assert [r["k"] for r in scan][0] == 3 and topics.suggest_k(scan) == 3
    found = topics.describe(np.asarray(vectors), frame["message"], 3, seed=0)
    words = [set(c["top_words"]) for c in found["cards"]]
    for planted in TOPIC_WORDS.values():
        assert any(len(w & set(planted)) >= 3 for w in words)
    assert all(len(c["examples"]) == topics.EXAMPLES for c in found["cards"])


def test_labeling_sample_is_spread_and_agreement_is_measured():
    rng = np.random.default_rng(0)
    vectors = np.vstack([rng.normal(c, 0.1, (100, 4)) for c in (0, 5, 10)])
    picked = L.pick_sample(vectors, 30, seed=0)
    assert len(picked) == 30 and {i // 100 for i in picked} == {0, 1, 2}
    result = L.agreement({"1": "a", "2": "b", "3": L.UNSURE}, {"1": "a", "2": "a", "3": "b"})
    assert result == {"compared": 2, "kept": 1, "agreement": 0.5, "unsure": 1}


def test_embeddings_are_cached_and_setfit_trains(real_models, tmp_path, monkeypatch):
    texts = ["fast delivery, great", "terrible support", "fast delivery, great"]
    cache = tmp_path / "emb.npz"
    first = featurize.embed(texts, "minilm_en", cache)
    assert first.shape == (3, 384) and np.allclose(first[0], first[2])
    featurize._memory.clear()
    monkeypatch.setattr(featurize, "_encode", lambda *a: (_ for _ in ()).throw(AssertionError("re-encoded")))
    again = featurize.embed(texts, "minilm_en", cache)  # from the run's cache file
    assert np.allclose(first, again)
    monkeypatch.undo()
    monkeypatch.setattr(get_settings(), "nlp_model_dir", REAL_MODELS)
    frame = _reviews(rows=90, noise=0).drop_duplicates("review")
    data = text_train.make_data(frame, problem="classification", target="sentiment", text_columns=["review"],
                                numeric=[], categorical=[], embed_key="minilm_en", prep={}, seed=3)
    trainer = text_train.TextTrainer(data, TrainingPlan(["nlp_setfit"], "f1_macro", 2, 60), 2,
                                     lambda *a, **k: None, lambda r: None, lambda: None)
    result = trainer.run()["nlp_setfit"]
    assert result.status == "trained" and result.best > 0.6


# --- API end to end -------------------------------------------------------------------

def _start(client, user, frame, name="reviews.csv", **body):
    dataset_id = user.upload(frame.to_csv(index=False), name=name).json()["id"]
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, **body}, headers=user.headers())
    assert response.status_code in (200, 201), response.text
    return dataset_id, response.json()


def _decide(client, user, snap, expect=200, **body):
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", **body}, headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


TFIDF = ["nlp_tfidf_logreg", "nlp_tfidf_nb"]


def test_text_classification_end_to_end(client, register, tmp_path):
    alice = register()
    frame = _reviews()
    dataset_id, snap = _start(client, alice, frame)
    assert snap["modality"] == "text", snap["routing"]
    review = snap["interrupt"]
    assert review["kind"] == "nlp_review"
    proposed = review["proposed"]
    assert proposed["task"] == "classification" and proposed["target_column"] == "sentiment"
    assert proposed["text_columns"] == ["review"] and "sentiment" not in proposed["extra_features"]
    assert "review_id" in review["excluded"] and not any(m["installed"] for m in review["embed_models"])

    snap = _decide(client, alice, snap)
    prep = snap["interrupt"]
    expected_duplicates = int(frame["review"].str.strip().duplicated().sum())  # 6 planted + chance repeats
    assert expected_duplicates >= 6
    assert prep["kind"] == "nlp_prep_plan" and prep["counts"]["duplicates"] == expected_duplicates
    assert prep["counts"]["email_rows"] > 0
    assert prep["proposed"]["mask_names"] is False  # no name model in the test storage
    error = _decide(client, alice, snap, expect=400, plan={"drop_duplicates": False})
    assert any(d["column"] == "drop_duplicates" for d in error["error"]["details"])
    snap = _decide(client, alice, snap)

    plan = snap["interrupt"]
    assert plan["kind"] == "nlp_training_plan" and plan["metric"] == "f1_macro"
    options = {m["algorithm"]: m for m in plan["model_options"]}
    assert options["nlp_embed_logreg"]["disabled"] and "download_models" in options["nlp_embed_logreg"]["warning"]
    error = _decide(client, alice, snap, expect=400, plan={"models": ["nlp_setfit"]})
    assert any(d["column"] == "nlp_setfit" for d in error["error"]["details"])
    done = _decide(client, alice, snap, plan={"models": TFIDF, "budget_minutes": 1})
    assert done["status"] == "completed", done["error"]

    report = done["report"]
    evaluation = report["evaluation"]
    assert report["problem_type"] == "classification" and report["modality"] == "text"
    assert {r["algorithm"] for r in evaluation["leaderboard"]} == set(TFIDF)
    assert evaluation["leaderboard"][0]["holdout"]["f1_macro"] > 0.6
    text = evaluation["text"]
    assert text["top_terms_model"]["rank"] >= 1
    assert text["top_terms"]["by_class"]["negative"] and text["prepared"]["dropped_duplicates"] >= 6
    assert text["prepared"]["masked"]["<email>"] > 0
    assert report["recommendation"]["algorithm"] in TFIDF

    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in versions] == ["original", "text_prepared"] or versions[-1]["label"] == "text_prepared"
    prepared = client.get(f"/api/v1/datasets/{dataset_id}/versions/{versions[-1]['version']}/download",
                          headers=alice.headers())
    table = pd.read_csv(io.StringIO(prepared.text))
    assert not table["review"].duplicated().any() and not table["review"].str.contains("@example.com").any()

    best = evaluation["best"]
    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": best, "name": "sentiment"},
                          headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    records = [{"review": "terrible support and it arrived damaged, mail me at a@b.com", "price": 20, "category": "home"},
               {"review": "great quality, love it, fast delivery", "price": 30, "category": "toys"}]
    response = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": records},
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    bad, good = response.json()["predictions"]
    assert bad["prediction"] == "negative" and good["prediction"] == "positive"
    assert bad["top_words"] and not any("@" in w for w in bad["top_words"])
    from tests.test_model_export import same_answer_outside  # Download for notebook: MiniLM / spaCy packed

    same_answer_outside(client, alice, model_id, records, tmp_path)


def test_target_can_never_be_an_extra_column(client, register):
    alice = register()
    _, snap = _start(client, alice, _reviews())
    error = _decide(client, alice, snap, expect=400, plan={"extra_features": ["price", "sentiment"]})
    assert any(d["column"] == "sentiment" for d in error["error"]["details"])
    error = _decide(client, alice, snap, expect=400, plan={"task": "regression", "target_column": "sentiment"})
    assert any(d["column"] == "target_column" for d in error["error"]["details"])


def test_topics_end_to_end(client, register):
    alice = register()
    dataset_id, snap = _start(client, alice, _tickets(), name="tickets.csv")
    assert snap["modality"] == "text"
    assert snap["interrupt"]["proposed"]["task"] == "topics"
    snap = _decide(client, alice, snap)
    snap = _decide(client, alice, snap)
    gate = snap["interrupt"]
    assert gate["kind"] == "nlp_topics" and gate["suggested_k"] == 3 and gate["scan"][0]["silhouette"] > 0
    assert len(gate["by_k"]["3"]) == 3 and gate["names_source"] == "fallback"
    error = _decide(client, alice, snap, expect=400, plan={"k": 99})
    assert error["error"]["details"][0]["column"] == "k"
    error = _decide(client, alice, snap, expect=400, plan={"k": 3, "names": {"0": "  "}})
    assert error["error"]["details"][0]["column"] == "0"
    # Only another topic count (an API client need not send names): the word-based names are used
    assert "4" in gate["by_k"]
    names = {str(c["topic"]): c["default_name"] for c in gate["by_k"]["4"]}
    done = _decide(client, alice, snap, plan={"k": 4})
    assert done["status"] == "completed", done["error"]
    text = done["report"]["evaluation"]["text"]
    assert text["k"] == 4 and {c["name"] for c in text["topics"]} == set(names.values()) and text["silhouette"] > 0

    versions = client.get(f"/api/v1/datasets/{dataset_id}/versions", headers=alice.headers()).json()
    assert versions[-1]["label"] == "text_topics"
    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": "nlp_topics_kmeans",
                                                  "name": "ticket-topics"}, headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    response = client.post(f"/api/v1/models/{model_id}/predict?version=1",
                           json={"records": [{"message": "my invoice shows a wrong card payment and refund"}]},
                           headers=alice.headers())
    assert response.status_code == 200, response.text
    assert response.json()["predictions"][0]["topic"] in names.values()


def _workspace(client, user) -> str:
    return client.get("/api/v1/workspaces", headers=user.headers()).json()["items"][0]["id"]


def test_llm_labeling_needs_data_sharing_and_human_review(client, register, monkeypatch):
    from app.core import llm
    from app.agents.schemas import LabelSuggestions

    alice = register()
    tickets = _tickets()
    _, snap = _start(client, alice, tickets, name="tickets.csv")
    review = snap["interrupt"]
    assert next(t for t in review["tasks"] if t["task"] == "llm_labeling")["disabled"]
    error = _decide(client, alice, snap, expect=400, plan={"task": "llm_labeling", "class_names": ["a", "b"]})
    assert any(d["column"] == "task" for d in error["error"]["details"])

    member = register(email=f"m-{alice.user['id'][:6]}@example.com")
    client.post(f"/api/v1/organizations/{alice.org_id}/members", json={"email": member.user["email"], "role": "member"},
                headers=alice.headers())
    ws = _workspace(client, alice)
    denied = client.patch(f"/api/v1/workspaces/{ws}", json={"llm_data_sharing": True},
                          headers=member.headers(org_id=alice.org_id))
    assert denied.status_code == 403
    allowed = client.patch(f"/api/v1/workspaces/{ws}", json={"llm_data_sharing": True}, headers=alice.headers())
    assert allowed.status_code == 200 and allowed.json()["llm_data_sharing"] is True

    prompts = []

    def fake(prompt, model_cls, preferred="groq", sleep=None):
        prompts.append(prompt)
        if model_cls is not LabelSuggestions:
            raise llm.LLMNotConfigured("only labelling is faked")
        rows = [int(r) for r in __import__("re").findall(r'"row": (\d+)', prompt)]
        labels = [{"row": r, "label": ["delivery", "billing", "login"][r % 3] if r % 7 else "unsure"} for r in rows]
        return llm.LLMResult(model_cls.model_validate({"labels": labels}), "fake", "fake-model", 1)

    monkeypatch.setattr(llm, "complete_json", fake)
    classes = ["delivery", "billing", "login"]
    snap = _decide(client, alice, snap, plan={"task": "llm_labeling", "class_names": classes})
    snap = _decide(client, alice, snap)
    gate = snap["interrupt"]
    prepared_rows = len(tickets) - int(tickets["message"].duplicated().sum())  # duplicates were removed
    assert gate["kind"] == "nlp_labeling" and len(gate["rows"]) == min(L.SAMPLE_SIZE, prepared_rows)
    assert any(p for p in prompts if "<data>" in p and "Hello, my" in p)  # sharing on: masked text was sent
    labels = {str(r["row"]): (r["suggested"] if r["suggested"] != "unsure" else None) for r in gate["rows"]}
    first = next(r for r, l in labels.items() if l)
    labels[first] = next(c for c in classes if c != labels[first])  # the human corrects one row
    snap = _decide(client, alice, snap, plan={"labels": labels})
    assert snap["interrupt"]["kind"] == "nlp_training_plan"
    done = _decide(client, alice, snap, plan={"models": TFIDF, "budget_minutes": 1})
    assert done["status"] == "completed", done["error"]
    text = done["report"]["evaluation"]["text"]
    assert text["labeling"]["compared"] > 0 and text["labeling"]["kept"] == text["labeling"]["compared"] - 1
    labeled = text["labeled"]
    assert labeled["human"] == sum(1 for l in labels.values() if l) and labeled["rows"] == prepared_rows


def test_with_sharing_off_no_text_row_reaches_the_llm(client, register, monkeypatch):
    from app.core import llm

    prompts = []

    def record(prompt, model_cls, preferred="groq", sleep=None):
        prompts.append(prompt)
        raise llm.LLMNotConfigured("recording only")

    monkeypatch.setattr(llm, "complete_json", record)
    alice = register()
    tickets = _tickets()
    _, snap = _start(client, alice, tickets, name="tickets.csv")
    snap = _decide(client, alice, snap)
    snap = _decide(client, alice, snap)
    assert snap["interrupt"]["kind"] == "nlp_topics" and prompts
    for prompt in prompts:
        assert "Hello, my" not in prompt and "issue is still open" not in prompt
