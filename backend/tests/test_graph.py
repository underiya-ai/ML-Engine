"""
Phase 7d: Graph Lead Agent.

Units: edge preparation, the router's edge-list check, and one test per leakage rule (test edges
never in the training graph, negatives never real edges, newest edges as the test with a time
column, holdout labels never reaching propagation or the GNN loss). Then the API end to end:
node prediction with a node table from the same workspace, link prediction, community insights,
/predict (and unknown nodes), and GNNs being optional.
"""

import io
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from app.agents.orchestrator import router
from app.ml import inference
from app.ml.graph import build, gnn, heuristics as H, prep, splits, train as GT
from app.ml.graph import features as F


GROUPS = ["red", "blue", "green"]
CITY = {"red": "Pune", "blue": "Delhi", "green": "Goa"}


def _edges(n=150, m=900, seed=0, with_time=True) -> pd.DataFrame:
    """Planted groups: 85% of links inside a group. A few self-loops and repeated links on purpose."""
    rng = np.random.default_rng(seed)
    group = np.arange(n) % 3
    rows = []
    for i in range(m):
        u = int(rng.integers(0, n))
        v = int(rng.choice(np.flatnonzero(group == group[u]))) if rng.random() < 0.85 else int(rng.integers(0, n))
        rows.append({"sender_id": f"acct{u:03d}", "receiver_id": f"acct{v:03d}", "amount": round(rng.uniform(1, 500), 2),
                     **({"created_at": f"2024-{1 + i * 12 // m:02d}-{1 + i % 28:02d}"} if with_time else {})})
    frame = pd.DataFrame(rows)
    extra = frame.iloc[:5].copy()  # repeated links (also reversed) must be merged before any split
    extra[["sender_id", "receiver_id"]] = extra[["receiver_id", "sender_id"]].to_numpy()
    loops = pd.DataFrame([{"sender_id": "acct001", "receiver_id": "acct001", "amount": 1.0,
                           **({"created_at": "2024-01-01"} if with_time else {})}])
    return pd.concat([frame, extra, loops], ignore_index=True)


def _people(n=150, seed=1, known=0.6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        g = GROUPS[i % 3]
        rows.append({"person_id": f"acct{i:03d}", "city": CITY[g] if rng.random() < 0.7 else rng.choice(list(CITY.values())),
                     "age": int(rng.integers(18, 70)), "role": g if rng.random() < known else None})
    rows.append({"person_id": "acct999", "city": "Pune", "age": 30, "role": "red"})  # in the table, no edge
    return pd.DataFrame(rows)


def _graph(frame, directed=False, time=None):
    std = prep.standard_edges(frame, "sender_id", "receiver_id", "amount", time)
    edges, _ = prep.prepare(std, prep.PrepPlan(), directed)
    return build.from_edges(edges, weight="weight", time="time" if time else None, directed=directed)


@pytest.fixture(autouse=True)
def fresh_cache():
    inference.clear_cache()
    yield
    inference.clear_cache()


# --- units ----------------------------------------------------------------------------

def test_preparation_merges_reversed_duplicates_and_drops_self_loops():
    frame = pd.DataFrame({"a": ["x", "y", "x", "z", None, 7, "7.0"], "b": ["y", "x", "x", "x", "y", "z", "q"],
                          "w": [1, 2, 3, 4, 5, 6, 7]})
    std = prep.standard_edges(frame, "a", "b", "w", None)
    assert std["source"].tolist()[-2:] == ["7", "7"]  # 7 and "7.0" are the same node
    edges, report = prep.prepare(std, prep.PrepPlan(), directed=False)
    assert report["missing_ends_dropped"] == 1 and report["self_loops_removed"] == 1
    assert report["duplicates_merged"] == 1
    xy = edges[(edges["source"] == "x") & (edges["target"] == "y")]
    assert len(xy) == 1 and xy["weight"].iloc[0] == 3  # 1 + 2 (sum rule)
    directed, report = prep.prepare(std, prep.PrepPlan(), directed=True)
    assert report["duplicates_merged"] == 0  # x->y and y->x are different links when edges have a direction


def test_router_needs_shared_ids_not_just_names():
    edges = _edges(with_time=False)
    kinds = {"sender_id": "categorical", "receiver_id": "categorical", "amount": "numeric"}
    score, note = router.graph_signal(edges, kinds)
    assert score >= 0.85 and "sender_id" in note
    stays = pd.DataFrame({"from": pd.date_range("2024-01-01", periods=60).astype(str),
                          "to": pd.date_range("2024-01-03", periods=60).astype(str), "price": range(60)})
    assert router.graph_signal(stays, {"from": "datetime", "to": "datetime", "price": "numeric"})[0] == 0
    trips = pd.DataFrame({"from": ["Pune", "Delhi", "Goa"] * 20, "to": ["Paris", "Rome", "Oslo"] * 20})
    score, note = router.graph_signal(trips, {"from": "categorical", "to": "categorical"})
    assert score < 0.7 and "only 0%" in note  # named like an edge list, but two different sets of values
    # Found in the live run (Zachary karate club): member_a / member_b, integer ids -> a suggestion, never routed
    rng = np.random.default_rng(3)
    club = pd.DataFrame({"member_a": rng.integers(0, 34, 78), "member_b": rng.integers(0, 34, 78)})
    score, note = router.graph_signal(club, {"member_a": "numeric", "member_b": "numeric"})
    assert score == 0.7 and "member_a" in note
    ratings = pd.DataFrame({"rating_1": rng.integers(1, 6, 200), "rating_2": rng.integers(1, 6, 200)})
    assert router.graph_signal(ratings, {"rating_1": "numeric", "rating_2": "numeric"})[0] == 0
    prices = pd.DataFrame({"price_a": rng.random(200) * 100, "price_b": rng.random(200) * 100})
    assert router.graph_signal(prices, {"price_a": "numeric", "price_b": "numeric"})[0] == 0


def test_two_communities_never_share_a_name():
    """Found in the live run: the LLM named two karate groups 'Mr. Hi club'."""
    from app.agents.graph import community_namer
    from app.agents.schemas import CommunityName, CommunityNames
    evidence = {"communities": [{"community": i, "default_name": d} for i, d in
                                enumerate(["club = Officer", "club = Mr. Hi", "club = Mr. Hi"])]}
    out = CommunityNames(names=[CommunityName(community=2, name="Mr. Hi club"),
                                CommunityName(community=1, name="Mr. hi club"),
                                CommunityName(community=0, name="Officer club")])
    fixed, rejected = community_namer.validate({}, evidence, out)
    names = [n.name for n in fixed.names]
    assert names == ["Officer club", "Mr. hi club", "club = Mr. Hi"] and len(rejected) == 1
    clash = CommunityNames(names=[CommunityName(community=0, name="club = Mr. Hi")])
    names = [n.name for n in community_namer.validate({}, evidence, clash)[0].names]
    assert len({n.lower() for n in names}) == 3


def test_counts_and_measures_cannot_be_node_ids():
    """Found in the live run: small node ids (0..33) matched an 'in_degree' column of another table."""
    from app.agents.graph.profiler import id_column_ok
    assert id_column_ok(pd.Series(range(34)))
    assert id_column_ok(pd.Series([f"AC{i:05d}" for i in range(500)]))
    assert id_column_ok(pd.Series([1.0, 2.0, 3.0, None]))
    assert not id_column_ok(pd.Series(np.random.default_rng(0).integers(0, 30, 4000)))   # a count
    assert not id_column_ok(pd.Series([0.12, 0.5, 0.77]))                               # a measure
    assert not id_column_ok(pd.Series([None, None], dtype=float))


def test_link_split_removes_test_edges_first_and_negatives_are_never_edges():
    g = _graph(_edges(with_time=False))
    task = GT.make_link_task(g, seed=3)
    s = task.split
    assert set(s.train).isdisjoint(s.test) and set(s.train).isdisjoint(s.val) and set(s.val).isdisjoint(s.test)
    train_keys = splits.pair_keys(task.g_train.src, task.g_train.dst, g.n, False)
    test_pos = task.test_pairs[task.test_y == 1]
    assert not np.isin(splits.pair_keys(test_pos[:, 0], test_pos[:, 1], g.n, False), train_keys).any()
    every_edge = splits.pair_keys(g.src, g.dst, g.n, False)
    negatives = np.vstack([s.val_neg, s.test_neg])
    neg_keys = splits.pair_keys(negatives[:, 0], negatives[:, 1], g.n, False)
    assert not np.isin(neg_keys, every_edge).any() and len(np.unique(neg_keys)) == len(neg_keys)
    # Features come from the training graph: a test edge cannot count itself as a shared neighbour path
    full = H.scores(g.adjacency(), test_pos)["common_neighbours"].to_numpy()
    held = task.X_test["common_neighbours"].to_numpy()[:len(test_pos)]
    assert np.all(held <= full) and held.sum() < full.sum()
    assert task.node_features["degree"].sum() == 2 * task.g_train.m  # degrees without the held-out edges


def test_time_split_tests_on_the_newest_edges():
    g = _graph(_edges(), time="created_at")
    s = splits.link_split(g, seed=1)
    assert s.by_time and g.time[s.test].min() >= g.time[s.train].max()
    assert g.time[s.val].min() >= g.time[s.train].max()


def test_holdout_labels_never_reach_propagation_or_the_gnn():
    g = _graph(_edges(with_time=False))
    G = g.to_networkx()
    from app.ml.graph import communities as C

    labels, _ = C.louvain(G, g.n, 1.0, 1)
    structural, _ = F.structural(g, 1, labels, G=G)
    index = g.index()
    people = _people().set_index("person_id")
    role = pd.Series([people["role"].get(k) for k in g.nodes], dtype=object)
    task = GT.make_node_task(g, structural, None, [], [], role, "node_classification", 1)
    assert len(set(task.train_idx) & set(task.test_idx)) == 0
    flipped = task.y.copy()
    flipped[task.test_idx] = (flipped[task.test_idx] + 1) % len(task.classes)  # different holdout answers
    a, _ = GT.propagate(task.adj, task.y, task.train_idx, True, len(task.classes))
    b, _ = GT.propagate(task.adj, flipped, task.train_idx, True, len(task.classes))
    assert np.array_equal(a, b)
    if gnn.available():
        pytest.skip("PyTorch missing")  # pragma: no cover
    X = GT.matrix(task.X, task.numeric, task.categorical, task.train_idx)
    fit_idx, val_idx = GT._inner_split(task)
    runs = [gnn.fit_node("sage", X, task.adj, y, fit_idx, val_idx, classification=True, n_classes=3, seed=5,
                         deadline=float("inf"), check=lambda: None, val_score=lambda v: 0.0, threads=1,
                         params={"max_epochs": 15, "patience": 100}) for y in (task.y, flipped)]
    assert all(np.array_equal(runs[0].state[k], runs[1].state[k]) for k in runs[0].state)
    assert index  # graph ids were mapped


def test_trained_models_beat_chance_on_planted_groups():
    g = _graph(_edges(with_time=False))
    G = g.to_networkx()
    from app.ml.graph import communities as C

    scan = C.scan(g, 1, G=G)
    assert max(o["modularity"] for o in scan) > 0.3 and C.suggest(scan) in [o["resolution"] for o in scan]
    labels, _ = C.louvain(G, g.n, 1.0, 1)
    structural, _ = F.structural(g, 1, labels, G=G)
    people = _people().set_index("person_id")
    role = pd.Series([people["role"].get(k) for k in g.nodes], dtype=object)
    task = GT.make_node_task(g, structural, None, [], [], role, "node_classification", 1)
    report, pred, proba, _ = GT.evaluate_node(task, "graph_label_propagation", {}, "f1_macro", 1, lambda: None)
    assert report["accuracy"] > 0.6 and len(pred) == g.n and proba.shape == (g.n, 3)


def test_missing_number_labels_are_unknown_nodes_not_a_class():
    """A 0/1 label read from CSV is float64 with NaN for unlabelled nodes. Those nodes must be
    predicted, never become a class called 'nan' (bug seen on a fraud dataset)."""
    from app.ml.graph import bundle

    g = _graph(_edges(with_time=False))
    people = _people().set_index("person_id")
    codes = {name: float(i) for i, name in enumerate(sorted(people["role"].dropna().unique()))}
    labels = pd.Series([codes.get(people["role"].get(k)) for k in g.nodes], dtype="float64")
    labels[::3] = np.nan
    structural = pd.DataFrame({"degree": g.adjacency().sum(axis=1).A1}, dtype="float64")
    task = GT.make_node_task(g, structural, None, [], [], labels, "node_classification", 1)
    assert "nan" not in task.classes and task.classes == sorted(str(v) for v in codes.values())
    assert (np.isnan(task.y) == labels.isna().to_numpy()).all()      # unknown stays unknown, known stays known

    path = bundle.save_node(algorithm="graph_label_propagation", task="node_classification", target="role",
                            classes=task.classes, nodes=g.nodes, pred=np.zeros(g.n, dtype=int), proba=None,
                            known=labels, metric="f1_macro", directory=Path(tempfile.mkdtemp()))
    known = joblib.load(path)["graph"]["known"]
    assert all((k is None) == pd.isna(v) for k, v in zip(known, labels))


# --- API end to end -------------------------------------------------------------------

def _upload(user, frame, name, headers=None):
    response = user.client.post("/api/v1/datasets/upload", headers={**user.headers(), **(headers or {})},
                                files={"file": (name, io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _start(client, user, dataset_id, **body):
    response = client.post("/api/v1/workflows", json={"dataset_id": dataset_id, **body}, headers=user.headers())
    assert response.status_code in (200, 201), response.text
    return response.json()


def _decide(client, user, snap, expect=200, **body):
    response = client.post(f"/api/v1/approvals/{snap['approval_id']}/decision",
                           json={"action": "approve", **body}, headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()["workflow"] if expect == 200 else response.json()


def _columns(error) -> set:
    return {d["column"] for d in error["error"]["details"]}


def _predict(client, user, model_id, records, expect=200):
    response = client.post(f"/api/v1/models/{model_id}/predict?version=1", json={"records": records},
                           headers=user.headers())
    assert response.status_code == expect, response.text
    return response.json()


def test_node_prediction_with_a_node_table_end_to_end(client, register, tmp_path):
    alice = register()
    people_id = _upload(alice, _people(), "people.csv")
    edges_id = _upload(alice, _edges(), "transfers.csv")
    snap = _start(client, alice, edges_id)
    assert snap["modality"] == "graph", snap["routing"]
    review = snap["interrupt"]
    assert review["kind"] == "graph_review"
    proposed = review["proposed"]
    assert proposed["task"] == "node_prediction" and proposed["graph_task"] == "node_classification"
    assert proposed["source"] == "sender_id" and proposed["label_column"] == "role"
    assert proposed["node_table"]["dataset_id"] == people_id and proposed["node_table"]["id_column"] == "person_id"
    assert "role" not in proposed["node_features"] and "city" in proposed["node_features"]

    # The label can never be a feature; a dataset of another workspace can never be the node table
    error = _decide(client, alice, snap, expect=400, plan={"node_features": ["city", "role"]})
    assert "role" in _columns(error)
    ws = client.post("/api/v1/workspaces", json={"name": "Other"}, headers=alice.headers()).json()
    foreign = _upload(alice, _people(), "people-elsewhere.csv", headers={"X-Workspace-ID": ws["id"]})
    error = _decide(client, alice, snap, expect=400,
                    plan={"node_table": {"dataset_id": foreign, "id_column": "person_id"}})
    assert "node_table" in _columns(error)

    snap = _decide(client, alice, snap)
    prep_gate = snap["interrupt"]
    assert prep_gate["kind"] == "graph_prep_plan" and prep_gate["facts"]["self_loops"] >= 1
    assert prep_gate["facts"]["duplicates"] >= 5 and prep_gate["facts"]["isolated_in_node_table"] == 1
    snap = _decide(client, alice, snap)
    plan = snap["interrupt"]
    assert plan["kind"] == "graph_training_plan" and plan["metric"] == "f1_macro"
    assert {"graph_label_propagation", "graph_lightgbm"} <= {m["algorithm"] for m in plan["model_options"]}
    models = ["graph_label_propagation", "graph_logreg", "graph_sage"]
    done = _decide(client, alice, snap, plan={"models": models, "budget_minutes": 1})
    assert done["status"] == "completed", done["error"]

    evaluation = done["report"]["evaluation"]
    assert done["report"]["modality"] == "graph" and evaluation["problem_type"] == "graph_node_classification"
    assert {r["algorithm"] for r in evaluation["leaderboard"]} <= set(models)
    assert evaluation["leaderboard"][0]["holdout"]["accuracy"] > 0.5
    found = evaluation["graph"]
    assert found["picture"]["nodes"] and found["output"]["known"] > 0 and found["output"]["predicted"] > 0
    assert found["prepared"]["node_table"]["graph_nodes_with_row"] == found["nodes"]

    versions = client.get(f"/api/v1/datasets/{edges_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in versions][-2:] == ["graph_prepared", "graph_nodes"]
    nodes = pd.read_csv(io.StringIO(client.get(f"/api/v1/datasets/{edges_id}/versions/{versions[-1]['version']}/download",
                                               headers=alice.headers()).text))
    assert {"node", "pagerank", "community", "predicted_label", "label_source"} <= set(nodes.columns)
    assert "acct999" in set(nodes["node"])  # isolated node-table row kept (plan default)
    original = client.get(f"/api/v1/datasets/{people_id}/versions", headers=alice.headers()).json()
    assert [v["label"] for v in original] == ["original"]  # the node table is never changed

    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": evaluation["best"],
                                                  "name": "roles"}, headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    rows = _predict(client, alice, model_id, [{"node": "acct003"}, {"node": "acct004"}])["predictions"]
    assert rows[0]["prediction"] in GROUPS and set(rows[0]["probabilities"]) == set(GROUPS)
    assert rows[0]["label_source"] in ("known", "model")
    error = _predict(client, alice, model_id, [{"node": "nobody@example.com"}], expect=400)
    assert error["error"]["code"] == "unknown_node"
    from tests.test_model_export import same_answer_outside  # Download for notebook

    same_answer_outside(client, alice, model_id, [{"node": "acct003"}, {"node": "acct004"}], tmp_path)


def test_link_prediction_end_to_end(client, register, tmp_path):
    alice = register()
    edges_id = _upload(alice, _edges(), "transfers.csv")
    snap = _start(client, alice, edges_id)
    assert snap["interrupt"]["proposed"]["task"] == "insights"  # no node table: nothing to predict per node
    error = _decide(client, alice, snap, expect=400, plan={"task": "node_prediction"})
    assert "task" in _columns(error)
    snap = _decide(client, alice, snap, plan={"task": "link_prediction", "time": "created_at"})
    error = _decide(client, alice, snap, expect=400, plan={"merge_duplicates": False})
    assert "merge_duplicates" in _columns(error)
    snap = _decide(client, alice, snap)
    plan = snap["interrupt"]
    assert plan["metric"] == "average_precision"
    assert {"graph_adamic_adar", "graph_link_lightgbm"} <= {m["algorithm"] for m in plan["model_options"]}
    done = _decide(client, alice, snap, plan={"models": ["graph_adamic_adar", "graph_common_neighbours",
                                                         "graph_link_logreg"], "budget_minutes": 1})
    assert done["status"] == "completed", done["error"]
    evaluation = done["report"]["evaluation"]
    assert evaluation["problem_type"] == "graph_link_prediction"
    board = {r["algorithm"]: r for r in evaluation["leaderboard"]}
    assert board["graph_adamic_adar"]["holdout"]["average_precision"] > 0
    assert evaluation["graph"]["split"]["by_time"] is True and evaluation["graph"]["examples"]

    versions = client.get(f"/api/v1/datasets/{edges_id}/versions", headers=alice.headers()).json()
    assert versions[-1]["label"] == "graph_links"
    created = client.post("/api/v1/models", json={"workflow_id": done["id"], "algorithm": "graph_adamic_adar",
                                                  "name": "who-pays-whom"}, headers=alice.headers())
    assert created.status_code == 201, created.text
    model_id = created.json()["model"]["id"]
    top = _predict(client, alice, model_id, [{"source": "acct003", "k": 5}])["predictions"][0]
    assert top["k"] == 5 and len(top["links"]) <= 5
    pair = _predict(client, alice, model_id, [{"source": "acct003", "target": "acct006"}])["predictions"][0]
    assert pair["score"] >= 0 and isinstance(pair["already_linked"], bool)
    assert _predict(client, alice, model_id, [{"source": "ghost"}], expect=400)["error"]["code"] == "unknown_node"
    from tests.test_model_export import same_answer_outside  # Download for notebook

    same_answer_outside(client, alice, model_id, [{"source": "acct003", "k": 5}], tmp_path)


def test_community_insights_end_to_end(client, register):
    alice = register()
    people_id = _upload(alice, _people(), "people.csv")
    edges_id = _upload(alice, _edges(with_time=False), "transfers.csv")
    snap = _start(client, alice, edges_id)
    assert snap["interrupt"]["proposed"]["node_table"]["id_column"] == "person_id"
    bad_key = {"dataset_id": people_id, "id_column": "age"}   # repeated numbers: not one row per node
    error = _decide(client, alice, snap, expect=400, plan={"task": "insights", "label_column": None, "node_table": bad_key})
    assert "node_table" in _columns(error)
    snap = _decide(client, alice, snap, plan={"task": "insights", "label_column": None})
    snap = _decide(client, alice, snap)
    gate = snap["interrupt"]
    assert gate["kind"] == "graph_communities" and len(gate["scan"]) >= 3
    suggested = gate["suggested_resolution"]
    cards = gate["by_resolution"][str(suggested)]
    assert cards and any(c.get("traits") for c in cards)  # city differs per planted group
    assert "accuracy" in gate["note"]
    error = _decide(client, alice, snap, expect=400, plan={"resolution": 7.5})
    assert "resolution" in _columns(error)
    error = _decide(client, alice, snap, expect=400, plan={"names": {"99": "x"}})
    assert "names.99" in _columns(error)
    done = _decide(client, alice, snap, plan={"names": {"0": "Biggest group"}})
    assert done["status"] == "completed", done["error"]
    found = done["report"]["evaluation"]["graph"]
    assert found["modularity"] > 0.2 and found["communities"][0]["name"] == "Biggest group"
    assert found["important_nodes"] and "accuracy" in found["modularity_note"]
    versions = client.get(f"/api/v1/datasets/{edges_id}/versions", headers=alice.headers()).json()
    assert versions[-1]["label"] == "graph_nodes"

    # Found in the live run: a second run must not start on the result table (one row per node)
    result = versions[-1]["version"]
    again = _start(client, alice, edges_id)
    assert again["input_version"] != result and again["modality"] == "graph"
    response = client.post("/api/v1/workflows", json={"dataset_id": edges_id, "version": result, "modality": "graph"},
                           headers=alice.headers())
    assert response.status_code == 400 and response.json()["error"]["code"] == "result_version"


def test_gnns_are_optional(client, register, monkeypatch):
    monkeypatch.setattr(gnn, "available", lambda: "PyTorch is not available on this server (test)")
    alice = register()
    _upload(alice, _people(), "people.csv")
    snap = _start(client, alice, _upload(alice, _edges(with_time=False), "transfers.csv"))
    snap = _decide(client, alice, _decide(client, alice, snap))
    options = {m["algorithm"]: m for m in snap["interrupt"]["model_options"]}
    assert options["graph_gcn"]["disabled"] and "PyTorch" in options["graph_gcn"]["warning"]
    assert "graph_gcn" not in snap["interrupt"]["proposed"]["models"]
    error = _decide(client, alice, snap, expect=400, plan={"models": ["graph_gcn"]})
    assert "graph_gcn" in _columns(error)
    done = _decide(client, alice, snap, plan={"models": ["graph_label_propagation", "graph_logreg"],
                                              "budget_minutes": 1})
    assert done["status"] == "completed", done["error"]


def test_running_the_same_pipeline_again_reuses_the_versions(client, register):
    alice = register()
    edges_id = _upload(alice, _edges(), "transfers.csv")

    def prepare():
        snap = _start(client, alice, edges_id)
        snap = _decide(client, alice, snap)          # review
        snap = _decide(client, alice, snap)          # preparation
        assert snap["output_versions"], snap.get("error")
        return snap

    def listed():
        response = client.get(f"/api/v1/datasets/{edges_id}/versions", headers=alice.headers())
        return [(v["version"], v["label"]) for v in response.json()]

    first = prepare()
    before = listed()
    assert len(before) > 1
    second = prepare()
    assert listed() == before                                      # no copies of the same data
    assert second["output_versions"] == first["output_versions"]   # the run still shows its versions
