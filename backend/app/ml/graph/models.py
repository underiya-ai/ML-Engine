"""
Graph model registry. Keys are what model_candidates and the registry store.

kinds:
    baseline   label propagation (no training: known labels spread to neighbours)
    features   a tabular model on node / pair features, trained by the shared Phase 5 Trainer
    gnn        GCN / GraphSAGE in plain PyTorch (gnn.py)
    heuristic  a link score without training (common neighbours, Adamic-Adar, ...)
"""

from dataclasses import dataclass

from app.ml.models import ALGORITHMS as TABULAR


NODE_CLS, NODE_REG, LINK = "node_classification", "node_regression", "link_prediction"


@dataclass(frozen=True)
class GraphAlgorithm:
    key: str
    label: str
    tasks: tuple[str, ...]
    kind: str
    family: str
    base: str | None = None        # tabular registry key (features kind)
    gnn: str | None = None         # gcn | sage
    heuristic: str | None = None   # heuristics.HEURISTICS name
    note: str = ""
    tunable: bool = True

    def build(self, problem, params, seed, n_jobs, n_classes):
        return TABULAR[self.base].build(problem, params, seed, n_jobs, n_classes)

    def space(self, trial, problem):
        return TABULAR[self.base].space(trial, problem)


_G = GraphAlgorithm
ALGORITHMS = {a.key: a for a in [
    _G("graph_label_propagation", "Label propagation (baseline)", (NODE_CLS, NODE_REG), "baseline", "baseline",
       tunable=False, note="known labels spread to neighbours; no training, the bar to beat"),
    _G("graph_logreg", "Logistic Regression on graph features", (NODE_CLS,), "features", "linear",
       base="logistic_regression", note="simple and explainable"),
    _G("graph_ridge", "Ridge on graph features", (NODE_REG,), "features", "linear", base="ridge",
       note="simple and explainable"),
    _G("graph_lightgbm", "LightGBM on graph features", (NODE_CLS, NODE_REG), "features", "boosting", base="lightgbm",
       note="strong on mixed structure + attribute features"),
    _G("graph_random_forest", "Random Forest on graph features", (NODE_CLS, NODE_REG), "features", "ensemble",
       base="random_forest", note="robust, little tuning"),
    _G("graph_gcn", "GCN (graph neural network)", (NODE_CLS, NODE_REG), "gnn", "gnn", gnn="gcn", tunable=False,
       note="learns from neighbours' features; fixed recipe, early stopping"),
    _G("graph_sage", "GraphSAGE (graph neural network)", (NODE_CLS, NODE_REG), "gnn", "gnn", gnn="sage",
       tunable=False, note="own features + neighbour mean; fixed recipe, early stopping"),
    _G("graph_common_neighbours", "Common neighbours", (LINK,), "heuristic", "heuristic",
       heuristic="common_neighbours", tunable=False, note="friends of friends; no training"),
    _G("graph_jaccard", "Jaccard similarity", (LINK,), "heuristic", "heuristic", heuristic="jaccard", tunable=False,
       note="shared neighbours relative to all neighbours; no training"),
    _G("graph_adamic_adar", "Adamic-Adar", (LINK,), "heuristic", "heuristic", heuristic="adamic_adar",
       tunable=False, note="shared neighbours, rare ones count more; often a strong baseline"),
    _G("graph_resource_allocation", "Resource allocation", (LINK,), "heuristic", "heuristic",
       heuristic="resource_allocation", tunable=False, note="like Adamic-Adar, stronger penalty for hubs"),
    _G("graph_preferential_attachment", "Preferential attachment", (LINK,), "heuristic", "heuristic",
       heuristic="preferential_attachment", tunable=False, note="busy nodes get more links; no training"),
    _G("graph_link_logreg", "Logistic Regression on pair features", (LINK,), "features", "linear",
       base="logistic_regression", note="combines all scores and node features"),
    _G("graph_link_lightgbm", "LightGBM on pair features", (LINK,), "features", "boosting", base="lightgbm",
       note="combines all scores and node features, non-linear"),
    _G("graph_link_sage", "GraphSAGE + dot product (GNN)", (LINK,), "gnn", "gnn", gnn="sage", tunable=False,
       note="learns node embeddings; close embeddings = likely link"),
]}


def for_task(task: str) -> list[GraphAlgorithm]:
    return [a for a in ALGORITHMS.values() if task in a.tasks]
