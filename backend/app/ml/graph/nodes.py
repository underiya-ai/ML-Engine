"""
The optional node table: another dataset of the same workspace, joined to the graph by an id
column. Every node gets its row (attributes, label); nodes without a row get missing values.
"""

import numpy as np
import pandas as pd

from app.ml.graph.build import node_keys


def keyed(frame: pd.DataFrame, id_column: str) -> tuple[pd.DataFrame, dict]:
    """One row per id (the first one wins); rows without an id are dropped."""
    keys = node_keys(frame[id_column])
    present = keys.notna()
    table = frame[present].copy()
    table.index = pd.Index(keys[present].astype(str), name="__node__")
    duplicated = table.index.duplicated(keep="first")
    report = {"rows": len(frame), "rows_without_id": int((~present).sum()), "duplicate_ids": int(duplicated.sum())}
    return table[~duplicated].drop(columns=[id_column]), report


def overlap(edge_ids: set[str], ids: pd.Series) -> dict:
    keys = set(node_keys(ids).dropna().astype(str))
    matched = len(edge_ids & keys)
    return {"graph_nodes": len(edge_ids), "matched": matched,
            "share_of_graph": round(matched / max(len(edge_ids), 1), 4),
            "table_ids": len(keys), "table_ids_not_in_graph": len(keys - edge_ids)}


def align(table: pd.DataFrame, nodes: np.ndarray) -> pd.DataFrame:
    """Rows in node order (row i = node i)."""
    return table.reindex(pd.Index(nodes.astype(str))).reset_index(drop=True)


def join_report(table: pd.DataFrame, nodes: np.ndarray, keyed_report: dict) -> dict:
    graph_ids = pd.Index(nodes.astype(str))
    matched = int(graph_ids.isin(table.index).sum())
    return {**keyed_report, "graph_nodes": len(graph_ids), "graph_nodes_with_row": matched,
            "graph_nodes_without_row": len(graph_ids) - matched,
            "table_rows_not_in_graph": int((~table.index.isin(graph_ids)).sum())}
