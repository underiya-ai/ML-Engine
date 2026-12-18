"""
Lifecycle of the graph and its Postgres checkpointer.

Uses the sync PostgresSaver (not async): psycopg async does not work on Windows'
ProactorEventLoop. The graph runs in the threadpool via graph.invoke().

Graph registry: workflows.type picks the graph.
- tabular_prep: Phase 1-2 linear graph, kept so existing runs can be viewed and resumed
- ml_workflow:  Phase 3 orchestrator with the Tabular Lead Agent subgraph
"""

import threading

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import get_settings


_lock = threading.Lock()
_pool: ConnectionPool | None = None
_saver: PostgresSaver | None = None
_graphs: dict = {}

DEFAULT_TYPE = "ml_workflow"


def _builder(workflow_type: str):
    if workflow_type == "tabular_prep":
        from app.workflows.tabular_prep import build_graph

        return build_graph
    if workflow_type == "ml_workflow":
        from app.agents.orchestrator.graph import build_ml_graph

        return build_ml_graph
    raise ValueError(f"Unknown workflow type: {workflow_type}")


def get_graph(workflow_type: str = DEFAULT_TYPE):
    global _pool, _saver

    graph = _graphs.get(workflow_type)
    if graph is not None:
        return graph

    with _lock:
        if _saver is None:
            _pool = ConnectionPool(
                get_settings().psycopg_conninfo,
                min_size=1,
                max_size=10,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=True,
            )
            _saver = PostgresSaver(_pool)
            _saver.setup()  # checkpoint tables (idempotent)
        if workflow_type not in _graphs:
            _graphs[workflow_type] = _builder(workflow_type)(_saver)

    return _graphs[workflow_type]


def shutdown() -> None:
    """On app shutdown (and in tests, to simulate a restart)."""
    global _pool, _saver
    with _lock:
        if _pool is not None:
            _pool.close()
        _pool = None
        _saver = None
        _graphs.clear()
