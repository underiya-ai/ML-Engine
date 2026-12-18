"""
Graph + Postgres checkpointer ka lifecycle.

Sync PostgresSaver use karte hain (async nahi): psycopg async Windows ke
ProactorEventLoop pe nahi chalta. Graph threadpool me graph.invoke() se chalta hai.
"""

import threading

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import get_settings


_lock = threading.Lock()
_pool: ConnectionPool | None = None
_graph = None


def get_graph():
    global _pool, _graph

    if _graph is not None:
        return _graph

    with _lock:
        if _graph is None:
            from app.workflows.tabular_prep import build_graph

            _pool = ConnectionPool(
                get_settings().psycopg_conninfo,
                min_size=1,
                max_size=10,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                open=True,
            )
            saver = PostgresSaver(_pool)
            saver.setup()  # checkpoint tables (idempotent)
            _graph = build_graph(saver)

    return _graph


def shutdown() -> None:
    """App band hone pe (ya tests me 'restart' simulate karne ke liye)."""
    global _pool, _graph
    with _lock:
        if _pool is not None:
            _pool.close()
        _pool = None
        _graph = None
