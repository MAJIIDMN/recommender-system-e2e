"""Latency of the running API, and approximate against exact search."""

from __future__ import annotations

import http.client
import json
import os
import platform
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from recsys.bundle import Bundle, load
from recsys.core.registry import StageSpec, create
from recsys.retrieval.embedding import EmbeddingRetriever


def percentiles(seconds: list[float]) -> dict[str, float]:
    p50, p95, p99 = np.percentile(np.array(seconds) * 1000, [50, 95, 99])
    return {"p50_ms": round(p50, 1), "p95_ms": round(p95, 1), "p99_ms": round(p99, 1)}


@contextmanager
def server(models_dir: Path) -> Iterator[int]:
    """Start `recsys serve` in its own process on a free port and wait until it answers."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "recsys.cli", "serve", "--port", str(port)]
    command += ["--models-dir", str(models_dir)]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"the server stopped: {process.stderr.read().decode()[-500:]}")
            try:
                _get(http.client.HTTPConnection("127.0.0.1", port, timeout=5), "/healthz")
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError("the server did not answer within 60 s") from None
                time.sleep(0.2)
        yield port
    finally:
        process.terminate()
        process.wait(timeout=10)


def _get(connection: http.client.HTTPConnection, path: str) -> dict[str, Any]:
    connection.request("GET", path)
    response = connection.getresponse()
    body = response.read()
    if response.status != 200:
        raise RuntimeError(f"GET {path} answered {response.status}")
    return json.loads(body)


def load_test(port: int, user_ids: np.ndarray, clients: int, k: int = 10) -> dict[str, Any]:
    """Each client keeps one connection open and sends its share of the requests back to back."""

    def client(ids: np.ndarray) -> list[float]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        taken = []
        for user_id in ids:
            start = time.perf_counter()
            _get(connection, f"/recommend?user_id={user_id}&k={k}")
            taken.append(time.perf_counter() - start)
        connection.close()
        return taken

    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as threads:
        taken = [t for part in threads.map(client, np.array_split(user_ids, clients)) for t in part]
    elapsed = time.perf_counter() - start
    return {
        "clients": clients,
        "requests": len(taken),
        **percentiles(taken),
        "requests_per_second": round(len(taken) / elapsed, 1),
    }


def compare_indexes(
    vectors: np.ndarray, queries: np.ndarray, k: int, ef_search: list[int]
) -> list[dict[str, Any]]:
    """One query at a time, as the API does. Recall is the overlap with the exact top k."""
    specs = [StageSpec(impl="exact")]
    specs += [StageSpec(impl="hnsw", params={"ef_search": ef}) for ef in ef_search]
    truth, rows = None, []
    for spec in specs:
        index = create("index", spec)
        start = time.perf_counter()
        index.build(vectors)
        built = time.perf_counter() - start
        taken, found = [], []
        for query in queries:
            start = time.perf_counter()
            found.append(index.search(query[None, :], k).items[0])
            taken.append(time.perf_counter() - start)
        truth = truth or found
        overlap = [len(np.intersect1d(a, b)) / k for a, b in zip(truth, found, strict=True)]
        rows.append(
            {
                "index": spec.impl,
                **spec.params,
                "recall": round(float(np.mean(overlap)), 4),
                **percentiles(taken),
                "build_seconds": round(built, 1),
            }
        )
    return rows


def clustered_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Made-up unit vectors around 200 centres, for a catalogue larger than MovieLens."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(200, dim))
    vectors = centres[rng.integers(200, size=n)] + rng.normal(0, 0.7, (n, dim))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def cpu_name() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        lines = []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.machine()


def run(models_dir: Path, requests: int, synthetic_items: int, seed: int = 0) -> dict[str, Any]:
    bundle: Bundle = load(models_dir)
    recommender = bundle.recommender
    rng = np.random.default_rng(seed)
    ids = rng.choice(bundle.user_ids[recommender.history.warm], requests)
    load_average = round(os.getloadavg()[0], 2)
    with server(models_dir) as port:
        load_test(port, ids[: min(50, requests)], clients=1)  # warm-up, not counted
        serving = [load_test(port, ids, clients) for clients in (1, 4, 16)]
    indexes = {}
    for name, retriever in zip(recommender.pool.names, recommender.pool.retrievers, strict=True):
        if isinstance(retriever, EmbeddingRetriever):
            users = rng.choice(np.flatnonzero(recommender.history.warm), 200)
            indexes[f"{name}, {len(retriever.item_vectors)} items"] = compare_indexes(
                retriever.item_vectors, retriever.user_vectors[users], 100, [128, 512]
            )
    made_up = clustered_vectors(synthetic_items + 200, 32, seed)
    indexes[f"made-up vectors, {synthetic_items} items"] = compare_indexes(
        made_up[:synthetic_items], made_up[synthetic_items:], 100, [128, 512]
    )
    return {
        "model_version": bundle.version,
        "cpu": cpu_name(),
        "cpus": os.cpu_count(),
        "load_average_before": load_average,
        "serving": serving,
        "indexes": indexes,
    }


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Serving benchmark",
        "",
        f"Client, server and everything else share one machine with {result['cpus']} CPUs "
        f"({result['cpu']}). The load average over one minute was "
        f"{result['load_average_before']} before the start. "
        "One server process, 10 items per request, warm users drawn at random.",
        "",
        "| Clients | Requests | p50 | p95 | p99 | Requests/s |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in result["serving"]:
        lines.append(
            f"| {r['clients']} | {r['requests']} | {r['p50_ms']} ms | {r['p95_ms']} ms "
            f"| {r['p99_ms']} ms | {r['requests_per_second']} |"
        )
    lines += [
        "",
        "## Exact against approximate search",
        "",
        "Top 100, one query at a time. Recall is the overlap with exact search.",
        "",
        "| Vectors | Index | Recall | p50 | p95 | Build |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, rows in result["indexes"].items():
        for r in rows:
            index = r["index"] + (f", ef {r['ef_search']}" if "ef_search" in r else "")
            lines.append(
                f"| {name} | {index} | {r['recall']:.3f} | {r['p50_ms']} ms "
                f"| {r['p95_ms']} ms | {r['build_seconds']} s |"
            )
    return "\n".join(lines) + "\n"
