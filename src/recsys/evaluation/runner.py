"""The offline evaluation: every system on the same users, the same targets, the same window."""

from __future__ import annotations

import resource
import time
from typing import Any

import numpy as np

from recsys.config import Settings
from recsys.core.registry import SettingsError, StageSpec, create
from recsys.core.stages import Retriever
from recsys.core.types import Dataset, History
from recsys.data.split import make_snapshots
from recsys.evaluation import metrics
from recsys.evaluation.cold_start import hide_items, new_items, new_users
from recsys.ranking.features import feature_names
from recsys.ranking.rankers import LambdaRank
from recsys.recommender import Recommender, train
from recsys.retrieval.embedding import EmbeddingRetriever

K = 10
DEPTHS = [10, 20, 50, 100, 200, 300, 500]
RELEVANCE = [1.0, 0.95, 0.9, 0.8, 0.7, 0.5, 0.3]
GENRE_LIMITS = [6, 4, 3]


def label_all(specs: list[StageSpec]) -> list[str]:
    """One distinct name per baseline: `als`, `popularity (days=30)`, `als #2`."""
    names: list[str] = []
    for spec in specs:
        days = spec.params.get("days")
        name = f"{spec.impl} (days={days})" if days else spec.impl
        copies = sum(n == name or n.startswith(f"{name} #") for n in names)
        names.append(f"{name} #{copies + 1}" if copies else name)
    return names


class _Scorer:
    """Metrics of top-10 lists for a fixed set of users."""

    def __init__(self, history: History, users: np.ndarray, targets: list[np.ndarray]) -> None:
        self.history, self.users, self.targets = history, users, targets
        self._liked_by = np.bincount(history.positives.item, minlength=len(history.catalogue))
        self.ndcg: dict[str, np.ndarray] = {}

    def __call__(self, name: str, lists: np.ndarray) -> dict[str, Any]:
        lists, catalogue = lists[:, :K], self.history.catalogue
        self.ndcg[name] = metrics.ndcg(lists, self.targets, K)
        n_warm = int(self.history.warm.sum())
        return {
            "ndcg@10": float(self.ndcg[name].mean()),
            "ndcg@10_interval": metrics.bootstrap_interval(self.ndcg[name]),
            "map@10": float(metrics.average_precision(lists, self.targets, K).mean()),
            "hit_rate@10": float(metrics.hit_rate(lists, self.targets, K).mean()),
            "coverage": metrics.coverage(lists, catalogue),
            "diversity": float(metrics.intra_list_diversity(lists, catalogue).mean()),
            "novelty": float(metrics.novelty(lists, self._liked_by, n_warm).mean()),
        }

    def gain(self, name: str, over: str) -> dict[str, Any]:
        """Paired difference in nDCG@10, so the spread between users cancels out."""
        difference = self.ndcg[name] - self.ndcg[over]
        return {
            "system": name,
            "over": over,
            "ndcg@10": float(difference.mean()),
            "interval": metrics.bootstrap_interval(difference),
        }


def evaluate(settings: Settings, dataset: Dataset, moment: str = "test") -> dict[str, Any]:
    if moment not in ("val", "test"):
        raise SettingsError(f"evaluate on val or test, not {moment!r}")
    started = time.perf_counter()
    model = train(settings, dataset, moment)
    trained = time.perf_counter()
    window = getattr(make_snapshots(dataset, settings.split, settings.positive_rating), moment)
    history, targets = model.history, window.targets()
    users = np.array([u for u in targets if history.warm[u]], dtype=int)
    truth = [targets[u] for u in users]
    scorer = _Scorer(history, users, truth)

    systems, retrieval, fitted = {}, {}, {}
    for name, spec in zip(label_all(settings.baselines), settings.baselines, strict=True):
        fitted[name] = retriever = _reuse(settings, model, spec)
        found = retriever.retrieve(users, DEPTHS[-1]).items
        systems[name] = scorer(name, found)
        retrieval[name] = {k: float(metrics.recall(found, truth, k).mean()) for k in DEPTHS}
    baselines = list(systems)

    pooled = model.pool.top(users, DEPTHS[-1]).items
    ranked = model.rank(users)
    systems["pool, fused order"] = scorer("pool, fused order", pooled)
    systems["pool + ranker"] = scorer("pool + ranker", ranked.items)
    final = "pool + ranker + " + settings.reranker.impl
    if settings.reranker.impl != "none":
        systems[final] = scorer(final, model.rerank(ranked, K))
    # The pool holds fewer than 500 items for most users, so deeper cuts repeat its full recall.
    retrieval["pool, fused order"] = {
        k: float(metrics.recall(pooled, truth, k).mean()) for k in DEPTHS
    }
    retrieval["pool + ranker"] = {
        k: float(metrics.recall(ranked.items, truth, k).mean()) for k in DEPTHS
    }
    best = max(baselines, key=lambda name: systems[name]["ndcg@10"]) if baselines else None
    gains = [scorer.gain("pool + ranker", "pool, fused order")]
    if best:
        gains.insert(0, scorer.gain("pool + ranker", best))
    if final in systems:
        gains.append(scorer.gain(final, "pool + ranker"))

    report = {
        "config": settings.model_dump(mode="json", exclude={"models_dir"}),
        "moment": moment,
        "data": {
            "users": len(dataset.user_ids),
            "items": len(dataset.catalogue),
            "events": len(dataset.interactions),
            "history_events": len(history.events),
            "window_events": len(window.future),
            "from": _day(history.as_of),
            "to": _day(window.future.time[-1]),
            "warm_users": len(users),
            "new_users": len(targets) - len(users),
            "likes_per_warm_user": float(np.mean([len(t) for t in truth])),
        },
        "pool_size": float((ranked.items >= 0).sum(axis=1).mean()),
        "systems": systems,
        "gains": gains,
        "retrieval": retrieval,
        "tradeoff": _tradeoff(model, ranked, scorer),
        "new_users": new_users(window),
        "new_items": _new_items(settings, window, fitted),
    }
    if isinstance(model.ranker, LambdaRank):
        names = feature_names(model.pool.names)
        shares = model.ranker.importance()
        order = np.argsort(-shares, kind="stable")
        report["importance"] = {names[i]: float(shares[i]) for i in order}
    report["cost"] = {
        "train_seconds": round(trained - started),
        "total_seconds": round(time.perf_counter() - started),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }
    return report


def _day(time_: float) -> str:
    return str(np.datetime64(int(time_), "s").astype("datetime64[D]"))


def _reuse(settings: Settings, model: Recommender, spec: StageSpec) -> Retriever:
    """The pool's own retriever when it has the same settings, else a fresh fit."""
    for own, retriever in zip(settings.retrieval.sources, model.pool.retrievers, strict=True):
        if own == spec:
            return retriever
    retriever = create("retriever", spec, seed=settings.seed, threads=settings.threads)
    retriever.fit(model.history)
    return retriever


def _tradeoff(model: Recommender, ranked, scorer: _Scorer) -> list[dict[str, Any]]:
    """Accuracy against variety for a range of re-ranker settings on one ranked list."""
    grid = [("mmr", "relevance", v) for v in RELEVANCE]
    grid += [("genre_cap", "limit", v) for v in GENRE_LIMITS]
    points = []
    for impl, key, value in grid:
        reranker = create("reranker", StageSpec(impl=impl, params={key: value}))
        result = scorer(f"{impl} {value}", model.rerank(ranked, K, reranker))
        points.append({"reranker": impl, key: value, **result})
    return points


def _new_items(settings: Settings, window, fitted: dict[str, Retriever]) -> dict[str, Any]:
    history = window.history
    embedding = {n: m for n, m in fitted.items() if isinstance(m, EmbeddingRetriever)}
    if not embedding:
        return {}
    unliked = np.setdiff1d(np.arange(len(history.catalogue)), history.positives.item)
    arrived = new_items(window, history, embedding, unliked)

    without, hidden = hide_items(history, share=0.1, seed=settings.seed)
    refitted = {}
    for name, spec in zip(label_all(settings.baselines), settings.baselines, strict=True):
        if name in embedding:
            model = create("retriever", spec, seed=settings.seed, threads=settings.threads)
            model.fit(without)
            refitted[name] = model
    return {
        "arrived": arrived,
        "hidden": new_items(window, without, refitted, hidden),
        "hidden_with_likes": new_items(window, history, embedding, hidden),
    }
