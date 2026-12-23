import numpy as np
import pytest

from recsys.core.registry import StageSpec, create
from recsys.core.types import NO_ITEM, Catalogue, History, Interactions
from recsys.evaluation.metrics import recall
from recsys.retrieval.als import ALS
from recsys.retrieval.item_cf import ItemCF
from recsys.retrieval.popularity import Popularity

RETRIEVERS = [
    StageSpec(impl="popularity"),
    StageSpec(impl="item_cf"),
    StageSpec(impl="als", params={"factors": 16}),
    StageSpec(impl="als", params={"factors": 16, "index": {"impl": "hnsw"}}),
    StageSpec(impl="two_tower", params={"dim": 16, "hidden": 16, "epochs": 5, "rate": 0.01}),
]


def warm_targets(snapshot):
    targets = snapshot.targets()
    users = np.array([u for u in targets if snapshot.history.warm[u]])
    return users, [targets[u] for u in users]


@pytest.fixture(params=RETRIEVERS, ids=lambda s: s.impl + ("+hnsw" if "index" in s.params else ""))
def fitted(request, snapshots):
    retriever = create("retriever", request.param)
    retriever.fit(snapshots.val.history)
    return request.param, retriever, snapshots.val


def test_candidates_are_unseen_unique_and_best_first(fitted):
    _, retriever, snap = fitted
    users, _ = warm_targets(snap)
    found = retriever.retrieve(users, 30)
    assert found.items.shape == (len(users), 30)
    for user, items, scores in zip(users, found.items, found.scores, strict=True):
        real = items[items != NO_ITEM]
        assert len(set(real)) == len(real)
        assert not set(real) & set(snap.history.seen[user].indices)
        assert np.all(np.diff(scores[: len(real)]) <= 1e-6)


def test_score_agrees_with_retrieve(fitted):
    _, retriever, snap = fitted
    users, _ = warm_targets(snap)
    found = retriever.retrieve(users[:5], 5)
    assert np.allclose(retriever.score(users[:5], found.items), found.scores, atol=1e-4)


def test_a_restored_retriever_returns_the_same_candidates(fitted):
    spec, retriever, snap = fitted
    twin = create("retriever", spec)
    twin.restore(retriever.state(), snap.history)
    users, _ = warm_targets(snap)
    assert np.array_equal(retriever.retrieve(users, 20).items, twin.retrieve(users, 20).items)


@pytest.mark.parametrize("impl", ["item_cf", "als"])
def test_personal_retrieval_beats_a_random_pick(snapshots, impl):
    snap = snapshots.val
    retriever = create("retriever", StageSpec(impl=impl))
    retriever.fit(snap.history)
    users, targets = warm_targets(snap)
    unseen = len(snap.history.catalogue) - np.diff(snap.history.seen[users].indptr)
    assert recall(retriever.retrieve(users, 20).items, targets, 20).mean() > 1.3 * np.mean(
        20 / unseen
    )


def small_history(pairs, n_users, n_items):
    users, items = np.array(pairs).T
    catalogue = Catalogue(
        np.arange(n_items),
        [str(i) for i in range(n_items)],
        np.full(n_items, 2000),
        np.eye(n_items, 2, dtype=bool) | (np.arange(n_items) >= 2)[:, None],
        ["x", "y"],
    )
    n = len(pairs)
    events = Interactions(users, items, np.full(n, 5.0), np.arange(n) * 86_400)
    return History(events, catalogue, n_users, as_of=n * 86_400)


def test_co_occurrence_recommends_what_similar_users_liked():
    history = small_history([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 2), (3, 3)], 4, 4)
    model = ItemCF(shrink=0)
    model.fit(history)
    found = model.retrieve(np.array([2]), 3)
    assert found.items.tolist() == [[1, NO_ITEM, NO_ITEM]]
    # Item 0 has three likes and item 1 two, both twice together: 2 / sqrt(3 * 2).
    assert found.scores[0, 0] == pytest.approx(2 / np.sqrt(6))


def test_recent_popularity_forgets_old_likes():
    history = small_history([(0, 0), (1, 0), (2, 0), (0, 1)], 4, 3)
    everything, recent = Popularity(), Popularity(days=1)
    everything.fit(history)
    recent.fit(history)
    assert everything.retrieve(np.array([3]), 1).items[0, 0] == 0
    assert recent.retrieve(np.array([3]), 1).items[0, 0] == 1


def test_als_places_an_unrated_item_near_items_of_its_genre(snapshots):
    history = snapshots.val.history
    model = ALS(factors=16)
    model.fit(history)
    rated = np.asarray(history.liked.sum(axis=0)).ravel() > 0
    new = np.flatnonzero(~rated)
    assert len(new)
    vectors = model.item_vectors / np.linalg.norm(model.item_vectors, axis=1, keepdims=True)
    for item in new:
        same = history.catalogue.genre_unit @ history.catalogue.genre_unit[item]
        near = (vectors @ vectors[item])[rated]
        assert near[same[rated] > 0.9].mean() > near[same[rated] == 0].mean()


def test_hnsw_finds_nearly_everything_the_exact_index_finds():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(2000, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    exact, hnsw = (create("index", StageSpec(impl=name)) for name in ("exact", "hnsw"))
    exact.build(vectors)
    hnsw.build(vectors)
    queries = vectors[:100]
    truth, found = exact.search(queries, 50).items, hnsw.search(queries, 50).items
    shared = [len(np.intersect1d(a, b)) / 50 for a, b in zip(truth, found, strict=True)]
    assert np.mean(shared) > 0.95
