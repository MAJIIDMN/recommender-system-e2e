import numpy as np
import pytest

from recsys.core.registry import StageSpec, create
from recsys.core.types import NO_ITEM, History, Interactions
from recsys.ranking.features import FeatureBuilder, feature_names
from recsys.retrieval.pool import CandidatePool

SOURCES = [StageSpec(impl="popularity"), StageSpec(impl="item_cf")]


@pytest.fixture(scope="module")
def pooled(snapshots):
    history = snapshots.val.history
    pool = CandidatePool(SOURCES, per_source=20)
    pool.fit(history)
    users = np.flatnonzero(history.warm)[:40]
    return history, pool, users, pool.retrieve(users)


def test_the_pool_is_the_union_of_its_sources(pooled):
    _, pool, users, found = pooled
    alone = [r.retrieve(users, 20).items for r in pool.retrievers]
    for row in range(len(users)):
        items = found.items[row][found.items[row] != NO_ITEM]
        assert len(set(items)) == len(items)
        assert set(items) == (set(alone[0][row]) | set(alone[1][row])) - {NO_ITEM}


def test_items_found_by_both_sources_lead_the_pool(pooled):
    _, _, _, found = pooled
    both = (found.reciprocal_ranks > 0).all(axis=2)
    assert both[:, 0].mean() > 0.9
    assert np.all(found.fused[:, 1:] <= found.fused[:, :-1])


def test_features_line_up_with_their_names(pooled):
    history, pool, users, found = pooled
    x, groups = FeatureBuilder(history).build(users, found)
    names = feature_names(pool.names)
    assert x.shape == (groups.sum(), len(names))
    assert np.isfinite(x).all()
    items = found.items[found.items != NO_ITEM]
    liked = np.bincount(history.positives.item, minlength=len(history.catalogue))
    order = x[:, names.index("item_like_share")]
    assert np.array_equal(np.argsort(order, kind="stable"), np.argsort(liked[items], kind="stable"))


def test_genre_match_is_one_for_a_user_with_a_single_taste(dataset):
    catalogue = dataset.catalogue
    item = 0
    events = Interactions(np.array([0]), np.array([item]), np.array([5.0]), np.array([10]))
    history = History(events, catalogue, 2, as_of=100)
    pool = CandidatePool([StageSpec(impl="popularity")], per_source=199)
    pool.fit(history)
    found = pool.retrieve(np.array([0]))
    x, _ = FeatureBuilder(history).build(np.array([0]), found)
    match = x[:, feature_names(pool.names).index("genre_match")]
    twins = (catalogue.genres[found.items[0]] == catalogue.genres[item]).all(axis=1)
    assert match[twins] == pytest.approx(1)
    assert match[~twins].max() < 0.99


def test_later_events_do_not_change_features(snapshots):
    """The leakage test: the same moment, seen from a dataset that goes on, gives the same rows."""
    early = snapshots.ranker[0].history
    later_events = snapshots.test.history.events
    assert len(later_events) > len(early.events)
    rebuilt = History(
        later_events.between(-np.inf, early.as_of), early.catalogue, early.n_users, early.as_of
    )
    users = np.flatnonzero(early.warm)[:20]
    rows = []
    for history in (early, rebuilt):
        pool = CandidatePool(SOURCES, per_source=20)
        pool.fit(history)
        rows.append(FeatureBuilder(history).build(users, pool.retrieve(users))[0])
    assert np.array_equal(*rows)
    with pytest.raises(ValueError, match="after its as_of"):
        History(later_events, early.catalogue, early.n_users, early.as_of)


def ranking_problem(seed, users=60, per_user=30):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(users * per_user, 4))
    y = (x[:, 2] + rng.normal(0, 0.3, len(x)) > 1).astype(int)
    return x, y, np.full(users, per_user)


def test_lambdarank_learns_the_useful_feature_and_survives_saving():
    ranker = create("ranker", StageSpec(impl="lambdarank", params={"trees": 30, "min_leaf": 20}))
    ranker.fit(*ranking_problem(0))
    x, y, _ = ranking_problem(1)
    scores = ranker.score(x)
    assert scores[y == 1].mean() > scores[y == 0].mean() + 1
    assert ranker.importance().argmax() == 2
    twin = create("ranker", StageSpec(impl="lambdarank"))
    twin.loads(ranker.dumps())
    assert np.allclose(twin.score(x), scores)


def test_retrieval_order_keeps_the_fused_order(pooled):
    history, _, users, found = pooled
    x, _ = FeatureBuilder(history).build(users, found)
    scores = create("ranker", StageSpec(impl="retrieval_order")).score(x)
    assert np.array_equal(scores, found.fused[found.items != NO_ITEM])
