import numpy as np
import pytest

from recsys.core.types import NO_ITEM
from recsys.evaluation.metrics import ndcg
from recsys.newcomers import Newcomers, UnknownGenre
from recsys.recommender import training_rows


def test_the_full_pipeline_beats_a_random_order_of_its_own_pool(recommender, snapshots):
    targets = snapshots.test.targets()
    users = np.array([u for u in targets if recommender.history.warm[u]])
    truth = [targets[u] for u in users]
    ranked = recommender.rank(users).items
    rng = np.random.default_rng(0)
    shuffled = np.array([rng.permutation(row[row != NO_ITEM])[:10] for row in ranked])
    assert ndcg(ranked, truth, 10).mean() > 1.3 * ndcg(shuffled, truth, 10).mean()


def test_one_user_gets_the_same_list_alone_and_in_a_batch(recommender):
    users = np.flatnonzero(recommender.history.warm)[:30]
    together = recommender.rerank(recommender.rank(users), 10)
    for user, row in zip(users, together, strict=True):
        alone = recommender.recommend(int(user), 10)
        assert alone.strategy == "personal"
        assert alone.items.tolist() == row[row != NO_ITEM].tolist()


def test_a_user_never_gets_something_already_rated(recommender):
    for user in range(recommender.history.n_users):
        items = recommender.recommend(user, 10).items
        assert not set(items) & set(recommender.history.seen[user].indices)
        assert len(set(items)) == len(items) == 10


def test_a_newcomer_gets_popular_items_in_the_genres_they_name(recommender):
    catalogue = recommender.history.catalogue
    unknown = recommender.recommend(None, 5)
    assert unknown.strategy == "popular"
    named = recommender.recommend(None, 5, ["horror", "Sci-Fi"])
    assert named.strategy == "popular_in_genres"
    columns = [catalogue.genre_names.index(g) for g in ("Horror", "Sci-Fi")]
    assert catalogue.genres[named.items][:, columns].any(axis=1).all()


def test_a_user_who_only_disliked_things_is_treated_as_new(recommender):
    history = recommender.history
    rated = np.diff(history.seen.indptr) > 0
    for user in np.flatnonzero(rated & ~history.warm):
        assert recommender.recommend(int(user), 5).strategy == "popular"


def test_an_unknown_genre_lists_the_known_ones(recommender):
    with pytest.raises(UnknownGenre, match="Comedy"):
        Newcomers(recommender.history).recommend(5, ["Polka"])


def test_training_labels_mark_exactly_the_pooled_items_the_user_went_on_to_like(
    recommender, snapshots, settings
):
    from recsys.recommender import new_pool

    window = snapshots.val
    pool = new_pool(settings)
    pool.fit(window.history)
    features, labels, groups = training_rows(pool, window)
    assert len(features) == len(labels) == groups.sum()
    targets = window.targets()
    expected = 0
    for user in targets:
        if window.history.warm[user]:
            expected += np.isin(pool.retrieve(np.array([user])).items, targets[user]).sum()
    assert labels.sum() == expected
