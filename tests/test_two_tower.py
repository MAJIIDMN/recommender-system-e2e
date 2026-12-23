import numpy as np
import pytest
from scipy import sparse

from recsys.retrieval.two_tower import TwoTower, TwoTowerModel

SMALL = {"dim": 16, "hidden": 16, "epochs": 15, "batch": 256, "rate": 0.01}


@pytest.fixture(scope="module")
def trained(snapshots):
    model = TwoTower(**SMALL)
    model.fit(snapshots.val.history)
    return model


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    model = TwoTowerModel(9, 7, dim=4, hidden=5, temperature=0.3, dtype=np.float64)
    for p in model.params.values():
        p += rng.normal(0, 0.3, p.shape)
    x_user = sparse.csr_matrix(rng.random((6, 9)) * (rng.random((6, 9)) < 0.5))
    x_item = sparse.csr_matrix(rng.random((6, 7)) * (rng.random((6, 7)) < 0.5))
    # Item 2 appears twice, so the masking of accidental hits is covered as well.
    items = np.array([0, 1, 2, 2, 3, 4])
    batch = (x_user, x_item, items, np.log(np.array([0.3, 0.1, 0.2, 0.2, 0.1, 0.1])))
    _, grads = model.loss_and_gradients(*batch)
    step = 1e-6
    for name, param in model.params.items():
        for _ in range(5):
            at = tuple(rng.integers(n) for n in param.shape)
            before = param[at]
            param[at] = before + step
            up, _ = model.loss_and_gradients(*batch)
            param[at] = before - step
            down, _ = model.loss_and_gradients(*batch)
            param[at] = before
            assert grads[name][at] == pytest.approx((up - down) / (2 * step), abs=1e-6), name


def test_training_lowers_the_loss(trained):
    assert trained.losses[-1] < trained.losses[0] - 0.1


def test_the_same_seed_gives_the_same_vectors(snapshots, trained):
    twin = TwoTower(**SMALL)
    twin.fit(snapshots.val.history)
    assert np.allclose(twin.item_vectors, trained.item_vectors, atol=1e-5)


def test_users_get_more_of_the_genres_they_like(snapshots, trained):
    history = snapshots.val.history
    users = np.flatnonzero(history.warm)
    genres = history.catalogue.genre_unit
    taste = history.liked[users] @ genres
    taste /= np.linalg.norm(taste, axis=1, keepdims=True)
    found = trained.retrieve(users, 10).items
    match = np.einsum("ug,ukg->uk", taste, genres[found]).mean()
    assert match > (taste @ genres.T).mean() + 0.1


def test_items_without_likes_are_placed_by_genre(snapshots, trained):
    history = snapshots.val.history
    rated = np.asarray(history.liked.sum(axis=0)).ravel() > 0
    genres = history.catalogue.genre_unit
    vectors = trained.item_vectors[:, :-1]
    gaps = []
    for item in np.flatnonzero(~rated):
        near, same = (vectors @ vectors[item])[rated], (genres @ genres[item])[rated]
        gaps.append(near[same > 0.9].mean() - near[same == 0].mean())
    assert np.mean(gaps) > 0


def test_a_user_vector_depends_only_on_likes_before_as_of(snapshots):
    # The later snapshot contains more events, the earlier one must not change because of them.
    early = snapshots.ranker[0].history
    a, b = TwoTower(**{**SMALL, "epochs": 1}), TwoTower(**{**SMALL, "epochs": 1})
    a.fit(early)
    truncated = type(early)(
        snapshots.test.history.events.between(-np.inf, early.as_of),
        early.catalogue,
        early.n_users,
        early.as_of,
    )
    b.fit(truncated)
    assert np.allclose(a.user_vectors, b.user_vectors, atol=1e-5)
