import numpy as np
import pytest

from recsys.core.types import NO_ITEM, Catalogue
from recsys.evaluation import metrics

LIST = np.array([[4, 7, 1, 9]])


def test_values_worked_out_by_hand():
    # Hits at ranks 2 and 4; the third target was never listed.
    targets = [np.array([7, 9, 50])]
    assert metrics.recall(LIST, targets, 4) == pytest.approx([2 / 3])
    assert metrics.recall(LIST, targets, 3) == pytest.approx([1 / 3])
    # DCG = 0.63093 + 0.43068; ideal = 1 + 0.63093 + 0.5
    assert metrics.ndcg(LIST, targets, 4) == pytest.approx([1.06161 / 2.13093], abs=1e-4)
    # Precision 1/2 at rank 2 and 2/4 at rank 4, over three targets.
    assert metrics.average_precision(LIST, targets, 4) == pytest.approx([1 / 3])
    assert metrics.hit_rate(LIST, targets, 1) == pytest.approx([0])
    assert metrics.hit_rate(LIST, targets, 2) == pytest.approx([1])


def test_a_perfect_list_scores_one_even_with_more_targets_than_slots():
    targets = [np.array([1, 4, 7, 9, 11, 12])]
    assert metrics.ndcg(LIST, targets, 4) == pytest.approx([1])
    assert metrics.average_precision(LIST, targets, 4) == pytest.approx([1])


def test_a_short_list_is_not_rewarded():
    short = np.array([[4, NO_ITEM, NO_ITEM, NO_ITEM]])
    targets = [np.array([4, 7])]
    assert metrics.ndcg(short, targets, 4)[0] < 1
    assert metrics.recall(short, targets, 4) == pytest.approx([0.5])


def test_users_without_targets_are_an_error_not_a_zero():
    with pytest.raises(ValueError, match="at least one target"):
        metrics.recall(LIST, [np.array([], dtype=int)], 4)


@pytest.fixture
def catalogue():
    genres = np.array([[1, 0], [1, 0], [0, 1], [1, 1]], dtype=bool)
    return Catalogue(np.arange(4), list("abcd"), np.full(4, 2000), genres, ["x", "y"])


def test_diversity_is_zero_for_one_genre_and_one_for_disjoint_genres(catalogue):
    lists = np.array([[0, 1], [0, 2], [0, 3]])
    expected = [0, 1, 1 - 1 / np.sqrt(2)]
    assert metrics.intra_list_diversity(lists, catalogue) == pytest.approx(expected, abs=1e-6)


def test_coverage_counts_distinct_items(catalogue):
    assert metrics.coverage(np.array([[0, 1], [1, NO_ITEM]]), catalogue) == 0.5


def test_novelty_is_higher_for_rarely_liked_items():
    liked_by = np.array([7, 0])
    # 7 users: (7+1)/(7+1) -> 0 bits, (0+1)/(7+1) -> 3 bits
    assert metrics.novelty(np.array([[0, 0], [1, 1]]), liked_by, 7) == pytest.approx([0, 3])


def test_bootstrap_interval_surrounds_the_mean_and_narrows_with_users():
    values = np.random.default_rng(1).normal(0.3, 0.1, 400)
    low, high = metrics.bootstrap_interval(values)
    assert low < values.mean() < high
    few = metrics.bootstrap_interval(values[:40])
    assert high - low < few[1] - few[0]
