import numpy as np
import pytest

from recsys.core.types import Catalogue
from recsys.rerank.diversity import MMR, GenreCap, KeepOrder

# Items 0-3 are action, 4 is comedy, 5 is drama.
GENRES = np.array([[1, 0, 0]] * 4 + [[0, 1, 0], [0, 0, 1]], dtype=bool)
CATALOGUE = Catalogue(np.arange(6), list("abcdef"), np.full(6, 2000), GENRES, ["A", "C", "D"])
ITEMS = np.arange(6)
SCORES = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.0])


def test_full_relevance_keeps_the_rankers_order():
    for reranker in (KeepOrder(), MMR(relevance=1)):
        assert reranker.rerank(ITEMS, SCORES, 4, CATALOGUE).tolist() == [0, 1, 2, 3]


def test_mmr_pulls_up_a_new_genre_but_not_a_poor_match():
    # After item 0: action scores 0.7*0.9 - 0.3 = 0.33, comedy 0.7*0.6 = 0.42, drama 0.
    assert MMR(relevance=0.7).rerank(ITEMS, SCORES, 3, CATALOGUE).tolist() == [0, 4, 1]


def test_mmr_only_looks_inside_its_window():
    assert 4 not in MMR(relevance=0.1, window=4).rerank(ITEMS, SCORES, 4, CATALOGUE)


def test_genre_cap_limits_a_genre_and_then_fills_up_in_order():
    assert GenreCap(limit=2).rerank(ITEMS, SCORES, 4, CATALOGUE).tolist() == [0, 1, 4, 5]
    assert GenreCap(limit=1).rerank(ITEMS, SCORES, 5, CATALOGUE).tolist() == [0, 4, 5, 1, 2]


@pytest.mark.parametrize("reranker", [KeepOrder(), MMR(), GenreCap()])
def test_short_and_empty_lists_are_returned_as_they_are(reranker):
    assert reranker.rerank(ITEMS[:2], SCORES[:2], 5, CATALOGUE).tolist() == [0, 1]
    assert len(reranker.rerank(ITEMS[:0], SCORES[:0], 5, CATALOGUE)) == 0


def test_impossible_settings_are_rejected():
    with pytest.raises(ValueError, match="between 0 and 1"):
        MMR(relevance=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        GenreCap(limit=0)
