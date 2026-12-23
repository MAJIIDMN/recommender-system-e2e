import numpy as np
import pytest

from recsys.config import Split
from recsys.core.registry import StageSpec
from recsys.data.split import make_snapshots
from recsys.data.synthetic import Synthetic
from recsys.evaluation.cold_start import hide_items, new_items, new_users
from recsys.evaluation.runner import evaluate, label_all
from recsys.retrieval.two_tower import TwoTower


@pytest.fixture(scope="module")
def report(settings, dataset):
    return evaluate(settings, dataset, "test")


def test_every_system_is_scored_on_the_same_warm_users(report, snapshots):
    targets = snapshots.test.targets()
    warm = [u for u in targets if snapshots.test.history.warm[u]]
    assert report["data"]["warm_users"] == len(warm)
    assert report["data"]["new_users"] == len(targets) - len(warm) > 0
    assert list(report["systems"]) == [
        *("popularity", "item_cf", "als", "two_tower"),
        *("pool, fused order", "pool + ranker", "pool + ranker + mmr"),
    ]


def test_recall_grows_with_depth_and_ranking_cannot_add_candidates(report):
    for by_depth in report["retrieval"].values():
        assert list(by_depth.values()) == sorted(by_depth.values())
    pool, ranker = (report["retrieval"][n] for n in ("pool, fused order", "pool + ranker"))
    assert pool[500] == pytest.approx(ranker[500])


def test_lower_relevance_buys_diversity(report):
    mmr = [p for p in report["tradeoff"] if p["reranker"] == "mmr"]
    assert mmr[0]["relevance"] == 1
    assert mmr[0]["ndcg@10"] == report["systems"]["pool + ranker"]["ndcg@10"]
    assert mmr[-1]["diversity"] > mmr[0]["diversity"] + 0.05


def test_gains_are_the_difference_of_the_table_rows(report):
    for gain in report["gains"]:
        rows = report["systems"]
        expected = rows[gain["system"]]["ndcg@10"] - rows[gain["over"]]["ndcg@10"]
        assert gain["ndcg@10"] == pytest.approx(expected)
        assert gain["interval"][0] <= gain["ndcg@10"] <= gain["interval"][1]


def test_only_past_windows_can_be_evaluated(settings, dataset):
    with pytest.raises(ValueError, match="val or test"):
        evaluate(settings, dataset, "now")


def test_named_genres_help_users_without_a_past():
    # The shared dataset has too few late sign-ups for a comparison.
    many = Synthetic(users=1000, per_user=30).load()
    result = new_users(make_snapshots(many, Split(), 4).val)
    by_name = result["strategies"]
    assert result["users"] > 10
    plain, named = by_name["popular, 30 days"], by_name["popular, 30 days, named genres"]
    assert named["ndcg@10"] > plain["ndcg@10"]


def test_hidden_items_leave_no_event_behind(snapshots):
    history = snapshots.val.history
    without, hidden = hide_items(history, 0.1, seed=0)
    assert len(hidden) == len(np.unique(history.positives.item)) // 10
    assert not np.isin(without.events.item, hidden).any()
    kept = ~np.isin(history.events.item, hidden)
    assert len(without.events) == kept.sum()


def test_new_items_are_placed_better_than_by_chance(snapshots):
    window = snapshots.val
    without, hidden = hide_items(window.history, 0.2, seed=0)
    model = TwoTower(dim=16, hidden=16, epochs=15, batch=256, rate=0.01)
    model.fit(without)
    result = new_items(window, without, {"two_tower": model}, hidden)
    assert result["likes"] > 50
    assert result["models"]["two_tower"]["percentile"] > 0.55


def test_baselines_with_one_name_stay_apart():
    specs = [StageSpec(impl="als"), StageSpec(impl="als", params={"factors": 8})]
    specs.append(StageSpec(impl="popularity", params={"days": 30}))
    assert label_all(specs) == ["als", "als #2", "popularity (days=30)"]
