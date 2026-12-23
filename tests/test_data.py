import numpy as np
import pytest

from recsys.config import Split
from recsys.core.types import History, Interactions
from recsys.data.movielens import DataError, MovieLens, fetch, parse
from recsys.data.split import make_snapshots
from recsys.data.synthetic import Synthetic

MOVIES = (
    "10::Toy Story (1995)::Animation|Comedy\n"
    "7::Léon (1994)::Crime\n"
    "20::Seven Up: The Series (1964)::Documentary\n"
).encode("latin-1")
RATINGS = b"5::7::5::300\n2::10::3::100\n5::10::4::200\n"


def test_movielens_files_become_time_ordered_rows():
    data = parse(MOVIES, RATINGS)
    assert data.catalogue.titles[1] == "Léon (1994)"
    assert data.catalogue.years.tolist() == [1995, 1994, 1964]
    assert data.catalogue.genre_names == ["Animation", "Comedy", "Crime", "Documentary"]
    events = data.interactions
    assert events.time.tolist() == [100, 200, 300]
    assert data.user_ids[events.user].tolist() == [2, 5, 5]
    assert data.catalogue.ids[events.item].tolist() == [10, 10, 7]


def test_a_file_with_the_wrong_checksum_is_refused(tmp_path):
    fake = tmp_path / "ml-1m.zip"
    fake.write_bytes(b"not the dataset")
    out = tmp_path / "raw" / "ml-1m.zip"
    with pytest.raises(DataError, match="checksum mismatch"):
        fetch(out, local=fake)
    assert list(out.parent.iterdir()) == []


def test_a_missing_dataset_names_the_command_that_fixes_it(tmp_path):
    with pytest.raises(DataError, match="make data"):
        MovieLens(str(tmp_path / "none.zip")).load()


def test_history_refuses_events_from_its_own_future(dataset):
    events = dataset.interactions
    with pytest.raises(ValueError, match="after its as_of"):
        History(events, dataset.catalogue, len(dataset.user_ids), as_of=int(events.time[-1]))


def test_interactions_must_be_in_time_order():
    with pytest.raises(ValueError, match="sorted by time"):
        Interactions(np.array([0, 1]), np.array([0, 1]), np.array([5, 5]), np.array([2, 1]))


def test_no_snapshot_knows_its_own_future(snapshots):
    for snap in [*snapshots.ranker, snapshots.val, snapshots.test]:
        assert snap.history.events.time.max() < snap.history.as_of <= snap.future.time.min()


def test_ranker_labels_end_before_validation_and_validation_before_test(snapshots):
    assert snapshots.ranker[-1].future.time.max() < snapshots.val.history.as_of
    assert snapshots.val.future.time.max() < snapshots.test.history.as_of


def test_events_with_one_timestamp_stay_on_one_side(dataset):
    events = dataset.interactions
    rounded = Interactions(events.user, events.item, events.rating, events.time // 10**6)
    coarse = type(dataset)(dataset.user_ids, dataset.catalogue, rounded)
    test = make_snapshots(coarse, Split(), 4).test
    assert not set(test.history.events.time) & set(test.future.time)


def test_targets_hold_only_liked_items_of_the_window(snapshots):
    test = snapshots.test
    user, items = next(iter(test.targets().items()))
    rows = (test.future.user == user) & (test.future.rating >= 4)
    assert items.tolist() == sorted(set(test.future.item[rows].tolist()))


def test_synthetic_data_is_reproducible_skewed_and_has_newcomers(dataset, snapshots):
    again = Synthetic().load().interactions
    assert np.array_equal(again.item, dataset.interactions.item)
    counts = np.sort(np.bincount(dataset.interactions.item))[::-1]
    assert counts[:20].sum() > 3 * counts[100:120].sum()
    test = snapshots.test
    assert set(test.future.user) - set(test.history.events.user)
    assert set(test.future.item) - set(test.history.events.item)
