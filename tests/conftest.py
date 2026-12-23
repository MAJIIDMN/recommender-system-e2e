import pytest

from recsys.config import Split
from recsys.data.split import make_snapshots
from recsys.data.synthetic import Synthetic


@pytest.fixture(scope="session")
def dataset():
    return Synthetic().load()


@pytest.fixture(scope="session")
def snapshots(dataset):
    return make_snapshots(dataset, Split(ranker_windows=2), positive_rating=4)
