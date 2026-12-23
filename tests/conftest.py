import pytest

from recsys.config import Split, load_settings
from recsys.data.split import make_snapshots
from recsys.data.synthetic import Synthetic
from recsys.recommender import train


@pytest.fixture(scope="session")
def dataset():
    return Synthetic().load()


@pytest.fixture(scope="session")
def snapshots(dataset):
    return make_snapshots(dataset, Split(ranker_windows=2), positive_rating=4)


@pytest.fixture(scope="session")
def settings():
    return load_settings("configs/smoke.yaml")


@pytest.fixture(scope="session")
def recommender(settings, dataset):
    return train(settings, dataset)
