import numpy as np
import pytest
from fastapi.testclient import TestClient

from recsys import bundle
from recsys.api import create_app
from recsys.bundle import BundleError


@pytest.fixture(scope="module")
def saved(tmp_path_factory, settings, recommender, dataset):
    root = tmp_path_factory.mktemp("models")
    here = settings.model_copy(update={"models_dir": root})
    assert bundle.save(recommender, dataset.user_ids, here) == "v0001"
    return here


@pytest.fixture(scope="module")
def client(saved):
    return TestClient(create_app(bundle.load(saved.models_dir)))


def test_a_loaded_model_recommends_exactly_what_the_trained_one_did(saved, recommender):
    loaded = bundle.load(saved.models_dir).recommender
    users = np.arange(recommender.history.n_users)
    for user in users[:60]:
        before, after = recommender.recommend(int(user), 10), loaded.recommend(int(user), 10)
        assert before.strategy == after.strategy
        assert before.items.tolist() == after.items.tolist()


def test_versions_count_up_and_can_be_rolled_back(tmp_path, settings, recommender, dataset):
    here = settings.model_copy(update={"models_dir": tmp_path})
    for expected in ("v0001", "v0002"):
        assert bundle.save(recommender, dataset.user_ids, here) == expected
        assert bundle.load(tmp_path).version == expected
    bundle.activate(tmp_path, "v0001")
    assert bundle.load(tmp_path).version == "v0001"
    with pytest.raises(BundleError, match="found v0001, v0002"):
        bundle.activate(tmp_path, "../elsewhere")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["CURRENT", "v0001", "v0002"]


def test_a_changed_file_is_refused(tmp_path, settings, recommender, dataset):
    here = settings.model_copy(update={"models_dir": tmp_path})
    bundle.save(recommender, dataset.user_ids, here)
    ranker = tmp_path / "v0001" / "ranker.txt"
    ranker.write_text(ranker.read_text() + " ")
    with pytest.raises(BundleError, match="ranker.txt does not match"):
        bundle.load(tmp_path)


def test_loading_without_a_model_says_what_to_do(tmp_path):
    with pytest.raises(BundleError, match="recsys train"):
        bundle.load(tmp_path)


def test_the_api_returns_what_the_recommender_chose(client, recommender, dataset):
    user = int(np.flatnonzero(recommender.history.warm)[0])
    body = client.get("/recommend", params={"user_id": int(dataset.user_ids[user]), "k": 7}).json()
    expected = dataset.catalogue.ids[recommender.recommend(user, 7).items]
    assert [i["item_id"] for i in body["items"]] == expected.tolist()
    assert (body["strategy"], body["model_version"]) == ("personal", "v0001")


def test_an_unknown_user_gets_the_newcomer_list(client):
    query = {"user_id": 999_999, "k": 3, "genres": ["Horror"]}
    body = client.get("/recommend", params=query).json()
    assert body["strategy"] == "popular_in_genres"
    assert all("Horror" in item["genres"] for item in body["items"])


@pytest.mark.parametrize(
    "query",
    [
        {},
        {"user_id": "abc"},
        {"user_id": -1},
        {"user_id": 2**63},
        {"user_id": 1, "k": 0},
        {"user_id": 1, "k": 101},
        {"user_id": 999_999, "genres": "Polka"},
    ],
)
def test_bad_queries_are_422(client, query):
    assert client.get("/recommend", params=query).status_code == 422


def test_health_names_the_model(client):
    assert client.get("/healthz").json() == {"status": "ok", "model_version": "v0001"}
