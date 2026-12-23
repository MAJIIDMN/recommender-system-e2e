import numpy as np

from recsys import bundle
from recsys.bench import clustered_vectors, compare_indexes, markdown, run


def test_bench_measures_a_real_server(tmp_path, settings, recommender, dataset):
    here = settings.model_copy(update={"models_dir": tmp_path})
    bundle.save(recommender, dataset.user_ids, here)
    result = run(tmp_path, requests=40, synthetic_items=1000)
    assert [r["clients"] for r in result["serving"]] == [1, 4, 16]
    for row in result["serving"]:
        assert row["requests"] == 40
        assert 0 < row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
    assert f"| {result['serving'][0]['p95_ms']} ms " in markdown(result)
    assert result["cpu"] and f"({result['cpu']})" in markdown(result)


def test_exact_search_is_the_reference_and_hnsw_comes_close():
    vectors = clustered_vectors(3000, 16)
    exact, hnsw = compare_indexes(vectors, vectors[:50], 20, [256])
    assert exact["recall"] == 1
    assert 0.9 < hnsw["recall"] <= 1
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
