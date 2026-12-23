import json

import pytest
from typer.testing import CliRunner

from recsys.cli import app

run = CliRunner().invoke


def test_eval_writes_both_reports(tmp_path):
    out = tmp_path / "report"
    result = run(app, ["eval", "-c", "configs/smoke.yaml", "--out", str(out)])
    assert result.exit_code == 0, result.output
    metrics = json.loads((out / "metrics.json").read_text())
    text = (out / "results.md").read_text()
    for name, row in metrics["systems"].items():
        assert f"| {name} | {row['ndcg@10']:.3f} (" in text
    assert "pool + ranker + mmr" in result.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["eval", "-c", "configs/smoke.yaml", "-o", "ranker.impl=oracle"], "choose from"),
        (
            ["eval", "-c", "configs/smoke.yaml", "-o", "reranker.params.relevance=7"],
            "between 0 and 1",
        ),
        (["eval", "-c", "configs/none.yaml"], "configs/none.yaml"),
        (["eval", "-o", "source.params.path=missing.zip"], "make data"),
        (["data", "--from", "README.md", "--out", "OUT"], "checksum mismatch"),
    ],
)
def test_mistakes_are_one_line_without_a_traceback(tmp_path, args, message):
    args = [str(tmp_path / "x.zip") if a == "OUT" else a for a in args]
    result = run(app, args)
    assert result.exit_code == 2
    assert message in result.output
    assert "Traceback" not in result.output


def test_train_recommend_and_roll_back(tmp_path):
    models = str(tmp_path / "models")
    args = ["train", "-c", "configs/smoke.yaml", "-o", f"models_dir={models}", "--moment"]
    for moment in ("test", "now"):
        result = run(app, [*args, moment])
        assert result.exit_code == 0, result.output
    assert "v0002 is current" in result.output

    listed = run(app, ["recommend", "1", "--k", "3", "--models-dir", models]).output
    assert "user 1, personal, model v0002" in listed
    assert len(listed.splitlines()) == 4
    new = ["recommend", "9999", "--genre", "Horror", "--models-dir", models]
    assert "popular_in_genres" in run(app, new).output

    assert run(app, ["activate", "v0001", "--models-dir", models]).exit_code == 0
    assert "model v0001" in run(app, ["recommend", "1", "--models-dir", models]).output
