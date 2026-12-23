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
