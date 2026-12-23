import pytest
from pydantic import ValidationError

from recsys.config import Split, load_settings
from recsys.core.registry import StageSpec, create

YAML = """
name: demo
source: {impl: synthetic}
retrieval: {sources: [{impl: popularity}]}
"""


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "demo.yaml"
    file.write_text(YAML)
    return file


def test_overrides_replace_nested_values(path):
    settings = load_settings(path, ["retrieval.per_source=50", "source.params.users=20"])
    assert settings.retrieval.per_source == 50
    assert settings.source.params == {"users": 20}


@pytest.mark.parametrize("override", ["retrieval.per_sorce=50", "threads=0"])
def test_typos_and_bad_values_are_rejected(path, override):
    with pytest.raises(ValidationError):
        load_settings(path, [override])


def test_an_override_without_a_value_is_rejected(path):
    with pytest.raises(ValueError, match="key.path=value"):
        load_settings(path, ["threads"])


def test_windows_must_leave_training_data():
    with pytest.raises(ValidationError, match="leave no events"):
        Split(ranker_windows=8)


def test_an_unknown_implementation_lists_the_known_ones():
    with pytest.raises(ValueError, match="choose from .*synthetic"):
        create("source", StageSpec(impl="netflix"))


def test_a_wrong_parameter_names_the_stage():
    with pytest.raises(ValueError, match="source 'synthetic'"):
        create("source", StageSpec(impl="synthetic", params={"userz": 3}))
