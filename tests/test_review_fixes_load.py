"""Regression tests for review findings in hibayes.load."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from hibayes.load import DataLoaderConfig, ExtractorConfig, extractor
from hibayes.load.load import _apply_extractors
from hibayes.registry import registry_info
from hibayes.registry.registry import REGISTRY_PARAMS


@extractor
def review_fix_typed_extractor(type: str = "x", info: str = "y"):
    def extract(sample, eval_log):
        return {"type": type, "info": info}

    return extract


def test_extractor_arguments_called_type_and_info():
    built = review_fix_typed_extractor(type="a", info="b")
    assert getattr(built, REGISTRY_PARAMS) == {"type": "a", "info": "b"}
    assert built(None, None) == {"type": "a", "info": "b"}


@pytest.mark.parametrize(
    "enabled",
    [[{"base_extractor": None}], {"base_extractor": None}],
    ids=["list", "mapping"],
)
def test_extractor_without_kwargs(enabled):
    config = DataLoaderConfig.from_dict(
        {"paths": {"files_to_process": ["x.eval"]}, "extractors": {"enabled": enabled}}
    )
    assert [registry_info(e).name for e in config.enabled_extractors] == [
        "base_extractor"
    ]

    config = ExtractorConfig.from_dict({"extractors": enabled})
    assert [registry_info(e).name for e in config.enabled_extractors] == [
        "base_extractor"
    ]


def test_rows_with_failed_extraction_are_reported(caplog):
    df = pd.DataFrame(
        {
            "log": ["good.eval", "good.eval", "good.eval", "bad.eval"],
            "id": ["s1", "s2", "gone", "s1"],
            "epoch": [1, 1, 1, 1],
            "model": ["provider/m"] * 4,
        }
    )
    good_log = SimpleNamespace(
        samples=[SimpleNamespace(id="s1", epoch=1), SimpleNamespace(id="s2", epoch=1)]
    )

    def read(path):
        if path == "bad.eval":
            raise OSError("unreadable")
        return good_log

    def extract(sample, eval_log):
        if sample.id == "s2":
            raise ValueError("bad sample")
        return {"model": "m", "score": 1.0}

    with (
        patch("hibayes.load.load.read_eval_log", side_effect=read),
        caplog.at_level(logging.WARNING),
    ):
        result = _apply_extractors(df, [extract])

    # every row is kept; only the first has extractor output
    assert len(result) == 4
    assert result["score"].notna().tolist() == [True, False, False, False]
    assert "3 of 4 samples have missing extractor output" in caplog.text


def test_no_report_when_every_extraction_succeeds(caplog):
    df = pd.DataFrame({"log": ["good.eval"], "id": ["s1"], "epoch": [1]})
    good_log = SimpleNamespace(samples=[SimpleNamespace(id="s1", epoch=1)])
    with (
        patch("hibayes.load.load.read_eval_log", return_value=good_log),
        caplog.at_level(logging.WARNING),
    ):
        result = _apply_extractors(df, [lambda sample, eval_log: {"score": 1.0}])

    assert result["score"].tolist() == [1.0]
    assert "missing extractor output" not in caplog.text
