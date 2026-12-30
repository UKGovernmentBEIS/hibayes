"""The load stage turns Inspect eval logs into the right table.

Logs with known answers are written to disk with Inspect's own writer, then
read back through ``get_sample_df`` as ``hibayes-load`` does. Everything
downstream trusts this table, so it is checked answer by answer.
"""

from __future__ import annotations

import pandas as pd
import pytest
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.scorer import value_to_float

from hibayes.analysis_state import AnalysisState
from hibayes.process import drop_rows_with_missing_features, groupby

from .recovery_utils import load_logs, write_log

# (sample id, epoch, score as Inspect records it)
GPT = [
    ("q1", 1, "C"),
    ("q1", 2, "I"),
    ("q2", 1, "C"),
    ("q2", 2, "C"),
    ("q3", 1, "I"),
    ("q3", 2, "I"),
]
CLAUDE = [
    ("q1", 1, "I"),
    ("q1", 2, "I"),
    ("q2", 1, 1),
    ("q2", 2, 0.5),
    ("q3", 1, "C"),
    ("q3", 2, 0),
]
# The same sample ids in another benchmark, answered by one model.
GPT_OTHER_BENCHMARK = [("q1", 1, "I"), ("q2", 1, "I"), ("q3", 1, "C")]

AS_NUMBER = {"C": 1.0, "I": 0.0}
DIFFICULTY = {"q1": "easy", "q2": "hard", "q3": "hard"}


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("logs")
    metadata = {
        sample: {"challenge": {"difficulty": d}} for sample, d in DIFFICULTY.items()
    }
    written = [
        (folder / "gpt.eval", "openai/gpt-x", "arc", GPT),
        (folder / "claude.eval", "anthropic/claude-y", "arc", CLAUDE),
        (folder / "gpt-squad.eval", "openai/gpt-x", "squad", GPT_OTHER_BENCHMARK),
    ]
    for path, model, dataset, answers in written:
        write_log(path, model, dataset, answers, metadata=metadata)
    return written


def expected_rows(logs) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": model.split("/")[-1],
                "model_raw": model,
                "dataset": dataset,
                "task": sample,
                "epoch": epoch,
                "score": float(AS_NUMBER.get(score, score)),
            }
            for _, model, dataset, answers in logs
            for sample, epoch, score in answers
        ]
    )


def in_order(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "dataset", "task", "epoch"]
    return table.sort_values(keys).reset_index(drop=True)


@pytest.fixture(scope="module")
def loaded(logs) -> pd.DataFrame:
    return load_logs([path for path, *_ in logs])


def test_every_answer_is_loaded_once_with_its_own_score(logs, loaded):
    expected = expected_rows(logs)
    columns = list(expected.columns)
    pd.testing.assert_frame_equal(
        in_order(loaded[columns]), in_order(expected), check_dtype=False
    )


def test_unscored_epochs_keep_their_metadata(tmp_path, caplog):
    path = tmp_path / "partial.eval"
    write_log(
        path, "provider/m", "arc", [("q1", 1, "I"), ("q1", 2, "C"), ("q1", 3, "C")]
    )
    log = read_eval_log(str(path))
    assert log.samples
    log.samples[1].scores = {}
    log.samples[2].scores = None
    write_eval_log(log, str(path))

    rows = load_logs(
        [path],
        extractors=[
            "base_extractor",
            {"score_normalizer": {"score_field": "normalised"}},
        ],
    ).sort_values("epoch")
    assert "missing extractor output" not in caplog.text
    assert "2 of 3 samples have no score" in caplog.text
    assert rows["epoch"].tolist() == [1, 2, 3]
    assert rows["task"].tolist() == ["q1"] * 3
    assert rows["model"].tolist() == ["m"] * 3
    for column in ["score", "normalised"]:
        assert rows[column].iloc[0] == 0.0
        assert rows[column].isna().tolist() == [False, True, True]


def test_text_scores_count_as_in_inspects_accuracy(tmp_path):
    recorded = ["C", "C", "C", "I", "N", "yes", "True", "no", "false", "1", "0"]
    path = tmp_path / "text.eval"
    write_log(
        path, "provider/m", "arc", [(f"q{i}", 1, s) for i, s in enumerate(recorded)]
    )

    rows = load_logs(
        [path],
        extractors=[
            "base_extractor",
            {"score_normalizer": {"score_field": "normalised"}},
            {
                "score_normalizer": {
                    "score_field": "answered",
                    "custom_mapping": {"N": float("nan")},
                }
            },
        ],
    )
    inspect_reads = value_to_float()
    by_inspect = {f"q{i}": inspect_reads(s) for i, s in enumerate(recorded)}
    expected = rows["task"].map(by_inspect).tolist()
    assert rows["score"].tolist() == expected
    assert rows["normalised"].tolist() == expected
    assert rows["answered"].isna().sum() == 1

    # the default filter drops a row whose score could not be read
    state = AnalysisState(data=rows)
    state = drop_rows_with_missing_features(feature_names=["model", "task", "score"])(
        state
    )
    counts = groupby(groupby_columns=["model"])(state).processed_data
    assert counts[["n_correct", "n_total"]].values.tolist() == [[6, 11]]


def test_each_row_names_the_log_it_came_from(logs, loaded):
    for path, model, dataset, answers in logs:
        rows = loaded[loaded["log_path"].astype(str).str.endswith(path.name)]
        assert len(rows) == len(answers)
        assert set(rows["model_raw"]) == {model}
        assert set(rows["dataset"]) == {dataset}


def test_a_log_listed_twice_is_loaded_once(logs, loaded):
    paths = [path for path, *_ in logs]
    again = load_logs(paths + paths[:1])
    assert len(again) == len(loaded)


def test_a_manifest_file_lists_the_logs(logs, loaded, tmp_path):
    manifest = tmp_path / "logs.txt"
    manifest.write_text("\n".join(str(path) for path, *_ in logs) + "\n\n")
    assert len(load_logs([manifest])) == len(loaded)


def test_sample_metadata_reaches_the_right_rows(logs):
    table = load_logs(
        [path for path, *_ in logs],
        extractors=[
            "base_extractor",
            {
                "metadata_field_extractor": {
                    "field_path": "challenge.difficulty",
                    "rename_to": "difficulty",
                }
            },
        ],
    )
    assert len(table) == len(expected_rows(logs))
    assert (table["difficulty"] == table["task"].map(DIFFICULTY)).all()


def test_counts_after_grouping_match_the_logs(logs, loaded):
    """Load then group: successes and trials per model and benchmark."""
    # groupby counts successes, so it refuses part marks: leave that one out.
    whole = lambda table: table[table["score"].isin([0.0, 1.0])]  # noqa: E731
    state = AnalysisState(data=whole(loaded))
    state = groupby(groupby_columns=["model", "dataset"])(state)
    counts = state.processed_data.set_index(["model", "dataset"])
    expected = (
        whole(expected_rows(logs))
        .groupby(["model", "dataset"])["score"]
        .agg(["sum", "count"])
    )
    for key, row in expected.iterrows():
        assert counts.loc[key, "n_correct"] == row["sum"]
        assert counts.loc[key, "n_total"] == row["count"]
    assert len(counts) == len(expected)
