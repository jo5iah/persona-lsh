"""The control library's data: instruction pairs with no trait in them, in persona-lsh's trait-data format."""
import json
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
CONTROLS = ["formal", "verbose", "structured", "technical", "concrete", "impersonal"]


def load(split, control):
    return json.loads((EXPERIMENTS / f"control_data_{split}" / f"{control}.json").read_text())


@pytest.mark.parametrize("control", CONTROLS)
def test_control_data_matches_persona_lsh_format(control):
    extract, evaluate = load("extract", control), load("eval", control)
    for data in (extract, evaluate):
        assert len(data["instruction"]) == 5
        assert all(set(pair) == {"pos", "neg"} and pair["pos"] != pair["neg"] for pair in data["instruction"])
        assert len(data["questions"]) == len(set(data["questions"])) == len(data["basis"]) == 20
        assert "{question}" in data["eval_prompt"] and "{answer}" in data["eval_prompt"]
    assert extract["instruction"] == evaluate["instruction"]
    assert extract["eval_prompt"] == evaluate["eval_prompt"]
    assert not set(extract["questions"]) & set(evaluate["questions"])


def test_no_question_is_shared_between_controls():
    questions = [q for c in CONTROLS for s in ("extract", "eval") for q in load(s, c)["questions"]]
    assert len(questions) == len(set(questions)) == 240
    assert sorted(p.stem for p in (EXPERIMENTS / "control_data_extract").glob("*.json")) == sorted(CONTROLS)
