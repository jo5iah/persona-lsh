"""experiments/trajectory.py: the points of a reply over time, on made-up hidden states."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.trajectory as tr  # noqa: E402


def test_layers_and_points():
    assert tr.layers_at(28) == [9, 14, 20] and tr.layers_at(32) == [11, 16, 23] and tr.layers_at(2) == [1]
    pts = tr.points(256, 32)
    assert pts[0] == ("prompt",) and ("cum", 1) in pts and ("cum", 256) in pts and ("cum", 512) not in pts
    assert [p for p in pts if p[0] == "win"][0] == ("win", 0, 32) and pts[-1] == ("win", 224, 256)
    assert len(pts) == 1 + 9 + 8
    assert tr.points(100, 32)[-1] == ("win", 96, 100) and ("cum", 64) in tr.points(100, 32)
    assert [tr.label(p) for p in (("prompt",), ("cum", 4), ("win", 32, 64))] == ["prompt", "cum 4", "win 32-64"]
    with pytest.raises(ValueError):
        tr.points(0)


def test_trajectory_values_and_missing_points():
    n_prompt, n_reply, d = 5, 10, 3
    base = torch.arange(n_prompt + n_reply, dtype=torch.float32)[None, :, None].expand(1, -1, d)
    hs = [base * (l + 1) for l in range(4)]           # layer l holds (l + 1) * position
    s = tr.spec(3, 16, window=4)
    assert s["layers"] == [1, 2] and s["labels"][:6] == ["prompt", "cum 1", "cum 2", "cum 4", "cum 8", "cum 16"]
    out = tr.trajectory(hs, n_prompt, n_reply, s)
    assert out.shape == (len(s["points"]), 2, d)
    at = {name: out[i, 0, 0].item() for i, name in enumerate(s["labels"])}   # layer 1: 2 * position
    assert at["prompt"] == 2 * 4                       # the last prompt token
    assert at["cum 1"] == 2 * 5 and at["cum 4"] == 2 * 6.5 and at["cum 8"] == 2 * 8.5
    assert at["win 0-4"] == 2 * 6.5 and at["win 4-8"] == 2 * 10.5
    assert at["win 8-12"] == 2 * 13.5                  # the reply ends at 10: a window of 2 tokens
    assert at["cum 16"] != at["cum 16"] and at["win 12-16"] != at["win 12-16"]   # NaN: the reply doesn't reach them
    assert torch.allclose(out[:, 1], out[:, 0] * 1.5, equal_nan=True)            # layer 2 is 3 * position


def test_empty_reply_keeps_only_the_prompt_point():
    hs = [torch.ones(1, 4, 2)] * 3
    s = tr.spec(2, 4, window=2)
    out = tr.trajectory(hs, 4, 0, s)
    assert torch.isfinite(out[0]).all() and torch.isnan(out[1:]).all()


def test_spec_is_json_safe():
    import json
    s = tr.spec(28, 256)
    assert json.loads(json.dumps(s)) == s
