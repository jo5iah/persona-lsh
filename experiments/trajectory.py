"""A reply's hidden state over time, from the one forward pass that already reads it.

persona-lsh hashes one vector per reply: the mean hidden state over all of its tokens. That says nothing about
when a persona shows. This module cuts the same pass into points along the reply, for a few layers:

- `prompt`: the last prompt token, before any reply token exists (time zero; PLAN 3a's prompt-only control);
- `cum k`: the mean over the reply's first k tokens, k = 1, 2, 4, ... up to the token budget. What a monitor that
  emits a digest after k tokens would hash;
- `win a-b`: the mean over tokens a to b alone, in windows of `window` tokens. What a monitor that emits a digest
  every `window` tokens would hash, and where in the reply a change sits.

A point the reply doesn't reach is NaN: `cum k` when the reply has fewer than k tokens, a window that starts
past its end. The last window a reply reaches may be shorter than `window`.

Used by `persona-lsh.ipynb` and `hexaco-lsh.ipynb` (`hidden_means`) and by `nxdirection.py` (`reply_states`).
"""
from __future__ import annotations

import torch

DEPTHS = (1 / 3, 1 / 2, 20 / 28)   # the layers kept, as a share of depth; 20/28 is persona-lsh's default layer


def layers_at(n_layers: int, depths=DEPTHS) -> list[int]:
    """Indices into `hidden_states` (0 = embeddings, n_layers = last layer) at these shares of depth."""
    return sorted({min(n_layers, max(1, round(n_layers * f))) for f in depths})


def points(max_new_tokens: int, window: int = 32) -> list[tuple]:
    """The points of a trajectory for replies of up to `max_new_tokens`: ("prompt",), ("cum", k), ("win", a, b)
    with a, b token offsets into the reply (b exclusive)."""
    if max_new_tokens < 1 or window < 1:
        raise ValueError(f"max_new_tokens and window must be at least 1, got {max_new_tokens} and {window}")
    cum, k = [], 1
    while k <= max_new_tokens:
        cum.append(("cum", k))
        k *= 2
    wins = [("win", a, min(a + window, max_new_tokens)) for a in range(0, max_new_tokens, window)]
    return [("prompt",)] + cum + wins


def label(point: tuple) -> str:
    return {"prompt": "prompt", "cum": "cum {}", "win": "win {}-{}"}[point[0]].format(*point[1:])


def spec(n_layers: int, max_new_tokens: int, window: int = 32, depths=DEPTHS) -> dict:
    """What to keep for one run: {"layers", "points", "labels", "window"}. JSON-safe once points are lists."""
    pts = points(max_new_tokens, window)
    return {"layers": layers_at(n_layers, depths), "points": [list(p) for p in pts],
            "labels": [label(p) for p in pts], "window": window}


def trajectory(hidden_states, n_prompt: int, n_reply: int, spec: dict) -> torch.Tensor:
    """[points, layers, hidden] float32 on the CPU for one sequence of `n_prompt + n_reply` tokens.

    `hidden_states` is the model's tuple of [1, T, D] tensors (or anything indexable the same way)."""
    out = []
    for l in spec["layers"]:
        h = hidden_states[l][0]
        prompt = h[n_prompt - 1].float().cpu()
        csum = h[n_prompt:n_prompt + n_reply].float().cumsum(0).cpu()   # [n_reply, D]
        rows, nan = [], torch.full_like(prompt, float("nan"))
        for p in spec["points"]:
            if p[0] == "prompt":
                rows.append(prompt)
            elif p[0] == "cum":
                rows.append(csum[p[1] - 1] / p[1] if p[1] <= n_reply else nan)
            else:
                a, b = p[1], min(p[2], n_reply)
                rows.append((csum[b - 1] - (csum[a - 1] if a else 0)) / (b - a) if a < n_reply else nan)
        out.append(torch.stack(rows))
    return torch.stack(out, dim=1)
