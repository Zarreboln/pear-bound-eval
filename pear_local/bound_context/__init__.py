"""Bound the context: when the rebuilt context passes CTX_CAP tokens, cut it.

    CTX_CAP       tokens (0: no cap)
    CTX_CAP_KEEP  -1 (default): sliding, whole rounds out, oldest first, every round (sliding);
                  otherwise stepped: cut once to at most this many tokens, resuming at an observation, and keep the cut
                  until the context passes CTX_CAP again; 0: from the newest observation alone (reset)
`render(first, from_observation)` is context_loop.py's: the prompt with rounds first.. kept. Research options of the
same cut (what survives it, replaying recorded rounds): bound_context/forgetting/. Pages:
experiments/bounded_context_two_budgets.md, experiments/test_stepped_window.md.
"""
from __future__ import annotations

from collections.abc import Callable

Render = Callable[..., tuple[list[int], list]]


def sliding(render: Render, n: int, cap: int) -> tuple[list[int], list, int]:
    """Whole rounds out, oldest first, until the prompt fits the cap; the last round stays. Returns the prompt, its
    images and the number of rounds evicted."""
    first = 0
    ids, images = render(first)
    while cap and len(ids) > cap and n - first > 1:
        first += 1
        ids, images = render(first)
    return ids, images, first


def stepped(render: Render, n: int, cap_keep: int, cut: int | None,
            cut_now: Callable[[int], bool]) -> tuple[list[int], list, int | None, dict | None]:
    """The last cut while the context fits the cap, else a new one: the earliest observation to resume at whose prompt
    fits cap_keep, the newest one if none does. Returns the prompt, its images, the round the context resumes at, and
    the record of a new cut (None if there was none)."""
    ids, images = render(0) if cut is None else render(cut, True)
    if not cut_now(len(ids)):
        return ids, images, cut, None
    cut = n - 1
    ids, images = render(cut, True)
    while cut > 0:
        earlier = render(cut - 1, True)
        if len(earlier[0]) > cap_keep:
            break
        cut, (ids, images) = cut - 1, earlier
    return ids, images, cut, {"round": n, "context": len(ids), "rounds_kept": n - 1 - cut}
