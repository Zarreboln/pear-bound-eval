"""Evict old reasoning: keep the reasoning of the last k rounds only, optionally with a one-line progress note per round.

    CTX_K        rounds whose reasoning is kept, the most recent ones; -1 keeps all
    CTX_SUMMARY  1: the system prompt asks for a "Progress:" line after the thinking, kept when the reasoning goes
Used by context_loop.py's rebuild. Pages: experiments/k_and_summary.md, experiments/test_set.md.
"""

SUMMARY_RULE = """

## PROGRESS NOTE

Your reasoning from earlier turns is removed from your context; your actions and these notes remain. After your \
thinking and before the json block, write one line that starts with "Progress:" and says in one sentence what the \
last action achieved and what remains to be done."""


def keeps_reasoning(i: int, n: int, k: int) -> bool:
    """Whether round i of n keeps its reasoning under CTX_K=k."""
    return k < 0 or i >= n - k


def with_summary_rule(system_prompt: str) -> str:
    return system_prompt + SUMMARY_RULE
