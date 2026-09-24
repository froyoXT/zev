"""Pre-spend token-budget guards (models page).

Both budgets measure unescaped compact JSON (``separators=(',', ':')``,
``ensure_ascii=False``) at ~4 chars/token. Non-ASCII codepoints count as
one char, so CJK-heavy input is underestimated and errs toward accepted —
upstream still rejects what doesn't fit, pre-inference.
"""

import json
from typing import Any

from . import config
from .errors import INVALID_PARAMS, fail_system_one


def dumps_compact_len(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


class _OverLimit(Exception):
    """Internal: streaming measure exceeded its cap (not a caller error)."""


class _CharCounter:
    """File-like sink for ``json.dump`` that counts chars, not allocates.

    Lets budget guards abort past the cap without building the full compact
    string — a very large state is traversed and counted, never duplicated
    2-3x in memory just to be rejected.
    """

    def __init__(self, cap: int) -> None:
        self.n = 0
        self.cap = cap

    def write(self, s: str) -> None:
        self.n += len(s)
        if self.n > self.cap:
            raise _OverLimit()


def _compact_len_capped(value: Any, cap: int) -> int:
    """Compact-JSON length, saturating at ``cap + 1`` without full alloc.

    ``TypeError``/``ValueError``/``RecursionError`` from ``json.dump``
    (non-serializable, circular, or deeply nested input) propagate to the
    caller, which maps them to ``INVALID_PARAMS``.
    """
    counter = _CharCounter(cap)
    try:
        json.dump(value, counter, separators=(",", ":"), ensure_ascii=False)
    except _OverLimit:
        return cap + 1
    return counter.n


def _request_label(cap: int) -> str:
    if cap >= config.LONG_CONTEXT_BUDGET_CHARS:
        return "262k-token request"
    return "64k-token request"


def _question_label(cap: int) -> str:
    if cap >= config.LONG_CONTEXT_BUDGET_CHARS:
        return "262k-token per-question"
    return "32k-token per-question"


def check_budget(
    state: Any, questions: Any, model: str, *, budget_chars: int | None = None
) -> None:
    # Cap each piece at the budget so a 50 MB state aborts at the char cap
    # (64*1024*4 by default, 262*1024*4 with long context) instead of
    # allocating the whole string to be rejected. That char cap is not the
    # long-context token limit.
    cap = config.BUDGET_CHARS if budget_chars is None else budget_chars
    measured = (
        _compact_len_capped(state, cap)
        + _compact_len_capped(questions, cap)
        + len(model)
    )
    if measured > cap:
        raise fail_system_one(
            INVALID_PARAMS,
            f"estimated input exceeds the {_request_label(cap)} budget; "
            "send less state",
            "over-budget",
        )


def check_state_budget(
    state: Any, questions: dict, *, budget_chars: int | None = None
) -> None:
    cap = config.STATE_BUDGET_CHARS if budget_chars is None else budget_chars
    label = _question_label(cap)
    state_len = _compact_len_capped(state, cap)
    if state_len > cap:
        raise fail_system_one(
            INVALID_PARAMS,
            f"estimated state exceeds the {label} budget; trim state",
            "over-state-budget",
        )
    # Measure questions against the remainder so one huge question aborts
    # early without serializing the rest.
    longest = 0
    for q in questions.values():
        q_len = _compact_len_capped(q, cap - state_len)
        longest = max(longest, q_len)
        if state_len + longest > cap:
            raise fail_system_one(
                INVALID_PARAMS,
                f"estimated state plus longest question exceeds the {label} "
                "budget; trim state or split questions",
                "over-state-budget",
            )
