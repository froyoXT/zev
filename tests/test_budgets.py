"""Hermetic budget-guard tests (no network, no API key)."""

from zev import budgets, config


def test_compact_len_matches_unescaped_codepoints():
    # ASCII baseline: separators without spaces.
    assert budgets.dumps_compact_len({"a": 1}) == len('{"a":1}')
    # CJK counts one char per codepoint (errs toward accepted).
    assert budgets.dumps_compact_len("あ") == len('"あ"')


def test_whole_request_budget_rejects():
    state = "x" * (config.BUDGET_CHARS + 1)
    try:
        budgets.check_budget(state, {}, "")
    except Exception as exc:  # noqa: BLE001
        assert "64k-token request budget" in str(exc)
        assert "[INVALID_PARAMS]" in str(exc)
    else:
        raise AssertionError("expected over-budget rejection")


def test_state_budget_uses_longest_question_only():
    state = "s" * 100
    small = {"q1": {"type": "noul", "instructions": "?"}}
    budgets.check_state_budget(state, small)  # must not raise
    big_question = "q" * (config.STATE_BUDGET_CHARS + 1)
    try:
        budgets.check_state_budget(state, {"q": big_question})
    except Exception as exc:  # noqa: BLE001
        assert "32k-token per-question budget" in str(exc)
    else:
        raise AssertionError("expected over-state-budget rejection")


def test_streaming_measure_matches_compact_len():
    # Capped measure agrees with full dumps on small inputs, including CJK.
    assert budgets._compact_len_capped({"a": 1}, 10**6) == budgets.dumps_compact_len(
        {"a": 1}
    )
    assert budgets._compact_len_capped("あ", 10**6) == budgets.dumps_compact_len("あ")


def test_streaming_measure_saturates_without_full_alloc():
    # A state far over budget saturates at cap+1 via counting, not a full
    # string build (would allocate megabytes just to be rejected).
    huge = "x" * (config.BUDGET_CHARS * 2)
    assert budgets._compact_len_capped(huge, config.BUDGET_CHARS) == (
        config.BUDGET_CHARS + 1
    )
