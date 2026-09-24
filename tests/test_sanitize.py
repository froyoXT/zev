"""sanitize_qid port tests: collapse, strip controls, cap at 50 codepoints."""

from zev.sanitize import sanitize_qid


def test_collapses_whitespace_and_trims():
    assert sanitize_qid("  a \t\n b  ") == "a b"


def test_strips_control_chars():
    assert sanitize_qid("a\x00b\x1fc\x7fd\u009fe") == "ab cde"


def test_control_whitespace_collapse():
    assert sanitize_qid("a\x1cb") == "a b"
    assert sanitize_qid("a\x85b") == "a b"


def test_caps_at_50_chars():
    assert len(sanitize_qid("x" * 60)) == 50
    assert len(list(sanitize_qid("あ" * 60))) == 50


def test_blank_inputs_sanitize_to_empty():
    assert sanitize_qid("") == ""
    assert sanitize_qid("   ") == ""
    assert sanitize_qid("\t\n") == ""


def test_preserves_inner_content():
    assert sanitize_qid("q1") == "q1"
    assert sanitize_qid("あいう") == "あいう"
