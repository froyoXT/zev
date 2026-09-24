"""Hermetic validation tests (no network, no API key)."""

import pytest

from zev.service import validate_model, validate_questions, validate_state


def _q(**kw):
    base = {"type": "noul", "instructions": "Is it?"}
    base.update(kw)
    return base


def test_state_shapes():
    validate_state("text")
    validate_state({"k": "v"})
    validate_state([1])
    for bad in [None, "", "   ", {}, [], 42, True]:
        with pytest.raises(Exception, match="state: missing"):
            validate_state(bad)


def test_questions_envelope():
    for bad in [None, {}, [], "x"]:
        with pytest.raises(Exception, match="non-empty object"):
            validate_questions(bad)
    many = {f"q{i}": _q() for i in range(101)}
    assert validate_questions(many) == many


def test_question_ids_and_types():
    with pytest.raises(Exception, match="non-blank strings"):
        validate_questions({"   ": _q()})
    with pytest.raises(Exception, match="id too long"):
        validate_questions({"x" * 101: _q()})
    with pytest.raises(Exception, match="must be an object"):
        validate_questions({"q": "nope"})
    with pytest.raises(Exception, match=r"\['noul', 'choice', 'score', 'box'\]"):
        validate_questions({"q": _q(type="bad")})
    validate_questions({"q": {"type": "box", "instructions": "the mug"}})
    validate_questions({"q": {"type": "box"}})
    with pytest.raises(Exception, match="takes no criteria"):
        validate_questions(
            {"q": {"type": "box", "instructions": "the mug", "criteria": ["x"]}}
        )
    with pytest.raises(Exception, match="instructions or a described"):
        validate_questions({"q": {"type": "noul"}})
    validate_questions({"q": {"type": "noul", "criteria": {"true": "yes"}}})
    with pytest.raises(Exception, match="instructions or a described"):
        validate_questions(
            {"q": {"type": "noul", "criteria": {"true": None, "false": None}}}
        )


def test_choice_and_score_and_noul_criteria():
    validate_questions({"q": _q(type="choice", criteria={"a": "desc", "b": None})})
    # SDK 0.7.5 marks choice/score instructions NotRequired.
    validate_questions({"q": {"type": "choice", "criteria": {"a": None, "b": None}}})
    validate_questions({"q": {"type": "score", "criteria": ["low", "high"]}})
    with pytest.raises(Exception, match="non-empty string"):
        validate_questions(
            {"q": {"type": "choice", "instructions": "  ", "criteria": {"a": None}}}
        )
    with pytest.raises(Exception, match="non-empty map"):
        validate_questions({"q": _q(type="choice", criteria={})})
    with pytest.raises(Exception, match="non-blank names"):
        validate_questions({"q": _q(type="choice", criteria={"": "x"})})
    validate_questions({"q": _q(type="score", criteria=["low", "high"])})
    with pytest.raises(Exception, match="list of 2-10 levels"):
        validate_questions({"q": _q(type="score", criteria=["only"])})
    with pytest.raises(Exception, match="non-blank str"):
        validate_questions({"q": _q(type="score", criteria=["ok", 5])})
    validate_questions({"q": _q(criteria=None)})
    validate_questions({"q": _q(criteria={"true": "yes", "false": "no"})})
    with pytest.raises(Exception, match="only true/false"):
        validate_questions({"q": _q(criteria={"maybe": "x"})})


def test_model():
    assert validate_model("") == ""
    assert validate_model("  jev-latest  ") == "jev-latest"
    with pytest.raises(Exception, match="must be a string"):
        validate_model(None)
    with pytest.raises(Exception, match="non-blank"):
        validate_model("   ")
    with pytest.raises(Exception, match="non-blank"):
        validate_model("\t\n")
    with pytest.raises(Exception, match="id too long"):
        validate_model("x" * 201)
