"""CLI checks for the chain arbiter. No network, no API key."""

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "arbitrate.py"


def _write(directory: Path, name: str, payload: dict) -> Path:
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_missing_or_non_numeric_signal_exits(tmp_path: Path):
    choice = _write(tmp_path, "choice.json", {"q": {"type": "choice", "choice": "yes"}})
    proc = _run(str(choice))
    assert proc.returncode != 0
    assert "verdicts" not in proc.stdout
    assert "confidence" in proc.stderr

    noul = _write(tmp_path, "noul.json", {"q": {"type": "noul"}})
    proc = _run(str(noul))
    assert proc.returncode != 0
    assert "noul" in proc.stderr

    bogus = _write(
        tmp_path,
        "bogus.json",
        {"q": {"type": "choice", "choice": "yes", "confidence": "high"}},
    )
    proc = _run(str(bogus))
    assert proc.returncode != 0
    assert "real number" in proc.stderr

    flagged = _write(
        tmp_path,
        "bool.json",
        {"q": {"type": "score", "score": 1, "confidence": True}},
    )
    proc = _run(str(flagged))
    assert proc.returncode != 0
    assert "real number" in proc.stderr


def test_negation_does_not_invent_a_signal(tmp_path: Path):
    path = _write(tmp_path, "score.json", {"q": {"type": "score", "score": 1}})
    proc = _run("merge", str(path), "--neg", "canon=q")
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""
    assert "option" in proc.stderr
    assert "1.0" not in proc.stdout
    assert "accept" not in proc.stdout


def test_negation_inverts_a_real_signal_on_merge(tmp_path: Path):
    path = _write(tmp_path, "noul.json", {"q": {"type": "noul", "noul": 0.1}})
    proc = _run("merge", str(path), "--neg", "canon=q")
    assert proc.returncode == 0, proc.stderr
    body = json.loads(proc.stdout)
    assert body["verdicts"]["canon"]["signals"][str(path)] == 0.9
    assert body["verdicts"]["canon"]["status"] == "accept"


def test_alias_and_neg_are_refused_off_merge(tmp_path: Path):
    path = _write(tmp_path, "noul.json", {"q": {"type": "noul", "noul": 0.9}})
    for args in (
        (str(path), "--neg", "canon=q"),
        (str(path), "--alias", "canon=q"),
    ):
        proc = _run(*args)
        assert proc.returncode != 0
        assert proc.stdout.strip() == ""
        assert "merge" in proc.stderr


def test_default_bands_match_the_noul_sample(tmp_path: Path):
    path = _write(
        tmp_path,
        "bands.json",
        {
            "eq_yes": {"type": "noul", "noul": 0.8},
            "eq_no": {"type": "noul", "noul": 0.2},
            "mid": {"type": "noul", "noul": 0.5},
            "yes": {"type": "noul", "noul": 0.81},
            "above_no": {"type": "noul", "noul": 0.21},
        },
    )
    proc = _run(str(path))
    assert proc.returncode == 0, proc.stderr
    verdicts = json.loads(proc.stdout)["verdicts"]
    assert verdicts["eq_yes"]["status"] == "reject"
    assert verdicts["eq_no"]["status"] == "reject"
    assert verdicts["mid"]["status"] == "review"
    assert verdicts["yes"]["status"] == "accept"
    assert verdicts["above_no"]["status"] == "review"


def test_below_floor_select_matches_order_suffix(tmp_path: Path):
    path = _write(
        tmp_path,
        "opts.json",
        {
            "opt_beta": {"type": "noul", "noul": 0.1},
            "opt_a": {"type": "noul", "noul": 0.2},
        },
    )
    proc = _run("--select", "opt_", "--order", "a,b", str(path))
    assert proc.returncode == 0, proc.stderr
    body = json.loads(proc.stdout)
    assert body["selection"]["winner"] == "opt_a"
    assert body["selection"]["fallback_used"] is True

    omitted = _run("--select", "opt_", str(path))
    assert omitted.returncode == 0, omitted.stderr
    assert json.loads(omitted.stdout)["selection"]["winner"] is None


def test_audit_keeps_forbid_after_the_file_list(tmp_path: Path):
    path = _write(
        tmp_path,
        "state.json",
        {"observations": ["a line"], "note": "smuggled"},
    )
    proc = _run("audit", str(path), "--forbid", "note")
    assert proc.returncode != 0
    body = json.loads(proc.stdout)
    assert body["clean"] is False
    assert body["files"][str(path)] == ["$.note"]
    assert "unreadable" not in proc.stdout
    assert "--forbid" not in body["files"]


def test_options_before_files_and_same_basename(tmp_path: Path):
    dirty = _write(tmp_path / "a", "state.json", {"note": "smuggled"})
    clean = _write(tmp_path / "b", "state.json", {"observations": ["a line"]})

    sanitized = _run("sanitize", "--forbid", "note", str(dirty))
    assert sanitized.returncode != 0
    assert "Traceback" not in sanitized.stderr
    assert json.loads(sanitized.stdout)["violations"] == ["$.note"]

    missing = _run("sanitize", "--forbid", "note")
    assert missing.returncode != 0
    assert missing.stdout.strip() == ""
    assert "Traceback" not in missing.stderr
    assert "file" in missing.stderr

    audited = _run("audit", "--forbid", "note", str(dirty), str(clean))
    assert audited.returncode != 0
    assert "Traceback" not in audited.stderr
    assert "answer must be an object" not in audited.stderr
    report = json.loads(audited.stdout)["files"]
    assert report[str(dirty)] == ["$.note"]
    assert report[str(clean)] == []

    no_files = _run("audit", "--forbid", "note")
    assert no_files.returncode != 0
    assert no_files.stdout.strip() == ""
    assert "file" in no_files.stderr


def test_aliased_qids_in_one_file_keep_both_signals(tmp_path: Path):
    path = _write(
        tmp_path,
        "answers.json",
        {
            "accept_q": {"type": "noul", "noul": 0.9},
            "reject_q": {"type": "noul", "noul": 0.1},
        },
    )
    proc = _run("merge", str(path), "--neg", "accept_q=reject_q")
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["accept_q"]
    assert verdict["signals"] == {
        f"{path}#accept_q": 0.9,
        f"{path}#reject_q": 0.9,
    }
    assert verdict["status"] == "accept"
    assert "duplicate" not in proc.stderr


def test_merge_signals_keep_the_path_the_caller_passed(tmp_path: Path):
    low = _write(tmp_path, "a/out.json", {"q": {"type": "noul", "noul": 0.1}})
    high = _write(tmp_path, "b/out.json", {"q": {"type": "noul", "noul": 0.9}})
    proc = _run("merge", str(low), str(high))
    assert proc.returncode == 0, proc.stderr
    signals = json.loads(proc.stdout)["verdicts"]["q"]["signals"]
    assert signals == {str(low): 0.1, str(high): 0.9}

    duplicate = _run("merge", str(low), str(low))
    assert duplicate.returncode != 0
    assert duplicate.stdout.strip() == ""
    assert "duplicate merge input" in duplicate.stderr


def test_bare_answers_qid_is_not_unwrapped(tmp_path: Path):
    bare = _write(
        tmp_path,
        "bare.json",
        {
            "answers": {"type": "noul", "noul": 0.9},
            "other": {"type": "noul", "noul": 0.2},
        },
    )
    proc = _run(str(bare))
    assert proc.returncode == 0, proc.stderr
    verdicts = json.loads(proc.stdout)["verdicts"]
    assert set(verdicts) == {"answers", "other"}
    assert verdicts["answers"]["signal"] == 0.9
    assert verdicts["answers"]["status"] == "accept"

    envelope = _write(
        tmp_path,
        "envelope.json",
        {
            "model": "jev-x",
            "answers": {"q": {"type": "noul", "noul": 0.9}},
            "usage": {"input_tokens": 1},
        },
    )
    proc = _run(str(envelope))
    assert proc.returncode == 0, proc.stderr
    verdicts = json.loads(proc.stdout)["verdicts"]
    assert set(verdicts) == {"q"}
    assert verdicts["q"]["signal"] == 0.9


def test_alias_choice_uses_named_option_not_confidence(tmp_path: Path):
    path = _write(
        tmp_path,
        "mixed.json",
        {
            "is_fraud": {"type": "noul", "noul": 0.95},
            "label": {
                "type": "choice",
                "choice": "no",
                "confidence": 0.95,
                "probabilities": {"yes": 0.03, "no": 0.97},
            },
        },
    )
    refused = _run("merge", str(path), "--alias", "is_fraud=label")
    assert refused.returncode != 0
    assert refused.stdout.strip() == ""
    assert "option" in refused.stderr

    proc = _run(
        "merge",
        str(path),
        "--alias",
        "is_fraud=label",
        "--option",
        "label=yes",
    )
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["is_fraud"]
    assert verdict["signals"][f"{path}#label"] == 0.03
    assert verdict["status"] == "review"
    assert "no" in verdict["values"]


def test_negated_choice_inverts_named_option(tmp_path: Path):
    path = _write(
        tmp_path,
        "agree.json",
        {
            "is_fraud": {"type": "noul", "noul": 0.95},
            "not_fraud": {
                "type": "choice",
                "choice": "no",
                "confidence": 0.94,
                "probabilities": {"yes": 0.03, "no": 0.97},
            },
        },
    )
    proc = _run(
        "merge",
        str(path),
        "--neg",
        "is_fraud=not_fraud",
        "--option",
        "not_fraud=yes",
    )
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["is_fraud"]
    assert verdict["signals"][f"{path}#not_fraud"] == 0.97
    assert verdict["status"] == "accept"


def test_negated_bound_does_not_veto_a_clear_yes(tmp_path: Path):
    path = _write(
        tmp_path,
        "bounds.json",
        {
            "yesprop": {"type": "noul", "noul": 0.95},
            "noprob": {"type": "noul", "noul": 0.2},
        },
    )
    proc = _run("merge", str(path), "--neg", "yesprop=noprob")
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["yesprop"]
    assert verdict["signals"][f"{path}#noprob"] == 0.8
    assert verdict["status"] == "review"


def test_missing_option_value_is_a_clean_error():
    proc = _run("--floor")
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""
    assert "Traceback" not in proc.stderr
    assert "needs" in proc.stderr

    bad = _run("--accept", "nope")
    assert bad.returncode != 0
    assert "Traceback" not in bad.stderr
    assert "real number" in bad.stderr


def test_non_object_payload_is_refused(tmp_path: Path):
    for name, payload in (
        ("list.json", [1, 2]),
        ("str.json", "hello"),
        ("num.json", 1),
        ("null.json", None),
    ):
        path = tmp_path / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        for args in ((str(path),), ("merge", str(path))):
            proc = _run(*args)
            assert proc.returncode != 0, args
            assert proc.stdout.strip() == ""
            assert "Traceback" not in proc.stderr
            assert "answers payload must be an object" in proc.stderr
            assert "verdicts" not in proc.stdout


def test_unreadable_input_has_no_traceback(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_bytes(b'{"q": {"type": "noul", "noul": 0.9, "x": "\xff"}}')
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    missing = tmp_path / "missing.json"
    for args in (
        (str(bad),),
        ("merge", str(bad)),
        ("merge", str(broken)),
        ("merge", str(missing)),
    ):
        proc = _run(*args)
        assert proc.returncode != 0, args
        assert proc.stdout.strip() == ""
        assert "Traceback" not in proc.stderr
        assert "unreadable" in proc.stderr

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--floor", "0.2"],
        input=b"\xff",
        capture_output=True,
    )
    assert proc.returncode != 0
    assert proc.stdout.strip() == b""
    assert b"Traceback" not in proc.stderr
    assert b"unreadable" in proc.stderr


def test_probability_outside_unit_interval_is_refused(tmp_path: Path):
    high = _write(
        tmp_path,
        "high.json",
        {
            "q": {
                "type": "choice",
                "choice": "yes",
                "confidence": 0.99,
                "probabilities": {"yes": 1.5, "no": -0.5},
            }
        },
    )
    proc = _run("merge", str(high), "--option", "q=yes")
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""
    assert "Traceback" not in proc.stderr
    assert "between 0 and 1" in proc.stderr
    assert "accept" not in proc.stdout

    negated = _run("merge", str(high), "--neg", "canon=q", "--option", "q=no")
    assert negated.returncode != 0
    assert negated.stdout.strip() == ""
    assert "accept" not in negated.stdout
    assert "between 0 and 1" in negated.stderr

    noul = _write(tmp_path, "big.json", {"q": {"type": "noul", "noul": 1.5}})
    proc = _run(str(noul))
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""
    assert "between 0 and 1" in proc.stderr

    sure = _write(
        tmp_path,
        "sure.json",
        {"q": {"type": "choice", "choice": "yes", "confidence": 1.5}},
    )
    proc = _run(str(sure))
    assert proc.returncode != 0
    assert "between 0 and 1" in proc.stderr


def test_negation_keeps_the_side_of_an_exclusive_bound(tmp_path: Path):
    # 0.19999 is a clear no. Its complement is just above 0.8, a clear yes.
    # Rounding that complement to 4 places lands on 0.8, which is reject.
    left = _write(tmp_path, "left.json", {"nope": {"type": "noul", "noul": 0.19999}})
    right = _write(tmp_path, "right.json", {"prop": {"type": "noul", "noul": 0.95}})
    proc = _run("merge", str(left), str(right), "--neg", "prop=nope")
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["prop"]
    assert verdict["signals"][str(left)] > 0.8
    assert verdict["status"] == "accept"

    # 0.80001 is a clear yes. Its complement is a clear no and must veto
    # a mid-range review when the spread stays under 0.4.
    clear_yes = _write(
        tmp_path, "clear.json", {"edge": {"type": "noul", "noul": 0.80001}}
    )
    mid = _write(tmp_path, "mid.json", {"prop": {"type": "noul", "noul": 0.5}})
    proc = _run("merge", str(clear_yes), str(mid), "--neg", "prop=edge")
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["prop"]
    assert verdict["signals"][str(clear_yes)] < 0.2
    assert verdict["status"] == "reject"

    # The float complement of exactly 0.8 is just under 0.2. It is still
    # the exclusive bound. Paired with a nearby review, spread stays under
    # 0.4, so a reject here would veto. The hit must stay review.
    bound = _write(tmp_path, "bound.json", {"edge": {"type": "noul", "noul": 0.8}})
    proc = _run("merge", str(bound), str(mid), "--neg", "prop=edge")
    assert proc.returncode == 0, proc.stderr
    verdict = json.loads(proc.stdout)["verdicts"]["prop"]
    assert verdict["signals"][str(bound)] == 0.2
    assert verdict["status"] == "review"


def test_score_option_accepts_legend_text(tmp_path: Path):
    path = _write(
        tmp_path,
        "score.json",
        {
            "urgency": {
                "type": "score",
                "score": 1.7,
                "confidence": 0.91,
                "legend": {"0": "Can wait", "1": "This week", "2": "Today"},
                "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8},
            }
        },
    )
    by_key = _run("merge", str(path), "--option", "urgency=2")
    assert by_key.returncode == 0, by_key.stderr
    assert json.loads(by_key.stdout)["verdicts"]["urgency"]["signals"][str(path)] == 0.8

    by_legend = _run("merge", str(path), "--option", "urgency=Today")
    assert by_legend.returncode == 0, by_legend.stderr
    verdict = json.loads(by_legend.stdout)["verdicts"]["urgency"]
    assert verdict["signals"][str(path)] == 0.8
    assert verdict["status"] == "reject"

    tied = _write(
        tmp_path,
        "tied.json",
        {
            "urgency": {
                "type": "score",
                "score": 0.5,
                "confidence": 0.4,
                "legend": {"0": "Today", "1": "Today"},
                "probabilities": {"0": 0.5, "1": 0.5},
            }
        },
    )
    proc = _run("merge", str(tied), "--option", "urgency=Today")
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""
    assert "more than one level" in proc.stderr


def test_utf8_choice_value_survives_without_pythonutf8(tmp_path: Path):
    path = tmp_path / "cafe.json"
    payload = {
        "q": {
            "type": "choice",
            "choice": "café",
            "confidence": 0.95,
            "probabilities": {"café": 0.97, "no": 0.03},
        }
    }
    path.write_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    env = os.environ.copy()
    env.pop("PYTHONUTF8", None)
    env.pop("PYTHONIOENCODING", None)
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        capture_output=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    body = json.loads(proc.stdout.decode("utf-8"))
    assert body["verdicts"]["q"]["value"] == "café"
    assert body["verdicts"]["q"]["status"] == "accept"
