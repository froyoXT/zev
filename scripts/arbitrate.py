"""Deterministic arbitration over system_one-style answers.

Local helper for caller-chosen thresholds. stdlib only.

Reads JSON from a file path argument or stdin. Accepted shapes:
  {"answers": {qid: answer, ...}}   (system_one response)
  {qid: answer, ...}                (bare answers dict)

Each answer: {"type": "noul", "noul": v}
             {"type": "choice", ..., "confidence": c, "probabilities": {...}}
             {"type": "score", ..., "confidence": c, ...}

Output JSON to stdout:
  {"verdicts": {qid: {"status": "accept"|"review"|"reject",
                      "value": <noul|choice|score>, "signal": <float>}},
   "selection": {"winner": qid|null, "rule": str, "fallback_used": bool}|null,
   "divergences": [{"about": str, "qids": [a, b], "note": str}]}

Rules:
  signal = noul value | choice/score confidence.
  signal > --accept (0.8) -> accept; --floor < signal < --accept -> review;
  otherwise reject. A value equal to --accept or --floor is reject.
  Defaults are the noul sample: YES = 0.8, NO = 0.2.
  --select PREFIX [--order a,b,c] [--margin X]: among qids starting with
  PREFIX, pick the max-noul option above floor; ties broken by --order;
  all-below-floor yields the first --order entry with fallback_used=true,
  or a null winner when --order is omitted. A lead below X (default 0.05)
  over the runner-up sets margin_veto. --spread and --margin are this
  helper's tie-breaks, not TypeSafe bands.
  --same A B / --exclusive A B [--about TEXT]: divergence checks. In
  single mode they read one payload's verdicts; with merge they read the
  MERGED verdicts (cross-file rival framings need no manual combining).
  merge F1 F2 [F3 ...] [--spread X] [--alias CANON=ALIAS ...]
  [--neg CANON=ALIAS ...] [--option QID=OPTION ...]:
  skeptical fan-in over parallel instances. --alias declares that two
  differently-named qids judge the same proposition; aliased signals merge
  under CANON instead of reporting solo. A choice or score contributes the
  probability of --option QID=OPTION, never its confidence. QID is the id
  in that file, not the canon. A score level may be its probability key
  or its legend text. --neg inverts a noul, or inverts that option's
  probability (1-p). Inverting confidence is refused. Noul, confidence,
  and probabilities must lie on 0..1. The band uses the complement before
  rounding. A negated complement that lands on --floor or --accept (float
  slop only) bands as review: both exclusive bounds are reject, and the
  complement of one bound is the other, so a boundary "no" must not veto
  a clear yes. A value strictly on one side of a bound stays on that side.
  Reported signals round to 4 places only when the band is unchanged.
  For each qid present in 2+ inputs: status = weakest band, spread =
  max-min signal; spread > X (default 0.4) forces review. Single-source
  qids pass through with their own band plus solo:true. A repeated file
  path is refused.
  Two qids in one file that collapse to one canon each keep a signal,
  keyed path#qid. One qid from a file keeps the caller path.
  Reports per-qid instance count and spread.
  sanitize STATE.json [--forbid k1,k2,...]: fail if a state payload
  contains verdict keys. Exits 1 listing their paths, 0 when clean.
  Default forbid list:
  confidence, probabilities, noul, finding, conclusion, verdict.
  audit F1 F2 ... [--forbid ...]: sanitize every named state file.
  Options may come before or after the files. The report keys each file
  by the path the caller passed. Scope is state payloads only: raw answer
  payloads legitimately contain noul/confidence keys, so do not audit
  those. Exit 1 naming each violating file, 0 with a per-file clean count.
"""

import json
import sys

FLOOR = 0.2
ACCEPT = 0.8
# One ulp around 0.2/0.8 is about 1e-16. This catches that slop and does
# not reach the next 4-decimal place (5e-5).
_BOUND_SLOP = 1e-12
FORBIDDEN = ("confidence", "probabilities", "noul", "finding", "conclusion", "verdict")


def band(signal, floor=FLOOR, accept=ACCEPT):
    """Match the noul sample: YES = accept, NO = floor.

    value > YES is accept. NO < value < YES is review. Every other value
    is reject, including value == YES and value <= NO.
    """
    if signal > accept:
        return "accept"
    if floor < signal < accept:
        return "review"
    return "reject"


def _number(value, label):
    """A finite int or float. bool is an int subclass and is not a signal."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{label} must be a real number")
    if value != value or value in (float("inf"), float("-inf")):
        raise SystemExit(f"{label} must be a real number")
    return float(value)


def _unit(value, label):
    """A probability on 0..1.

    A float that lands a ulp outside an endpoint clamps in. Anything past
    that slop is refused: 1.5 is not a yes, and ``1 - (-0.2)`` must not
    become one either.
    """
    number = _number(value, label)
    if number < -_BOUND_SLOP or number > 1.0 + _BOUND_SLOP:
        raise SystemExit(f"{label} must be between 0 and 1")
    if number < 0.0:
        return 0.0
    if number > 1.0:
        return 1.0
    return number


def signal_of(answer):
    if not isinstance(answer, dict):
        raise SystemExit("answer must be an object")
    kind = answer.get("type")
    if kind == "noul":
        if "noul" not in answer:
            raise SystemExit("noul answer missing noul")
        return _unit(answer["noul"], "noul")
    if kind in ("choice", "score"):
        if "confidence" not in answer:
            raise SystemExit(f"{kind} answer missing confidence")
        return _unit(answer["confidence"], "confidence")
    raise SystemExit(f"unknown answer type: {kind!r}")


def _prob_entry(answer, option, kind, qid=""):
    """Probability of one named choice option or score level.

    Confidence is how peaked the distribution is, not the probability of
    the proposition. Merge refuses to invent that probability. ``qid`` is
    the id in the file. A score level matches its probability key first,
    then a unique legend label.
    """
    who = f"{kind} {qid}".rstrip()
    if option is None or option == "":
        raise SystemExit(
            f"{who}: merge needs --option QID=OPTION "
            "(confidence is not the probability of the proposition)"
        )
    probs = answer.get("probabilities")
    if not isinstance(probs, dict) or not probs:
        raise SystemExit(f"{who}: answer missing probabilities")
    for key, value in probs.items():
        if key == option or str(key) == option:
            return key, _unit(value, "probability")
    legend = answer.get("legend")
    if isinstance(legend, dict):
        matches = [key for key, label in legend.items() if label == option]
        if len(matches) > 1:
            raise SystemExit(f"{who}: legend {option!r} matches more than one level")
        if len(matches) == 1 and matches[0] in probs:
            return matches[0], _unit(probs[matches[0]], "probability")
    raise SystemExit(f"{who}: no probability for {option!r}")


def _invert_option(answer, option, qid=""):
    """Copy with one option's probability flipped. Confidence is left alone.

    The complement is not rounded here. Rounding before the band collapses
    a value just above YES onto YES, and YES itself is reject.
    """
    kind = answer.get("type")
    key, prob = _prob_entry(answer, option, kind, qid)
    out = dict(answer)
    probs = dict(answer["probabilities"])
    probs[key] = 1.0 - prob
    out["probabilities"] = probs
    return out


def _invert_answer(answer):
    """Copy a noul with its probability flipped. A missing noul is refused.

    Choice and score are not inverted here. Their confidence is not the
    probability of a proposition; ``--option`` names the probability to flip.
    """
    if not isinstance(answer, dict):
        raise SystemExit("answer must be an object")
    kind = answer.get("type")
    out = dict(answer)
    if kind == "noul":
        if "noul" not in out:
            raise SystemExit("noul answer missing noul")
        out["noul"] = 1.0 - _unit(out["noul"], "noul")
        return out
    if kind in ("choice", "score"):
        raise SystemExit(
            f"{kind} merge needs --option QID=OPTION "
            "(confidence is not invertible)"
        )
    raise SystemExit(f"unknown answer type: {kind!r}")


def _merge_signal(answer, option, qid=""):
    """Proposition signal used by merge. Single-file mode still uses confidence."""
    if not isinstance(answer, dict):
        raise SystemExit("answer must be an object")
    kind = answer.get("type")
    if kind == "noul":
        if "noul" not in answer:
            raise SystemExit("noul answer missing noul")
        return _unit(answer["noul"], "noul")
    if kind in ("choice", "score"):
        _, prob = _prob_entry(answer, option, kind, qid)
        return prob
    raise SystemExit(f"unknown answer type: {kind!r}")


def _read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_answers(data, where=""):
    """Question map from a bare dict or a {model, answers, usage} envelope.

    Unwrap ``answers`` only when ``model`` or ``usage`` marks an envelope.
    A bare map whose qid is ``answers`` is itself the question map; treating
    that key as an envelope walks into the answer and crashes on its strings.
    A list, string, number, or null is not an empty verdict: that would
    report a clean merge of a file that held no judgments.
    """
    if not isinstance(data, dict):
        suffix = f": {where}" if where else ""
        raise SystemExit(f"answers payload must be an object{suffix}")
    if "model" in data or "usage" in data:
        answers = data.get("answers", {})
    else:
        answers = data
    if not isinstance(answers, dict):
        suffix = f": {where}" if where else ""
        raise SystemExit(f"answers payload must be an object{suffix}")
    return answers


def value_of(answer):
    t = answer.get("type")
    if t == "noul":
        return answer["noul"]
    if t == "choice":
        return answer.get("choice")
    if t == "score":
        return answer.get("score")
    raise ValueError(f"unknown answer type: {t!r}")


def sanitize_file(path, forbid=FORBIDDEN):
    """List paths in a state payload that carry verdict keys.

    Walks the payload iteratively (no recursion: deep input cannot overflow
    the check itself). Key match is exact on dict keys. Returns a list of
    dotted paths, [] when clean.
    """
    data = _read_json(path)
    bad, seen = [], set()
    stack = [(data, "$")]
    while stack:
        node, where = stack.pop()
        if isinstance(node, dict):
            if id(node) in seen:
                continue
            seen.add(id(node))
            for k, v in node.items():
                # Exact match, plus dotted-suffix match so a flat key like
                # "prior finding.confidence" cannot smuggle "confidence"
                # past the guard by hiding it behind a dotted prefix.
                if k in forbid or any(k == f or k.endswith("." + f) for f in forbid):
                    bad.append(f"{where}.{k}")
                stack.append((v, f"{where}.{k}"))
        elif isinstance(node, list):
            if id(node) in seen:
                continue
            seen.add(id(node))
            for n, v in enumerate(node):
                stack.append((v, f"{where}[{n}]"))
    return sorted(bad)


def _on_bound(signal, bound):
    """True when ``signal`` is the bound, including a 1-ulp float miss.

    ``1 - 0.8`` is ``0.19999999999999996``, not ``0.2``. Equality would
    treat that complement as a clear no.
    """
    return abs(signal - bound) <= _BOUND_SLOP


def _hit_band(signal, floor, accept, negated):
    """Band one merge signal.

    A negated value that lands on an exclusive bound is review. ``1 - floor``
    is ``accept`` when the bounds are complements, and both bounds band as
    reject, so the complement of a boundary no would otherwise veto a clear
    yes. The comparison uses the unrounded complement.
    """
    if negated and (_on_bound(signal, floor) or _on_bound(signal, accept)):
        return "review"
    return band(signal, floor, accept)


def _report_signal(signal, floor, accept, negated):
    """Round to 4 places when that does not move the value across a band.

    ``round(0.80001, 4)`` is ``0.8``, and ``0.8`` is reject while ``0.80001``
    is accept. Keep the extra digits in that case.
    """
    rounded = round(float(signal), 4)
    if _hit_band(rounded, floor, accept, negated) == _hit_band(
        signal, floor, accept, negated
    ):
        return rounded
    return signal


def do_merge(
    files,
    floor=FLOOR,
    accept=ACCEPT,
    spread_veto=0.4,
    aliases=None,
    negated=None,
    same=None,
    exclusive=None,
    about="",
    options=None,
):
    """Skeptical fan-in over K parallel instance payloads.

    Same accepted shapes as single mode, one per file. `aliases` maps an
    alternate qid to its canonical qid so cross-framing judgments of one
    proposition merge instead of reporting solo. A choice or score signal
    is the probability named by `options`, not confidence. Per qid seen in
    2+ files: status = weakest band, spread = max-min signal, spread >
    spread_veto forces review. Single-source qids pass through banded
    with solo:true.
    """
    seen_files = set()
    for path in files:
        if path in seen_files:
            raise SystemExit(f"duplicate merge input: {path}")
        seen_files.add(path)

    per_qid = {}
    for path in files:
        data = _read_json(path)
        answers = load_answers(data, path)
        for qid, ans in answers.items():
            canon = (aliases or {}).get(qid, qid)
            opt = (options or {}).get(qid)
            neg = qid in (negated or set())
            kind = ans.get("type") if isinstance(ans, dict) else None
            if kind in ("choice", "score"):
                if neg:
                    ans = _invert_option(ans, opt, qid)
                else:
                    _prob_entry(ans, opt, kind, qid)
            elif neg:
                ans = _invert_answer(ans)
            per_qid.setdefault(canon, []).append((path, qid, ans, neg, opt))

    order = {"reject": 0, "review": 1, "accept": 2}
    merged, divergences = {}, []
    for qid, hits in per_qid.items():
        raw = [
            (path, src_qid, _merge_signal(ans, opt, src_qid), neg, ans)
            for path, src_qid, ans, neg, opt in hits
        ]
        spread = round(
            max(s for _, _, s, _, _ in raw) - min(s for _, _, s, _, _ in raw),
            4,
        )
        weakest = min(
            (_hit_band(s, floor, accept, neg) for _, _, s, neg, _ in raw),
            key=lambda b: order[b],
        )
        status = "review" if (len(hits) > 1 and spread > spread_veto) else weakest
        counts = {}
        for src_path, _, _, _, _ in raw:
            counts[src_path] = counts.get(src_path, 0) + 1
        signals = {}
        vals = []
        for src_path, src_qid, sig, neg, ans in raw:
            # One qid from this path keeps the caller path as the key.
            # Several qids in one file that share this canon each keep a
            # signal under path#qid. Repeated paths were refused above.
            reported = _report_signal(sig, floor, accept, neg)
            key = src_path if counts[src_path] == 1 else f"{src_path}#{src_qid}"
            if key in signals:
                raise SystemExit(f"duplicate merge input: {key}")
            signals[key] = reported
            if isinstance(ans, dict) and ans.get("type") == "noul":
                vals.append(reported)
            else:
                vals.append(value_of(ans))
        merged[qid] = {
            "status": status,
            "signals": signals,
            "spread": spread,
            "instances": len(hits),
            "solo": len(hits) == 1,
            "values": vals if len(set(map(str, vals))) > 1 else vals[:1],
        }
        if status == "review" and len(hits) > 1 and spread > spread_veto:
            divergences.append(
                {
                    "about": f"fan-in spread on {qid}",
                    "qids": [qid],
                    "note": (f"instances spread {spread:.2f}; treat as review"),
                }
            )
    statuses = {q: v["status"] for q, v in merged.items()}
    divergences.extend(
        check_pairs(statuses, same or [], exclusive or [], about, merged)
    )
    return {"verdicts": merged, "selection": None, "divergences": divergences}


def check_pairs(statuses, same, exclusive, about, merged):
    """Evaluate --same/--exclusive rival pairs on a verdict mapping."""
    out = []
    if len(same) == 2 and all(q in statuses for q in same):
        sa, sb = statuses[same[0]], statuses[same[1]]
        if {sa, sb} == {"accept", "reject"}:
            out.append(
                {
                    "about": about or "same proposition",
                    "qids": same,
                    "note": f"primitives disagree: {sa} vs {sb}; treat as review",
                }
            )
    if len(exclusive) == 2 and all(q in statuses for q in exclusive):
        sa, sb = statuses[exclusive[0]], statuses[exclusive[1]]
        if sa == "accept" and sb == "accept":
            sig = {q: merged[q].get("signals", {}) for q in exclusive}
            out.append(
                {
                    "about": about or "mutually exclusive claims",
                    "qids": exclusive,
                    "note": f"both accepted {sig!r}; both cannot hold — treat "
                    "as review",
                }
            )
    return out


def main(argv):
    floor, accept = FLOOR, ACCEPT
    prefix, order, same = None, [], []
    exclusive = []
    about = ""
    merge_files, spread_veto = [], 0.4
    forbid, san_target = FORBIDDEN, None
    audit_files = []
    mode = None
    src = None
    aliases = {}
    negated = set()
    options = {}
    margin_thresh = 0.05

    if not argv or "--help" in argv or "-h" in argv:
        print("""Usage: arbitrate.py [COMMAND] [OPTIONS] [FILE]

Commands:
  merge FILE...       Merge answer files; weakest band wins, spread can force review
  sanitize FILE       Fail if a state file contains forbidden verdict keys
  audit FILE...       Sanitize several state files

Options:
  --floor FLOAT       NO: review is strictly above this (default: 0.2)
  --accept FLOAT      YES: yes is strictly above this (default: 0.8)
  --spread FLOAT      Maximum spread before divergence veto (default: 0.4)
  --select PREFIX     Select candidate question matching prefix
  --margin FLOAT      Minimum required margin over runner-up (default: 0.05)
  --order QIDS        Tie-break list. Below floor, first entry wins; omit for null
  --same Q1 Q2        Assert questions Q1 and Q2 represent the same underlying claim
  --exclusive Q1 Q2   Assert questions Q1 and Q2 are mutually exclusive
  --alias CANON=ALIAS Map an alternate qid onto CANON (merge only)
  --neg CANON=ALIAS   Invert an opposite framing onto CANON (merge only)
  --option QID=OPTION File qid's choice name, score key, or legend (merge only)
  --forbid KEYS       Comma-separated keys for sanitize and audit
""")
        return

    def _need(flag, n=1):
        vals = []
        for k in range(n):
            j = i + 1 + k
            if j >= len(argv) or argv[j].startswith("--"):
                noun = "values" if n > 1 else "value"
                raise SystemExit(f"{flag} needs {n} {noun}")
            vals.append(argv[j])
        return vals

    def _float_arg(flag, text):
        try:
            value = float(text)
        except ValueError:
            raise SystemExit(f"{flag} must be a real number") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise SystemExit(f"{flag} must be a real number")
        return value

    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--floor":
            floor = _float_arg(a, _need(a)[0])
            i += 2
        elif a == "--accept":
            accept = _float_arg(a, _need(a)[0])
            i += 2
        elif a == "--select":
            prefix = _need(a)[0]
            i += 2
        elif a == "--margin":
            margin_thresh = _float_arg(a, _need(a)[0])
            i += 2
        elif a == "--order":
            order = _need(a)[0].split(",")
            i += 2
        elif a == "--same":
            same = _need(a, 2)
            i += 3
        elif a == "--about":
            about = _need(a)[0]
            i += 2
        elif a == "--exclusive":
            exclusive = _need(a, 2)
            i += 3
        elif a == "--spread":
            spread_veto = _float_arg(a, _need(a)[0])
            i += 2
        elif a == "--alias":
            spec = _need(a)[0]
            canon, sep, alias = spec.partition("=")
            if not sep or not canon or not alias:
                raise SystemExit("--alias must be CANON=ALIAS")
            aliases[alias] = canon
            i += 2
        elif a == "--neg":
            spec = _need(a)[0]
            canon, sep, alias = spec.partition("=")
            if not sep or not canon or not alias:
                raise SystemExit("--neg must be CANON=ALIAS")
            aliases[alias] = canon
            negated.add(alias)
            i += 2
        elif a == "--option":
            spec = _need(a)[0]
            qid, sep, option = spec.partition("=")
            if not sep or not qid or not option:
                raise SystemExit("--option must be QID=OPTION")
            options[qid] = option
            i += 2
        elif a == "--forbid":
            forbid = tuple(_need(a)[0].split(","))
            i += 2
        elif a in ("audit", "merge", "sanitize"):
            if mode is not None:
                raise SystemExit("one command only")
            mode = a
            i += 1
        else:
            # A leading "--" is always a flag. Never hand it to open().
            if a.startswith("--"):
                raise SystemExit(f"unknown option: {a}")
            if mode == "merge":
                merge_files.append(a)
            elif mode == "audit":
                audit_files.append(a)
            elif mode == "sanitize":
                if san_target is not None:
                    raise SystemExit("sanitize takes one file")
                san_target = a
            else:
                src = a
            i += 1

    if (aliases or negated or options) and mode != "merge":
        print("--alias, --neg, and --option apply only to merge", file=sys.stderr)
        raise SystemExit(1)

    if mode == "sanitize":
        if not san_target:
            raise SystemExit("sanitize needs a file")
        try:
            bad = sanitize_file(san_target, forbid)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"unreadable: {exc}") from exc
        if bad:
            print(json.dumps({"clean": False, "violations": bad}, indent=2))
            raise SystemExit(1)
        print(json.dumps({"clean": True, "violations": []}, indent=2))
        return

    if mode == "audit":
        if not audit_files:
            raise SystemExit("audit needs a file")
        report, failed = {}, []
        for path in audit_files:
            try:
                bad = sanitize_file(path, forbid)
            except (OSError, ValueError) as exc:
                bad = [f"unreadable: {exc}"]
            report[path] = bad
            if bad:
                failed.append(path)
        print(json.dumps({"clean": not failed, "files": report}, indent=2))
        raise SystemExit(1 if failed else 0)

    if mode == "merge":
        if not merge_files:
            raise SystemExit("merge needs a file")
        try:
            report = do_merge(
                merge_files,
                floor,
                accept,
                spread_veto,
                aliases,
                negated,
                same,
                exclusive,
                about,
                options,
            )
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"unreadable: {exc}") from exc
        print(json.dumps(report, indent=2))
        return

    try:
        if src:
            raw = _read_text(src)
        else:
            raw = sys.stdin.buffer.read().decode("utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"unreadable: {exc}") from exc
    answers = load_answers(data)

    verdicts = {}
    for qid, ans in answers.items():
        s = signal_of(ans)
        verdicts[qid] = {
            "status": band(s, floor, accept),
            "value": value_of(ans),
            "signal": _report_signal(s, floor, accept, False),
        }

    selection = None
    if prefix is not None:
        cands = {q: answers[q] for q in answers if q.startswith(prefix)}
        scored = [
            (q, float(a["noul"])) for q, a in cands.items() if a.get("type") == "noul"
        ]
        rank = {name: n for n, name in enumerate(order)} if order else {}
        above = [(q, v) for q, v in scored if v > floor]
        if above:
            above.sort(
                key=lambda kv: (
                    -kv[1],
                    rank.get(kv[0].split(prefix, 1)[-1].lstrip("_"), 10**9),
                    kv[0],
                )
            )
            margin = round(above[0][1] - above[1][1], 4) if len(above) > 1 else 1.0
            veto = margin < margin_thresh
            selection = {
                "winner": above[0][0],
                "rule": "max-noul@floor",
                "fallback_used": False,
                "margin": margin,
                "margin_veto": veto,
            }
        else:
            # Same suffix the above-floor sort uses. endswith(token) matches
            # a longer option that merely ends with those characters
            # (opt_beta endswith "a"). No --order means there is no fallback
            # name to concatenate.
            token = order[0] if order else None
            if token is None:
                winner = None
            else:
                winner = next(
                    (q for q in cands if q.split(prefix, 1)[-1].lstrip("_") == token),
                    None,
                )
            selection = {
                "winner": winner,
                "rule": "strategy-fallback",
                "fallback_used": True,
            }

    statuses = {q: v["status"] for q, v in verdicts.items()}
    pseudo = {q: {"signals": {"single": v["signal"]}} for q, v in verdicts.items()}
    divergences = check_pairs(statuses, same, exclusive, about, pseudo)

    print(
        json.dumps(
            {"verdicts": verdicts, "selection": selection, "divergences": divergences},
            indent=2,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1:])
