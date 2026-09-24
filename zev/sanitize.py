"""Question-id cleanup for logs and messages.

Mirrors zevimpl's ``sanitize.rs``: collapse whitespace runs to one space,
trim, delete control chars, cap at 50 chars (codepoints, not bytes).

Note: collapsing means distinct raw ids can sanitize identically
(``"a  b"`` vs ``"a b"``). Sanitized ids are for logs/messages only —
request/response matching always uses raw ids, so this aliasing never
affects behavior, only log readability.
"""


def sanitize_qid(qid: str) -> str:
    # Explicit codepoint list is deliberate, not redundant: str.isspace()
    # already covers these on current Pythons, but spelling them out guards
    # the collapse rule against version/locale differences in isspace().
    collapsed: list[str] = []
    in_ws = False
    for ch in qid:
        is_ws = ch.isspace() or ch in ("\x1c", "\x1d", "\x1e", "\x1f", "\x85")
        if is_ws:
            if collapsed:
                in_ws = True
            continue
        if in_ws:
            collapsed.append(" ")
            in_ws = False
        collapsed.append(ch)
    trimmed = "".join(collapsed).strip()
    cleaned = "".join(
        c for c in trimmed if not (0x00 <= ord(c) <= 0x1F or 0x7F <= ord(c) <= 0x9F)
    )
    return "".join(list(cleaned)[:50])
