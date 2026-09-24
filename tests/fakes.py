"""Shared hermetic fakes shaped like the typesafe-sdk client (no network)."""

from __future__ import annotations


class FakeModels:
    def __init__(self, payload=None, error=None, seen=None):
        self.payload = payload
        self.error = error
        self.seen = seen if seen is not None else []

    def list(self):
        self.seen.append("list")
        if self.error is not None:
            raise self.error
        return self.payload


class FakeClient:
    """Context manager yielding .system_one() + .models.list()."""

    def __init__(
        self,
        response=None,
        error=None,
        models_payload=None,
        models_error=None,
        seen=None,
    ):
        self.response = response
        self.error = error
        self.seen = seen if seen is not None else []
        self.models = FakeModels(models_payload, models_error, self.seen)

    def system_one(self, *, state, questions, model=None, **extra):
        item = {"state": state, "questions": questions, "model": model}
        if extra:
            item.update(extra)
        self.seen.append(item)
        if self.error is not None:
            raise self.error
        return self.response

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def noul_body(**extra_answers):
    body = {
        "model": "jev-x",
        "answers": {"q": {"type": "noul", "noul": 0.1}},
        "usage": {"input_tokens": 1},
    }
    body["answers"].update(extra_answers)
    return body
