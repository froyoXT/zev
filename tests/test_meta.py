"""Packaging invariants: single-sourced version, dependency bounds."""

from importlib.metadata import requires, version
from pathlib import Path

import zev
import zev.config


def _project_version(path: Path) -> str:
    """Read ``[project].version`` without tomllib.

    tomllib arrived in 3.11. This test is collected on the 3.10 CI job, so
    a top-level ``import tomllib`` fails before any test runs.
    """
    section = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]") and "=" not in stripped:
            section = stripped[1:-1].strip()
            continue
        if section != "project":
            continue
        key, sep, raw = stripped.partition("=")
        if sep and key.strip() == "version":
            value = raw.split("#", 1)[0].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                return value[1:-1]
            return value
    raise AssertionError(f"project.version missing from {path.name}")


def test_version_single_sourced():
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    assert zev.__version__ == _project_version(pyproject)
    assert zev.__version__ == version("zev")


def test_instructions_document_the_published_contract():
    # The initialize text is what a caller sees. These phrases are the
    # published TypeSafe rules, plus this server's admission limit.
    text = zev.config.INSTRUCTIONS
    assert "YES = 0.8" in text
    assert "NO = 0.2" in text
    assert "NO < value < YES" in text
    assert "value > YES" in text
    assert "confidence < 0.5" in text
    assert "confidence > 0.9" in text
    assert "confidence < 0.6" in text
    assert "confidence > 0.85" in text
    assert "backticked" in text
    assert "jev-latest" in text
    assert "jev-1.13.0" in text
    assert "jev-preview" in text
    assert "jev-1.14.0" in text
    assert "does not generate text" in text
    assert "4 system_one calls" in text
    assert "per organization" in text
    assert "dreamer-ready" in text
    assert "TypeSafe-Danger-Zone-Long-Context" in text
    assert "TypeSafe-Danger-Zone-Images" in text
    assert "does not send them" not in text
    assert "100k tokens per second" not in text


def test_dependency_ranges_exclude_incompatible_generations():
    reqs = requires("zev")
    assert "mcp<3,>=2" in reqs
    sdk = next(req for req in reqs if req.startswith("typesafe-sdk"))
    assert "zstd" in sdk
    assert "0.7.5" in sdk
    assert "<0.8" in sdk
