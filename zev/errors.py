"""Tagged MCP errors.

MCP surfaces tool failures as ``isError`` text, so the ``[INVALID_PARAMS]``
/ ``[INTERNAL_ERROR]`` tag is the retry signal: invalid params means fix
the request, internal means retry/back off. Messages are wire contract —
do not reword them.
"""

from .config import LIST_MODELS_TOOL, TOOL_NAME

INVALID_PARAMS = "[INVALID_PARAMS]"
INTERNAL_ERROR = "[INTERNAL_ERROR]"


class McpError(Exception):
    """A tool failure attributed to the calling tool.

    ``detail`` is machine-readable context for server-side logs only — it
    never appears in ``str(exc)`` (the client-visible wire text), so tests
    asserting message substrings are unaffected. It carries no
    state/question values, only rule names, statuses, and sanitized ids.
    """

    def __init__(self, code: str, message: str, tool: str, detail: str = "") -> None:
        self.code = code
        self.tool = tool
        self.detail = detail
        super().__init__(f"Error executing tool {tool}: {code} {message}")

    @property
    def message(self) -> str:
        return str(self)


def fail(code: str, message: str, tool: str, detail: str = "") -> McpError:
    return McpError(code, message, tool, detail)


def fail_system_one(code: str, message: str, detail: str = "") -> McpError:
    return McpError(code, message, TOOL_NAME, detail)


def fail_list_models(code: str, message: str, detail: str = "") -> McpError:
    return McpError(code, message, LIST_MODELS_TOOL, detail)
