"""zev: TypeSafe Jev (System One) MCP server — Python edition.

Thin MCP layer over the official ``typesafe-sdk``. All HTTP transport,
auth, retries, and response typing are delegated to the SDK; this package
only adds MCP tool schemas, pre-spend budget guards, and the tagged
``[INVALID_PARAMS]`` / ``[INTERNAL_ERROR]`` error taxonomy.
"""

__version__ = "0.5.1"
