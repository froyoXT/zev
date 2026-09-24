"""Shared limits, timeouts, and server identity.

Single place for every limit so validation, budget guards, and the SDK
retry policy stay aligned. ``RETRY_TIMEOUT_S`` is the total retry budget
per call. It stays under ``MCP_CALL_TIMEOUT_S``, which stays under
``HOST_TOOL_TIMEOUT_S``. The host sets its own tool timeout; this module
only names the budget the server assumes.
"""

SERVER_NAME = "zev"
TOOL_NAME = "system_one"
LIST_MODELS_TOOL = "list_models"

# Served verbatim in the MCP initialize result. States the published
# TypeSafe contract: one-call batches, caller-chosen thresholds, backticked
# field names, code-side arithmetic and dates, no text generation, model
# pinning, and quota. The 4-call admission limit is this server's.
INSTRUCTIONS = (
    "TypeSafe Jev: send state plus a dict of typed questions; get structured "
    "answers your code branches on. Put every independent question in one "
    "call. Questions run in parallel, in isolation, against that same state. "
    "noul is the probability the answer is yes, from 0 to 1, and it has no "
    "confidence. A value near 0.5 is unsure. Threshold it in code. The "
    "worked example sets YES = 0.8 and NO = 0.2. NO < value < YES goes to "
    "a reviewer. value > YES is yes. Every other value is no, including a "
    "value equal to YES or NO. Use 0.5 when yes and no are equally easy to "
    "act on. Raise the cutoff when a false yes is expensive, and lower it "
    "when missing a yes is expensive. choice returns the selected option, "
    "a probability per option, and confidence. score returns a "
    "probability-weighted position on ordered level descriptions, a "
    "probability per level, and confidence. The score can fall between "
    "levels; do not treat it as an exact magnitude. Confidence is 0 to 1, "
    "derived from that distribution. The confidence page sends "
    "confidence < 0.5 to a person and proceeds on a high-stakes action "
    "when confidence > 0.9. The routing pattern sends confidence < 0.6 to "
    "a person and proceeds on a high-stakes action when confidence > 0.85. "
    "Do not reuse a cutoff tuned on one question type for another. If you "
    "only need the best option, take the highest probability. Phrase a "
    "noul so a high value means yes. "
    "jev-latest is the stable alias and currently selects jev-1.13.0. "
    "jev-1.13 reads literally, does not count or do date math, and leans "
    "toward the first Choice option. Those notes are for jev-1.13 only. "
    "jev-preview currently selects jev-1.14.0, released October 14, 2026, "
    "and is not the default. Aliases move. The response model field is the "
    "versioned ID; pin that ID when thresholds are tuned. "
    "Reference nested state with backticked names and send only the fields "
    "each question needs. Keep arithmetic, counting, and date math in code. "
    "Jev does not generate text. English is the language it judges best. "
    "The request always sends a model: omit it or send an empty string and "
    "jev-latest is sent. TYPESAFE_DEFAULT_MODEL does not retarget an omitted "
    "model. Choice and score instructions may be omitted. A noul needs "
    "instructions or a described true/false outcome. list_models returns "
    "aliases; a versioned ID is accepted even "
    "when it is absent from that list. Input tokens spend quota. Output "
    "tokens are free. Long context is off. Set long_context true to send "
    "TypeSafe-Danger-Zone-Long-Context and raise both the per-request and "
    "the per-question budget from 64k/32k tokens to 262k. It costs the same "
    "per token, and it is slower and less accurate, so leave it off unless "
    "the state needs it. Images and box questions are dreamer-ready: the "
    "request format can change between releases. Send an image as assets "
    "{reference: {format, data_base64}} and place that reference inside a "
    "string in state, instructions, or criteria. This server then sends "
    "TypeSafe-Danger-Zone-Images. PNG or JPEG only, at most 16 MiB decoded, "
    "width and height 256 to 1568. The API strips EXIF and does not rotate "
    "pixels; send them upright. A box question needs an image and model "
    "jev-preview or jev-1.14.0. jev-latest accepts images on noul, choice, "
    "and score. Image tokens are input tokens. There is no published "
    "image-token estimator.\n\n"
    "This server runs at most 4 system_one calls at once so each call "
    "returns inside the host timeout. A 5th fails fast with a tagged busy "
    "error; back off and retry that call. list_models does not count. "
    "Rate limits are per organization, in tokens per second and requests "
    "per second, and they are not a fixed published pair. A 429 is over "
    "the limit. A 529 is overload. Both mean back off, and the SDK retries "
    "them. One malformed question rejects "
    "the whole call before any spend. The next call's state is only the "
    "evidence that call's questions need. Leave prior answers, confidences, "
    "probabilities, and verdicts out of it."
)

QUESTION_TYPES = ("noul", "choice", "score", "box")

# Pre-spend limits. Question count is bounded by the token budgets below.
# TypeSafe does not publish a fixed question cap.
MAX_MODEL_LEN = 200
MAX_QID_LEN = 100
# Whole-request ~64k-token budget measured in chars (~4 chars/token).
BUDGET_CHARS = 64 * 1024 * 4
# Tighter ~32k-token bound on state plus the longest single question.
STATE_BUDGET_CHARS = 32 * 1024 * 4
# Both limits become 262k tokens when the caller sets long_context.
# https://docs.typesafe.ai/models#long-context
LONG_CONTEXT_BUDGET_CHARS = 262 * 1024 * 4
LONG_CONTEXT_HEADER = "TypeSafe-Danger-Zone-Long-Context"
# Images and Box stay off at the API unless this header is sent.
# https://docs.typesafe.ai/images
IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"
# Decoded file bytes. Base64 text is not charged against the char budget.
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGES_BYTES = 32 * 1024 * 1024
MAX_ASSET_REF_BYTES = 1024
MAX_ASSET_REFS_BYTES = 65536
IMAGE_FORMATS = ("png", "jpg", "jpeg")
# API request rule: at most 64 nested object/array levels in each of
# state, instructions, and criteria.
MAX_NESTING = 64
MAX_CHOICE_OPTIONS = 255
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10

# Minimum tool timeout the host should allow, in seconds. This server does
# not read a host config file. Set the host at or above this value.
HOST_TOOL_TIMEOUT_S = 30.0

# Total SDK retry budget per upstream call (attempts plus delays), in
# seconds. Must stay under MCP_CALL_TIMEOUT_S.
RETRY_TIMEOUT_S = 20.0

# httpx runs these one after another: pool, connect, write, then read.
# The retry budget does not cancel the attempt in flight, so the sum is
# RETRY_TIMEOUT_S. Read stays at the SDK's 10s wait for a response. The
# other phases are shorter so a stuck pool, handshake, or upload cannot
# each add another 10s.
HTTP_POOL_TIMEOUT_S = 1.0
HTTP_CONNECT_TIMEOUT_S = 5.0
HTTP_WRITE_TIMEOUT_S = 4.0
HTTP_READ_TIMEOUT_S = 10.0

# MCP-layer deadline for one tool call (lock-free queue wait excluded —
# there is none — plus worker thread plus upstream), in seconds. Enforced
# in server.py around the worker-thread await so the server answers before
# HOST_TOOL_TIMEOUT_S with a tagged error instead of an untagged host kill.
MCP_CALL_TIMEOUT_S = 25.0

if not RETRY_TIMEOUT_S < MCP_CALL_TIMEOUT_S < HOST_TOOL_TIMEOUT_S:
    raise RuntimeError(
        "RETRY_TIMEOUT_S, MCP_CALL_TIMEOUT_S, and HOST_TOOL_TIMEOUT_S "
        "must increase in that order"
    )

# Admission bound on concurrent system_one calls. Each call can spend
# input-token quota — including calls later abandoned at the deadline
# (upstream may still complete) — so size guards alone cannot bound spend
# rate. When saturated the server fails fast with a tagged busy
# [INTERNAL_ERROR] (back off and retry) instead of queueing outside every
# timeout budget. list_models is exempt: it spends no inference quota.
MAX_CONCURRENT_SYSTEM_ONE = 4
