# zev

TypeSafe Jev (System One) MCP server over stdio, on the official
`typesafe-sdk`. Send state and typed questions (`noul`, `choice`, `score`,
`box`); get `{model, answers, usage}`. Jev does not generate text.

Personal use only. See [LICENSE](LICENSE). Copyright (c) 2026 Akash
Upadhyay. All rights reserved.

## Contract

Follow the current TypeSafe docs and `typesafe-sdk` 0.7.x before changing
questions, models, headers, budgets, or errors. Checked 2026-10-15 against
[introduction](https://docs.typesafe.ai/introduction),
[models](https://docs.typesafe.ai/models),
[API](https://docs.typesafe.ai/api),
[primitives](https://docs.typesafe.ai/primitives),
[images](https://docs.typesafe.ai/images),
[cookbooks](https://docs.typesafe.ai/cookbooks),
and the [Python SDK](https://docs.typesafe.ai/sdk/python).
`jev-latest` is the default and currently selects `jev-1.13.0`.
`jev-preview` currently selects `jev-1.14.0`. Where the HTTP prose and the
SDK disagree, this server follows the SDK.

## Tools

`system_one(state, questions, model="", long_context=false, assets=null)`
judges one state. An omitted model is sent as `jev-latest`. `long_context`
sends `TypeSafe-Danger-Zone-Long-Context` and raises both text budgets to
262k tokens. `assets` maps a reference to `{format, data_base64}` (`png`,
`jpg`, or `jpeg`) and sends `TypeSafe-Danger-Zone-Images`. Place the
reference inside a string. Box needs an image and `jev-preview` or
`jev-1.14.0`. At most 4 calls run at once.

`list_models()` lists names this account can use and spends no inference
quota. Pin the versioned id from a response when thresholds are tuned.

Threshold answers in your code. The worked noul bands are `YES = 0.8` and
`NO = 0.2`. `scripts/arbitrate.py` applies those bands locally.

## Run

Requires Python 3.10 or newer.

```powershell
uv sync
uv run python -m pytest -q
uv run python -m zev
```

Set `TYPESAFE_API_KEY` in the environment of the process. That value is
not read from any file in this tree. `TYPESAFE_BASE_URL` defaults to the
official API; any other base URL is sent uncompressed. Leave
`TYPESAFE_LOG_LEVEL` unset so request bodies stay out of logs.

The host tool timeout must be longer than `MCP_CALL_TIMEOUT_S` in
`zev/config.py`. Limits, headers, and the retry budget are named there.
