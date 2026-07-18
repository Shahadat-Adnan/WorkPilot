"""
OpenRouter's free-model catalog rotates — models get added, retired, or
moved to paid, sometimes without much notice. Hardcoding a ":free" model
ID in config.py and trusting it stays free indefinitely is exactly how
this project ended up with two silently-billed models a moment ago.

This checks the ACTUAL current pricing for GENERATOR_MODEL and
FALLBACK_MODEL against OpenRouter's live /api/v1/models endpoint at
startup, once, before the app takes traffic. If either model is no
longer free, the default behavior is to refuse to start rather than
silently draw down your balance — given the explicit no-budget
constraint this project is built under, a loud failure at boot is far
preferable to a quiet one on your OpenRouter invoice.

Set STRICT_FREE_ONLY=false in .env to downgrade this to a warning
instead of a startup failure, for cases where a small, known,
deliberate cost is actually acceptable.
"""

import os


def verify_free_models(model_ids: list[str]) -> None:
    import requests

    from src.logging_system import get_logger
    logger = get_logger(__name__)

    strict = os.getenv("STRICT_FREE_ONLY", "true").lower() != "false"

    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=10)
        resp.raise_for_status()
        catalog = {m["id"]: m for m in resp.json()["data"]}
    except (requests.RequestException, KeyError, ValueError) as e:
        logger.warning(
            f"Could not reach OpenRouter's live model catalog to verify "
            f"free-tier pricing ({e}). Proceeding without verification — "
            f"if pricing changed, you won't know until your OpenRouter "
            f"balance shows it."
        )
        return

    problems = []
    for model_id in model_ids:
        entry = catalog.get(model_id)
        if entry is None:
            problems.append(f"'{model_id}' was not found in OpenRouter's current catalog at all — it may have been retired or renamed.")
            continue
        prompt_price = float(entry.get("pricing", {}).get("prompt", "1"))
        completion_price = float(entry.get("pricing", {}).get("completion", "1"))
        if prompt_price != 0 or completion_price != 0:
            problems.append(
                f"'{model_id}' is NOT free right now — "
                f"${prompt_price}/token input, ${completion_price}/token output."
            )

    if not problems:
        logger.info(f"Verified free-tier pricing for: {', '.join(model_ids)}")
        return

    message = "OpenRouter pricing check failed:\n  " + "\n  ".join(problems)
    if strict:
        raise RuntimeError(
            message + "\n\nRefusing to start (STRICT_FREE_ONLY=true, the "
            "default). Pick a currently-free model from "
            "https://openrouter.ai/collections/free-models and update "
            ".env, or set STRICT_FREE_ONLY=false to proceed anyway at "
            "your own cost."
        )
    else:
        logger.warning(message + "\n(STRICT_FREE_ONLY=false — starting anyway.)")
