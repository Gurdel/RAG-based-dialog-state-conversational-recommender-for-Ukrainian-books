import json
import os
from typing import Any


def debug_enabled() -> bool:
    return os.getenv(
        "RAG_DEBUG",
        "0",
    ).casefold() in {
        "1",
        "true",
        "yes",
        "on",
    }


def compact_data(value: Any):
    if hasattr(value, "model_dump"):
        value = value.model_dump()

    if isinstance(value, dict):
        compact = {}
        for key, item in value.items():
            compact_item = compact_data(item)
            if (
                compact_item is None
                or compact_item == ""
                or compact_item is False
                or compact_item == []
                or compact_item == {}
            ):
                continue
            compact[key] = compact_item
        return compact

    if isinstance(value, (list, tuple)):
        return [
            compact_data(item)
            for item in value
        ]

    return value


def debug_print(
    stage: str,
    data: Any,
):
    if not debug_enabled():
        return

    print(
        f"[DEBUG:{stage}] "
        + json.dumps(
            compact_data(data),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def debug_event(
    stage: str,
    message: str,
):
    if debug_enabled():
        print(
            f"[DEBUG:{stage}] {message}"
        )
