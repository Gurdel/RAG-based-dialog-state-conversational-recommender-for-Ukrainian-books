import argparse
import json
from pathlib import Path
from typing import Any

from RAG.evaluation_experiment.common import (
    RESULTS_DIR,
    nlu_constraint_confusion,
)


DEFAULT_INPUT = RESULTS_DIR / "e2e_results.jsonl"
DEFAULT_OUTPUT = RESULTS_DIR / "e2e_failed_comparison.txt"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_failed(row: dict[str, Any]) -> bool:
    return bool(
        row.get("error")
        or row.get("nlu_pass") is False
        or row.get("dm_pass") is False
        or row.get("recommendation_pass") is False
    )


def non_empty_dict(data: dict[str, Any]) -> dict[str, Any]:
    compact = {}
    for key, value in data.items():
        if value in (None, [], {}, ""):
            continue
        compact[key] = value
    return compact


def compact_nlu(frame: dict[str, Any]) -> dict[str, Any]:
    constraints = non_empty_dict(frame.get("structured_constraints", {}))
    semantic = non_empty_dict(frame.get("semantic_query", {}))
    unresolved = non_empty_dict(frame.get("unresolved_entities", {}))

    compact = {
        "intent": frame.get("intent"),
        "books": frame.get("books") or [],
        "requested_count": frame.get("requested_count"),
    }
    if constraints:
        compact["structured_constraints"] = constraints
    if semantic:
        compact["semantic_query"] = semantic
    if unresolved:
        compact["unresolved_entities"] = unresolved

    return non_empty_dict(compact)


def compact_dm(frame: dict[str, Any]) -> dict[str, Any]:
    recommendation_ids = frame.get("recommendation_ids") or []
    compact = {
        "action": frame.get("action"),
        "message": frame.get("message"),
        "retrieval_type": frame.get("retrieval_type"),
        "reason": frame.get("reason"),
        "total_found": frame.get("total_found"),
        "requested_count": frame.get("requested_count"),
        "too_many_results": frame.get("too_many_results"),
        "recommendation_count": len(recommendation_ids),
        "recommendation_ids_preview": recommendation_ids[:5],
        "pending_action": frame.get("pending_action"),
        "pending_slots": frame.get("pending_slots") or [],
        "pending_candidates": frame.get("pending_candidates") or {},
    }

    payload = frame.get("payload") or {}
    if payload.get("unresolved_entities"):
        compact["payload.unresolved_entities"] = payload["unresolved_entities"]
    if payload.get("books"):
        compact["payload.books_count"] = len(payload["books"])
        compact["payload.books_preview"] = [
            book.get("name")
            for book in payload["books"][:3]
        ]
    if payload.get("authors"):
        compact["payload.authors_count"] = len(payload["authors"])
        compact["payload.authors_preview"] = [
            author.get("name")
            for author in payload["authors"][:3]
        ]

    return non_empty_dict(compact)


def json_block(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def compact_confusion(confusion: dict[str, Any]) -> dict[str, Any]:
    total = confusion.get("total", {})
    return {
        "tp": total.get("tp", 0),
        "tn": total.get("tn", 0),
        "fp": total.get("fp", 0),
        "fn": total.get("fn", 0),
        "precision": total.get("precision"),
        "recall": total.get("recall"),
        "f1": total.get("f1"),
        "accuracy": total.get("accuracy"),
    }


def failed_constraint_fields(
    confusion: dict[str, Any],
) -> dict[str, Any]:
    failed = {}
    for path, counts in confusion.get("by_field", {}).items():
        if counts.get("fp", 0) or counts.get("fn", 0):
            failed[path] = counts
    return failed


def excerpt(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n...[truncated]"


def build_failed_report(
    rows: list[dict[str, Any]],
    nlg_chars: int = 1200,
    mode: str = "E2E",
) -> str:
    failed_rows = [row for row in rows if is_failed(row)]
    total = len(rows)
    failed = len(failed_rows)

    lines = [
        f"FAILED {mode} SCENARIOS",
        f"Total turns: {total}",
        f"Failed turns: {failed}",
        f"Passed turns: {total - failed}",
        "",
    ]

    if not failed_rows:
        lines.append(
            f"No failed {mode} turns found."
        )
        return "\n".join(lines)

    current_scenario = None
    for row in failed_rows:
        scenario_key = (row["scenario_id"], row["scenario_name"])
        if scenario_key != current_scenario:
            current_scenario = scenario_key
            lines.append("=" * 88)
            lines.append(f"SCENARIO {row['scenario_name']}")
            lines.append(f"ID: {row['scenario_id']}")
            lines.append("")

        lines.append(f"> TURN {row['turn_index']}")
        lines.append(f"User: {row['user']}")
        lines.append("")

        if row.get("error"):
            lines.append("Runtime error:")
            lines.append(row["error"])
            lines.append("")

        if row.get("nlu_pass") is False:
            confusion = row.get("nlu_constraint_confusion")
            if not confusion:
                confusion = nlu_constraint_confusion(
                    row.get("expected_nlu", {}),
                    row.get("actual_nlu", {}),
                )

            lines.append("NLU comparison: FAILED")
            lines.append("NLU failure paths:")
            for failure in row.get("nlu_failures", []):
                lines.append(
                    f"- {failure['path']}: expected {failure.get('expected')!r}, "
                    f"actual {failure.get('actual')!r}"
                )
            lines.append("")
            lines.append("Expected NLU summary:")
            lines.append(json_block(compact_nlu(row.get("expected_nlu", {}))))
            lines.append("")
            lines.append("Actual NLU summary:")
            lines.append(json_block(compact_nlu(row.get("actual_nlu", {}))))
            lines.append("")
            lines.append("NLU constraint metrics for this turn:")
            lines.append(json_block(compact_confusion(confusion)))
            lines.append("")
            failed_fields = failed_constraint_fields(confusion)
            if failed_fields:
                lines.append("NLU constraint fields with FP/FN:")
                lines.append(json_block(failed_fields))
                lines.append("")

        if row.get("dm_pass") is False:
            lines.append("DM comparison: FAILED")
            lines.append("DM failure paths:")
            for failure in row.get("dm_failures", []):
                lines.append(
                    f"- {failure['path']}: expected {failure.get('expected')!r}, "
                    f"actual {failure.get('actual')!r}"
                )
            lines.append("")

        if row.get("recommendation_pass") is False:
            lines.append("Recommendation comparison: FAILED")
            lines.append("Recommendation failure paths:")
            for failure in row.get("recommendation_failures", []):
                lines.append(
                    f"- {failure['path']}: expected {failure.get('expected')!r}, "
                    f"actual {failure.get('actual')!r}"
                )
            lines.append("")
            lines.append("Expected DM summary:")
            lines.append(json_block(row.get("expected_dm", {})))
            lines.append("")
            lines.append("Actual DM summary:")
            lines.append(json_block(compact_dm(row.get("actual_dm", {}))))
            lines.append("")

        lines.append("NLG output excerpt:")
        lines.append(excerpt(row.get("nlg_output") or "", nlg_chars))
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print and save a human-readable comparison for failed E2E turns."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to e2e_results.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path where the failed comparison report should be written.",
    )
    parser.add_argument(
        "--nlg-chars",
        type=int,
        default=1200,
        help="Maximum NLG characters to include per failed turn.",
    )
    parser.add_argument(
        "--no-print",
        action="store_true",
        help="Write the report without printing it to stdout.",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    report = build_failed_report(rows, nlg_chars=args.nlg_chars)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")

    if not args.no_print:
        print(report)


if __name__ == "__main__":
    main()
