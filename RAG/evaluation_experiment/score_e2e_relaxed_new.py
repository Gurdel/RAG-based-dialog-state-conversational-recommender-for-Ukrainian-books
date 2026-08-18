import argparse
import json
from pathlib import Path
from typing import Any

from RAG.evaluation_experiment.common import (
    NLU_CONSTRAINT_METRIC_PATHS,
    RESULTS_DIR,
    get_path,
    nlu_constraint_confusion,
    normalize_nlu_frame,
    subset_compare,
    summarize,
    write_jsonl,
)
from RAG.evaluation_experiment.report_failed_e2e import build_failed_report
from RAG.evaluation_experiment.score_e2e_relaxed import (
    build_relaxed_rows,
    semantic_text_matches,
    values_match_relaxed,
)


DEFAULT_INPUT = RESULTS_DIR / "e2e_results.jsonl"
DEFAULT_RESULTS = RESULTS_DIR / "e2e_relaxed_new_results.jsonl"
DEFAULT_SUMMARY = RESULTS_DIR / "e2e_relaxed_new_summary.json"
DEFAULT_FAILED = RESULTS_DIR / "e2e_relaxed_new_failed_comparison.txt"
DEFAULT_COMPARISON = (
    RESULTS_DIR
    / "e2e_strict_relaxed_relaxed_new_comparison.txt"
)


def set_path(data: dict[str, Any], dotted_path: str, value: Any) -> None:
    current = data
    parts = dotted_path.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def list_values_equivalent(expected: list[Any], actual: list[Any]) -> bool:
    if len(expected) != len(actual):
        return False

    unmatched = list(actual)
    for expected_value in expected:
        match_index = next(
            (
                index
                for index, actual_value in enumerate(unmatched)
                if values_match_relaxed(expected_value, actual_value)
            ),
            None,
        )
        if match_index is None:
            return False
        unmatched.pop(match_index)
    return True


def is_acceptable_nlu_difference(failure: dict[str, Any]) -> bool:
    path = failure["path"]
    expected = failure.get("expected")
    actual = failure.get("actual")

    if path == "semantic_query.text":
        return semantic_text_matches(expected, actual)

    if isinstance(expected, list) and isinstance(actual, list):
        return list_values_equivalent(expected, actual)

    if isinstance(expected, str) and isinstance(actual, str):
        if path == "intent":
            return False
        return values_match_relaxed(expected, actual)

    return False


def strict_user_visible_nlu_failures(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        failure
        for failure in subset_compare(expected, actual)
        if not is_acceptable_nlu_difference(failure)
    ]


def metric_actual_frame(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> dict[str, Any]:
    adjusted = json.loads(json.dumps(actual, ensure_ascii=False))
    for path in NLU_CONSTRAINT_METRIC_PATHS:
        expected_value = get_path(expected, path)
        actual_value = get_path(actual, path)
        matches = (
            semantic_text_matches(expected_value, actual_value)
            if path == "semantic_query.text"
            else (
                list_values_equivalent(expected_value, actual_value)
                if isinstance(expected_value, list)
                and isinstance(actual_value, list)
                else values_match_relaxed(expected_value, actual_value)
            )
        )
        if matches:
            set_path(adjusted, path, expected_value)
    return adjusted


def build_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evaluated = []
    for row in rows:
        expected = normalize_nlu_frame(
            row.get("expected_nlu", {}),
            row.get("user", ""),
        )
        source = row.get("actual_nlu", {})
        actual = (
            normalize_nlu_frame(source, row.get("user", ""))
            if source.get("intent")
            else {}
        )
        nlu_failures = strict_user_visible_nlu_failures(
            expected,
            actual,
        )
        dm_failures = subset_compare(
            row.get("expected_dm", {}),
            row.get("actual_dm", {}),
        )
        evaluated.append(
            {
                **row,
                "mode": "real_nlu_relaxed_new_scoring",
                "expected_nlu": expected,
                "actual_nlu": actual,
                "strict_nlu_pass": row.get("nlu_pass"),
                "strict_dm_pass": row.get("dm_pass"),
                "strict_nlu_failures": row.get("nlu_failures", []),
                "strict_dm_failures": row.get("dm_failures", []),
                "nlu_pass": not nlu_failures,
                "nlu_failures": nlu_failures,
                "dm_pass": not dm_failures,
                "dm_failures": dm_failures,
                "nlu_constraint_confusion": nlu_constraint_confusion(
                    expected,
                    metric_actual_frame(expected, actual),
                ),
            }
        )
    return evaluated


def failed_turn_count(rows: list[dict[str, Any]]) -> int:
    return sum(
        1
        for row in rows
        if (
            row.get("error")
            or row.get("nlu_pass") is False
            or row.get("dm_pass") is False
            or row.get("recommendation_pass") is False
        )
    )


def build_comparison(
    strict_rows: list[dict[str, Any]],
    relaxed_rows: list[dict[str, Any]],
    relaxed_new_rows: list[dict[str, Any]],
) -> str:
    summaries = {
        "Strict": summarize(strict_rows),
        "Relaxed": summarize(relaxed_rows),
        "Relaxed new": summarize(relaxed_new_rows),
    }
    lines = [
        "STRICT / RELAXED / RELAXED_NEW E2E COMPARISON",
        "",
        "| Metric | Strict | Relaxed | Relaxed new |",
        "|---|---:|---:|---:|",
        (
            f"| Failed turns | {failed_turn_count(strict_rows)} | "
            f"{failed_turn_count(relaxed_rows)} | "
            f"{failed_turn_count(relaxed_new_rows)} |"
        ),
    ]
    for label, key in (
        ("NLU exact accuracy", "nlu_exact_accuracy"),
        ("DM subset accuracy", "dm_subset_accuracy"),
        (
            "Recommendation assertion accuracy",
            "recommendation_assertion_accuracy",
        ),
    ):
        values = [
            summaries[name].get(key)
            for name in ("Strict", "Relaxed", "Relaxed new")
        ]
        rendered = [
            "n/a" if value is None else f"{value:.3f}"
            for value in values
        ]
        lines.append(
            f"| {label} | {rendered[0]} | {rendered[1]} | {rendered[2]} |"
        )

    lines.extend(
        [
            "",
            "Relaxed new accepts semantic paraphrases and inflection aliases, ",
            "but keeps exact intents, complete slots, unresolved entities, DM ",
            "actions, retrieval routes, counts, and pending state.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score E2E results with semantic/inflection tolerance while "
            "preserving exact intents, slots, actions, routes, and pending state."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--failed", type=Path, default=DEFAULT_FAILED)
    parser.add_argument(
        "--comparison",
        type=Path,
        default=DEFAULT_COMPARISON,
    )
    parser.add_argument(
        "--output-prefix",
        help=(
            "Convenience prefix inside the results directory; overrides "
            "--results, --summary, and --failed."
        ),
    )
    args = parser.parse_args()

    if args.output_prefix:
        args.results = (
            RESULTS_DIR
            / f"{args.output_prefix}_relaxed_new_results.jsonl"
        )
        args.summary = (
            RESULTS_DIR
            / f"{args.output_prefix}_relaxed_new_summary.json"
        )
        args.failed = (
            RESULTS_DIR
            / f"{args.output_prefix}_relaxed_new_failed_comparison.txt"
        )
        args.comparison = (
            RESULTS_DIR
            / f"{args.output_prefix}_strict_relaxed_relaxed_new_comparison.txt"
        )

    strict_rows = load_jsonl(args.input)
    relaxed_rows = build_relaxed_rows(strict_rows)
    rows = build_rows(strict_rows)
    summary = summarize(rows)
    write_jsonl(args.results, rows)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.failed.write_text(
        build_failed_report(rows),
        encoding="utf-8",
    )
    args.comparison.write_text(
        build_comparison(strict_rows, relaxed_rows, rows),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
