"""Explain standalone NLU failures using cached raw LLM stage outputs."""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

from RAG.evaluation_experiment.common import get_path, normalize_nlu_frame
from RAG.evaluation_experiment.score_e2e_relaxed import (
    semantic_text_matches,
    values_match_relaxed,
)
from RAG.evaluation_experiment.score_e2e_relaxed_new import (
    is_acceptable_nlu_difference,
    list_values_equivalent,
    strict_user_visible_nlu_failures,
)
from RAG.evaluation_experiment.validate_gold_alignment import (
    value_is_supported,
)


NLU_TEST_DIR = Path(__file__).resolve().parent
DEFAULT_PROCESSED = (
    NLU_TEST_DIR
    / "results"
    / "luna_v2_cached_fix_1000_seed_6084"
    / "nlu_processed_log.jsonl"
)
DEFAULT_CACHE = NLU_TEST_DIR / "cache" / "luna_v2_responses.jsonl"

ENTITY_PATHS = {
    "structured_constraints.authors": "authors",
    "structured_constraints.categories": "categories",
    "structured_constraints.series": "series",
    "structured_constraints.publishers": "publishers",
    "structured_constraints.languages": "languages",
    "structured_constraints.periods": "periods",
    "structured_constraints.types": "types",
    "books": "books",
    "unresolved_entities.authors": "authors",
    "unresolved_entities.books": "books",
    "unresolved_entities.categories": "categories",
    "unresolved_entities.series": "series",
    "unresolved_entities.publishers": "publishers",
    "unresolved_entities.languages": "languages",
    "unresolved_entities.periods": "periods",
    "unresolved_entities.types": "types",
}

MENTION_FIELDS = {
    "authors": "possible_authors",
    "books": "possible_books",
    "categories": "possible_categories",
    "series": "possible_series",
    "publishers": "possible_publishers",
    "languages": "possible_languages",
    "periods": "possible_periods",
    "types": "possible_types",
}

CAUSE_LABELS = {
    "gold_review": "Gold requires manual review",
    "cross_field_semantic_review": "Potential acceptable cross-field meaning",
    "validator_or_postprocessing": "Validator/local post-processing",
    "mention_extractor": "Mention Extractor",
    "candidate_retrieval_or_fuzzy": "Candidate retrieval / fuzzy matching",
    "nlu_llm": "Main NLU LLM",
    "unclassified": "Unclassified",
}

PRIMARY_PRIORITY = (
    "gold_review",
    "cross_field_semantic_review",
    "validator_or_postprocessing",
    "mention_extractor",
    "candidate_retrieval_or_fuzzy",
    "nlu_llm",
    "unclassified",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Classify relaxed-new NLU failures using raw cached Mention "
            "Extractor and NLU responses."
        )
    )
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to failure_analysis next to the processed log.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_cache(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for record in load_jsonl(path):
        utterance = record.get("utterance")
        stage = record.get("stage")
        if isinstance(utterance, str) and isinstance(stage, str):
            records[(utterance, stage)] = record
    return records


def parse_cached_json(record: dict[str, Any] | None) -> tuple[dict, str | None]:
    if not record:
        return {}, "missing cache record"
    content = record.get("response", {}).get("content")
    if not isinstance(content, str):
        return {}, "missing response content"
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        return {}, f"invalid JSON: {exc}"
    if not isinstance(value, dict):
        return {}, "response JSON is not an object"
    return value, None


def extract_candidate_snapshot(record: dict[str, Any] | None) -> dict:
    if not record:
        return {}
    messages = record.get("request", {}).get("messages", [])
    system_prompt = next(
        (
            message.get("content", "")
            for message in messages
            if message.get("role") == "system"
        ),
        "",
    )
    start_marker = (
        "КАНДИДАТИ МЕТАДАНИХ, ЗГРУПОВАНІ ЗА ПОЛЕМ І ЯВНОЮ ЗГАДКОЮ"
    )
    end_marker = "КОМПАКТНИЙ КОНТЕКСТ ДІАЛОГУ:"
    if start_marker not in system_prompt or end_marker not in system_prompt:
        return {}
    section = system_prompt.split(start_marker, 1)[1]
    section = section.split(end_marker, 1)[0]
    lines = [
        line.strip()
        for line in section.splitlines()
        if line.strip() and not line.strip().startswith(("(", "---"))
    ]
    if not lines:
        return {}
    try:
        parsed = ast.literal_eval("\n".join(lines))
    except (SyntaxError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def values_equivalent(path: str, expected: Any, actual: Any) -> bool:
    if expected == actual:
        return True
    return is_acceptable_nlu_difference(
        {"path": path, "expected": expected, "actual": actual}
    )


def as_values(value: Any) -> list[Any]:
    if value in (None, "", [], {}):
        return []
    return value if isinstance(value, list) else [value]


def audit_field(path: str) -> str:
    if path.startswith("unresolved_entities."):
        return "unresolved_" + path.rsplit(".", 1)[-1]
    if path.startswith("structured_constraints."):
        return path.rsplit(".", 1)[-1]
    return path


def supported_values(path: str, value: Any, utterance: str) -> list[Any]:
    field = audit_field(path)
    return [
        item
        for item in as_values(value)
        if value_is_supported(field, item, utterance)
    ]


def mention_supports(
    path: str,
    expected: Any,
    mention_output: dict,
) -> bool:
    entity_field = ENTITY_PATHS.get(path)
    if entity_field is None:
        return False
    mention_field = MENTION_FIELDS[entity_field]
    mention_text = " ".join(mention_output.get(mention_field, []) or [])
    if not mention_text:
        return False
    field = audit_field(path)
    return all(
        value_is_supported(field, value, mention_text)
        for value in as_values(expected)
    )


def flatten_candidate_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [
            nested
            for item in value
            for nested in flatten_candidate_values(item)
        ]
    if isinstance(value, dict):
        return [
            nested
            for item in value.values()
            for nested in flatten_candidate_values(item)
        ]
    return []


def candidates_support(
    path: str,
    expected: Any,
    candidate_snapshot: dict,
) -> bool:
    entity_field = ENTITY_PATHS.get(path)
    if entity_field is None:
        return False
    candidates = flatten_candidate_values(
        candidate_snapshot.get(entity_field, [])
    )
    return all(
        any(values_match_relaxed(value, candidate) for candidate in candidates)
        for value in as_values(expected)
    )


def cross_field_semantic_match(
    failure: dict,
    expected: dict,
    actual: dict,
) -> bool:
    path = failure["path"]
    expected_value = failure.get("expected")
    actual_value = failure.get("actual")
    if path == "semantic_query.text" and expected_value:
        actual_categories = get_path(
            actual,
            "structured_constraints.categories",
        ) or []
        return semantic_text_matches(
            str(expected_value),
            " ".join(actual_categories),
        )
    if path == "structured_constraints.categories" and expected_value:
        actual_semantic = get_path(actual, "semantic_query.text")
        if actual_semantic:
            return semantic_text_matches(
                " ".join(as_values(expected_value)),
                actual_semantic,
            )
    cross_fields = {
        "structured_constraints.authors": (
            "structured_constraints.series",
            "books",
        ),
        "structured_constraints.categories": (
            "structured_constraints.series",
            "semantic_query.text",
        ),
        "structured_constraints.series": (
            "structured_constraints.authors",
            "structured_constraints.categories",
            "books",
        ),
        "structured_constraints.languages": (
            "structured_constraints.categories",
            "structured_constraints.series",
            "books",
        ),
    }
    if path in cross_fields:
        compare_from_expected = bool(as_values(expected_value))
        source_values = (
            as_values(expected_value)
            if compare_from_expected
            else as_values(actual_value)
        )
        other_frame = actual if compare_from_expected else expected
        other_values = [
            value
            for other_path in cross_fields[path]
            for value in as_values(get_path(other_frame, other_path))
        ]
        return any(
            values_match_relaxed(str(value), str(other_value))
            or value_is_supported(
                audit_field(path),
                value,
                str(other_value),
            )
            for value in source_values
            for other_value in other_values
        )
    return False


def expected_unresolved_for_path(path: str, expected: dict) -> list[Any]:
    if path == "books":
        field = "books"
    elif path.startswith("structured_constraints."):
        field = path.rsplit(".", 1)[-1]
    else:
        return []
    return as_values(get_path(expected, f"unresolved_entities.{field}"))


def looks_like_book_title_slot_leakage(
    path: str,
    actual_value: Any,
    expected: dict,
) -> bool:
    if path not in {
        "structured_constraints.authors",
        "structured_constraints.categories",
        "structured_constraints.series",
        "structured_constraints.publishers",
        "structured_constraints.languages",
    }:
        return False
    expected_books = expected.get("books", []) or []
    field = audit_field(path)
    return bool(expected_books) and all(
        any(
            value_is_supported(field, value, book)
            for book in expected_books
        )
        for value in as_values(actual_value)
    )


def classify_failure(
    failure: dict,
    *,
    utterance: str,
    expected: dict,
    actual: dict,
    raw_nlu: dict,
    mention_output: dict,
    candidates: dict,
) -> dict[str, Any]:
    path = failure["path"]
    expected_value = failure.get("expected")
    actual_value = failure.get("actual")
    raw_value = get_path(raw_nlu, path)
    expected_items = as_values(expected_value)
    actual_items = as_values(actual_value)

    if values_equivalent(path, expected_value, raw_value):
        return {
            "cause": "validator_or_postprocessing",
            "confidence": "high",
            "evidence": (
                "Raw NLU matched gold for this path, but the final validated "
                "frame does not."
            ),
            "raw_value": raw_value,
        }

    if path == "intent":
        return {
            "cause": "nlu_llm",
            "confidence": "high",
            "evidence": "Mention Extractor does not decide intent.",
            "raw_value": raw_value,
        }

    unsupported_expected = [
        value
        for value in expected_items
        if value not in supported_values(path, value, utterance)
    ]
    grounded_actual = supported_values(path, actual_value, utterance)

    if unsupported_expected:
        return {
            "cause": "gold_review",
            "confidence": "medium",
            "evidence": (
                "Expected value is not lexically/conceptually supported by "
                "the standalone utterance."
            ),
            "unsupported_expected": unsupported_expected,
        }

    if cross_field_semantic_match(failure, expected, actual):
        return {
            "cause": "cross_field_semantic_review",
            "confidence": "medium",
            "evidence": (
                "Expected meaning appears in another current-schema field."
            ),
        }

    if (
        not expected_items
        and actual_items
        and expected_unresolved_for_path(path, expected)
    ):
        return {
            "cause": (
                "validator_or_postprocessing"
                if raw_value != actual_value
                else "nlu_llm"
            ),
            "confidence": "high",
            "evidence": (
                "Gold deliberately keeps this slot unresolved, but the "
                "system selected a catalog value."
            ),
            "raw_value": raw_value,
        }

    if (
        not expected_items
        and actual_items
        and looks_like_book_title_slot_leakage(
            path,
            actual_value,
            expected,
        )
    ):
        return {
            "cause": (
                "validator_or_postprocessing"
                if raw_value != actual_value
                else "nlu_llm"
            ),
            "confidence": "high",
            "evidence": (
                "The extra slot value is already part of an expected book "
                "title rather than an independent constraint."
            ),
            "raw_value": raw_value,
        }

    if (
        not expected_items
        and actual_items
        and len(grounded_actual) == len(actual_items)
    ):
        return {
            "cause": "gold_review",
            "confidence": "medium",
            "evidence": (
                "The final output adds values grounded in the utterance while "
                "gold expects the field to be empty."
            ),
            "grounded_actual": grounded_actual,
        }

    if path == "semantic_query.text":
        return {
            "cause": "nlu_llm",
            "confidence": "high",
            "evidence": "Semantic query is produced by the main NLU LLM.",
            "raw_value": raw_value,
        }

    if path in ENTITY_PATHS and expected_items:
        if candidates_support(path, expected_value, candidates):
            return {
                "cause": "nlu_llm",
                "confidence": "high",
                "evidence": (
                    "Expected canonical value was available in the NLU "
                    "candidate prompt but was not selected."
                ),
                "raw_value": raw_value,
            }
        if mention_supports(path, expected_value, mention_output):
            return {
                "cause": "candidate_retrieval_or_fuzzy",
                "confidence": "medium",
                "evidence": (
                    "Mention Extractor captured the expected entity, but its "
                    "canonical value was absent from NLU candidates."
                ),
                "raw_value": raw_value,
            }
        return {
            "cause": "mention_extractor",
            "confidence": "medium",
            "evidence": (
                "Expected entity was grounded in the utterance but absent "
                "from both extracted mentions and NLU candidates."
            ),
            "raw_value": raw_value,
        }

    if raw_value != actual_value:
        return {
            "cause": "validator_or_postprocessing",
            "confidence": "medium",
            "evidence": "Final value differs from the raw NLU value.",
            "raw_value": raw_value,
        }

    return {
        "cause": "nlu_llm",
        "confidence": "medium",
        "evidence": "Mismatch is already present in the raw NLU frame.",
        "raw_value": raw_value,
    }


def primary_cause(causes: list[str]) -> str:
    return next(
        (cause for cause in PRIMARY_PRIORITY if cause in causes),
        "unclassified",
    )


def analyze_row(
    row: dict[str, Any],
    cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    utterance = row["text"]
    expected = normalize_nlu_frame(row["expected"], utterance)
    actual = normalize_nlu_frame(row["result"], utterance)
    failures = strict_user_visible_nlu_failures(expected, actual)
    if not failures:
        return None

    mention_record = cache.get((utterance, "mention_extractor"))
    nlu_record = cache.get((utterance, "nlu"))
    mention_output, mention_error = parse_cached_json(mention_record)
    raw_nlu_output, nlu_error = parse_cached_json(nlu_record)
    raw_nlu = (
        normalize_nlu_frame(raw_nlu_output, utterance)
        if raw_nlu_output.get("intent")
        else {}
    )
    candidate_snapshot = extract_candidate_snapshot(nlu_record)
    classifications = [
        {
            "path": failure["path"],
            **classify_failure(
                failure,
                utterance=utterance,
                expected=expected,
                actual=actual,
                raw_nlu=raw_nlu,
                mention_output=mention_output,
                candidates=candidate_snapshot,
            ),
        }
        for failure in failures
    ]
    causes = list(dict.fromkeys(item["cause"] for item in classifications))
    return {
        "utterance": utterance,
        "gold_intent": expected["intent"],
        "primary_cause": primary_cause(causes),
        "causes": causes,
        "failure_paths": [failure["path"] for failure in failures],
        "failures": failures,
        "classifications": classifications,
        "expected": expected,
        "mention_llm_output": mention_output,
        "mention_cache_error": mention_error,
        "nlu_llm_output": raw_nlu_output,
        "nlu_cache_error": nlu_error,
        "final_validated_output": actual,
        "candidate_snapshot": candidate_snapshot,
        "cache_keys": {
            "mention_extractor": (
                mention_record.get("cache_key") if mention_record else None
            ),
            "nlu": nlu_record.get("cache_key") if nlu_record else None,
        },
    }


def markdown_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def build_markdown(rows: list[dict], summary: dict) -> str:
    lines = [
        "# NLU failure analysis",
        "",
        f"Analyzed relaxed-new failures: **{len(rows)}**.",
        "",
        "Automatic causes are diagnostic heuristics, not replacement gold. ",
        "Review `gold_review` and `cross_field_semantic_review` before ",
        "changing system code.",
        "",
        "## Summary",
        "",
        "| Primary cause | Rows |",
        "|---|---:|",
    ]
    for cause, count in summary["primary_cause_counts"].items():
        lines.append(f"| {CAUSE_LABELS[cause]} | {count} |")
    lines.extend(
        [
            "",
            "Gold-review labels are candidates, not confirmed annotation "
            "errors. They contain:",
            "",
            f"- unsupported expected values: "
            f"{summary['gold_review_subtype_rows']['unsupported_expected']};",
            f"- grounded actual values omitted from gold: "
            f"{summary['gold_review_subtype_rows']['grounded_actual']}." ,
        ]
    )
    lines.extend(
        [
            "",
            "## Failure paths",
            "",
            "| Path | Mismatches |",
            "|---|---:|",
        ]
    )
    for path, count in summary["failure_path_counts"].items():
        lines.append(f"| `{path}` | {count} |")

    lines.extend(["", "## Detailed rows", ""])
    for index, row in enumerate(rows, start=1):
        lines.extend(
            [
                f"### {index}. {row['utterance']}",
                "",
                f"Primary cause: **{CAUSE_LABELS[row['primary_cause']]}**  ",
                "Paths: " + ", ".join(
                    f"`{path}`" for path in row["failure_paths"]
                ),
                "",
                "Classifications:",
                "",
            ]
        )
        for item in row["classifications"]:
            lines.append(
                f"- `{item['path']}` → {CAUSE_LABELS[item['cause']]} "
                f"({item['confidence']}): {item['evidence']}"
            )
        for title, key in (
            ("Gold", "expected"),
            ("Mention Extractor LLM", "mention_llm_output"),
            ("NLU LLM", "nlu_llm_output"),
            ("Final validated NLU", "final_validated_output"),
        ):
            lines.extend(
                [
                    "",
                    f"<details><summary>{title}</summary>",
                    "",
                    "```json",
                    markdown_json(row[key]),
                    "```",
                    "</details>",
                ]
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.processed.parent / "failure_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    cache = load_cache(args.cache)
    analyzed = [
        result
        for row in load_jsonl(args.processed)
        if (result := analyze_row(row, cache)) is not None
    ]
    primary_counts = Counter(row["primary_cause"] for row in analyzed)
    cause_counts = Counter(
        cause
        for row in analyzed
        for cause in row["causes"]
    )
    path_counts = Counter(
        path
        for row in analyzed
        for path in row["failure_paths"]
    )
    summary = {
        "processed": str(args.processed),
        "cache": str(args.cache),
        "relaxed_failed_rows": len(analyzed),
        "primary_cause_counts": dict(primary_counts.most_common()),
        "all_cause_row_counts": dict(cause_counts.most_common()),
        "failure_path_counts": dict(path_counts.most_common()),
        "gold_review_subtype_rows": {
            "unsupported_expected": sum(
                any(
                    item.get("unsupported_expected")
                    for item in row["classifications"]
                )
                for row in analyzed
            ),
            "grounded_actual": sum(
                any(
                    item.get("grounded_actual")
                    for item in row["classifications"]
                )
                for row in analyzed
            ),
        },
        "missing_mention_cache_rows": sum(
            bool(row["mention_cache_error"]) for row in analyzed
        ),
        "missing_nlu_cache_rows": sum(
            bool(row["nlu_cache_error"]) for row in analyzed
        ),
        "classification_note": (
            "Heuristic diagnostic labels; gold/cross-field cases require "
            "manual confirmation before edits."
        ),
    }

    details_path = output_dir / "nlu_failure_details.jsonl"
    details_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in analyzed
        ),
        encoding="utf-8",
    )
    (output_dir / "nlu_failure_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "nlu_failure_report.md").write_text(
        build_markdown(analyzed, summary),
        encoding="utf-8",
    )
    gold_review = [
        row
        for row in analyzed
        if row["primary_cause"] in {
            "gold_review",
            "cross_field_semantic_review",
        }
    ]
    (output_dir / "nlu_gold_review.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in gold_review
        ),
        encoding="utf-8",
    )

    print(f"Relaxed failed rows: {len(analyzed)}")
    print(f"Primary causes: {dict(primary_counts.most_common())}")
    print(f"Missing mention cache: {summary['missing_mention_cache_rows']}")
    print(f"Missing NLU cache: {summary['missing_nlu_cache_rows']}")
    print(f"Report: {output_dir / 'nlu_failure_report.md'}")


if __name__ == "__main__":
    main()
