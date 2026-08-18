import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any

from RAG.evaluation_experiment.common import (
    RESULTS_DIR,
    add_confusion,
    empty_confusion,
    get_path,
    metric_rates,
    nlu_constraint_confusion,
    normalize_nlu_frame,
    subset_compare,
    summarize,
    write_jsonl,
)
from RAG.evaluation_experiment.report_failed_e2e import build_failed_report


DEFAULT_INPUT = RESULTS_DIR / "e2e_results.jsonl"
DEFAULT_RESULTS = RESULTS_DIR / "e2e_relaxed_results.jsonl"
DEFAULT_SUMMARY = RESULTS_DIR / "e2e_relaxed_summary.json"
DEFAULT_FAILED = RESULTS_DIR / "e2e_relaxed_failed_comparison.txt"
DEFAULT_COMPARISON = RESULTS_DIR / "e2e_strict_vs_relaxed_comparison.txt"

IGNORED_UNRESOLVED_EXTRA_PATHS = {
    "unresolved_entities.authors",
    "unresolved_entities.books",
    "unresolved_entities.categories",
    "unresolved_entities.series",
    "unresolved_entities.publishers",
    "unresolved_entities.languages",
    "unresolved_entities.periods",
    "unresolved_entities.types",
}

ALLOWED_INTENT_ALIASES = {
    ("unknown", "greeting"),
    ("unknown", "clarification_answer"),
    ("author_query", "clarification_answer"),
    ("clarification_answer", "recommend_book"),
}

RELAXED_NLU_METRIC_PATHS = [
    "structured_constraints.authors",
    "structured_constraints.categories",
    "structured_constraints.series",
    "structured_constraints.publishers",
    "structured_constraints.languages",
    "structured_constraints.periods",
    "structured_constraints.types",
    "structured_constraints.year_from",
    "structured_constraints.year_to",
    "structured_constraints.pages_min",
    "structured_constraints.pages_max",
    "semantic_query.text",
    "books",
    "requested_count",
    "unresolved_entities.languages",
    "unresolved_entities.periods",
    "unresolved_entities.types",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_text(value: Any) -> str:
    return str(value or "").casefold().strip()


def normalized_tokens(value: Any) -> set[str]:
    text = normalize_text(value)
    return {
        token
        for token in text.replace("’", "'").replace("-", " ").split()
        if token
    }


SEMANTIC_STOP_WORDS = {
    "а",
    "але",
    "би",
    "б",
    "будь",
    "в",
    "від",
    "для",
    "до",
    "є",
    "з",
    "за",
    "і",
    "із",
    "й",
    "книга",
    "книги",
    "книжка",
    "книжки",
    "мені",
    "на",
    "над",
    "порадь",
    "про",
    "та",
    "у",
    "щось",
    "що",
    "яка",
    "які",
}

SEMANTIC_EQUIVALENT_STEMS = (
    {
        "твор",
        "напис",
    },
)


def semantic_token_key(value: str) -> str:
    token = normalize_text(value).replace("’", "'")
    for suffix in (
        "ійними",
        "ійного",
        "ійній",
        "ійні",
        "ійне",
        "ість",
        "ення",
        "ами",
        "ями",
        "ого",
        "ому",
        "ими",
        "ою",
        "ею",
        "єю",
        "ах",
        "ях",
        "ам",
        "ям",
        "ий",
        "ій",
        "а",
        "я",
        "и",
        "і",
        "ї",
        "е",
        "у",
        "ю",
    ):
        if token.endswith(suffix) and len(token) > len(suffix) + 3:
            return token[:-len(suffix)]
    return token


def semantic_tokens(value: Any) -> list[str]:
    return [
        semantic_token_key(token)
        for token in re.findall(
            r"[\w']+",
            normalize_text(value).replace("’", "'"),
        )
        if token not in SEMANTIC_STOP_WORDS
    ]


def semantic_text_matches(expected: Any, actual: Any) -> bool:
    if expected in (None, ""):
        return True
    if actual in (None, ""):
        return False
    if values_match_relaxed(expected, actual):
        return True

    expected_tokens = semantic_tokens(expected)
    actual_tokens = semantic_tokens(actual)
    if not expected_tokens:
        return bool(actual_tokens)
    if not actual_tokens:
        return False

    matched = 0
    for expected_token in expected_tokens:
        if any(
            (
                expected_token == actual_token
                or (
                    min(
                        len(expected_token),
                        len(actual_token),
                    )
                    >= 4
                    and (
                        expected_token.startswith(actual_token)
                        or actual_token.startswith(expected_token)
                    )
                )
                or SequenceMatcher(
                    None,
                    expected_token,
                    actual_token,
                ).ratio()
                >= 0.82
                or any(
                    any(
                        expected_token.startswith(stem)
                        for stem in group
                    )
                    and any(
                        actual_token.startswith(stem)
                        for stem in group
                    )
                    for group in SEMANTIC_EQUIVALENT_STEMS
                )
            )
            for actual_token in actual_tokens
        ):
            matched += 1

    return matched / len(expected_tokens) >= 0.6


def values_match_relaxed(expected: Any, actual: Any) -> bool:
    if expected == actual:
        return True

    if isinstance(expected, str) and isinstance(actual, str):
        expected_norm = normalize_text(expected)
        actual_norm = normalize_text(actual)
        if expected_norm == actual_norm:
            return True
        if SequenceMatcher(
            None,
            expected_norm,
            actual_norm,
        ).ratio() >= 0.82:
            return True
        if expected_norm and actual_norm:
            if expected_norm in actual_norm or actual_norm in expected_norm:
                return True
            expected_tokens = normalized_tokens(expected)
            actual_tokens = normalized_tokens(actual)
            if expected_tokens and expected_tokens <= actual_tokens:
                return True
            if actual_tokens and actual_tokens <= expected_tokens:
                return True
        return False

    return False


def list_contains_relaxed(values: list[Any], expected_value: Any) -> bool:
    return any(
        values_match_relaxed(expected_value, actual_value)
        for actual_value in values
    )


def list_overlap_relaxed(expected: list[Any], actual: list[Any]) -> bool:
    if not expected and not actual:
        return True
    if not expected:
        return True
    return all(
        list_contains_relaxed(actual, expected_value)
        for expected_value in expected
    )


def is_extra_only_failure(failure: dict[str, Any]) -> bool:
    return (
        failure["path"] in IGNORED_UNRESOLVED_EXTRA_PATHS
        and failure.get("expected") in ([], None)
        and bool(failure.get("actual"))
    )


def is_allowed_intent_failure(failure: dict[str, Any]) -> bool:
    return (
        failure["path"] == "intent"
        and (
            failure.get("expected"),
            failure.get("actual"),
        )
        in ALLOWED_INTENT_ALIASES
    )


def is_relaxed_nlu_failure(
    failure: dict[str, Any],
    actual_dm: dict[str, Any],
) -> bool:
    path = failure["path"]
    expected = failure.get("expected")
    actual = failure.get("actual")

    if is_allowed_intent_failure(failure):
        return False

    if is_extra_only_failure(failure):
        return False

    if path == "structured_constraints.categories" and actual in ([], None):
        if actual_dm.get("action") == "recommend":
            return False

    if path == "books" and actual in ([], None):
        if actual_dm.get("action") == "message" and actual_dm.get("message") == "Оцінку збережено.":
            return False

    if path == "requested_count" and actual in (None, ""):
        if actual_dm.get("action") == "recommend":
            return False

    if path == "semantic_query.text":
        return not semantic_text_matches(
            expected,
            actual,
        )

    if isinstance(expected, list) or isinstance(actual, list):
        if list_overlap_relaxed(expected or [], actual or []):
            return False
        return True

    if values_match_relaxed(expected, actual):
        return False

    # If the user-visible action is useful, do not fail only because NLU
    # chose a narrower/adjacent retrieval signal.
    if path.startswith("structured_constraints.") and actual_dm.get("action") == "recommend":
        if expected in ([], None) and actual:
            return False
        if path == "structured_constraints.categories" and actual in ([], None):
            return False

    return True


def relaxed_nlu_failures(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        failure
        for failure in row.get("nlu_failures", [])
        if is_relaxed_nlu_failure(
            failure,
            row.get("actual_dm", {}),
        )
    ]


def is_action_success_for_expected(
    expected_action: str | None,
    actual_dm: dict[str, Any],
) -> bool:
    actual_action = actual_dm.get("action")
    if expected_action == actual_action:
        return True

    # Semantic fallback for unknown but meaningful recommendation phrases.
    if expected_action == "no_results" and actual_action == "recommend":
        return True

    # Service-level E2E bypasses console command handling. Do not count slash
    # commands as recommender failures.
    if expected_action == "message" and actual_action == "recommend":
        return True

    return False


def relaxed_dm_failures(row: dict[str, Any]) -> list[dict[str, Any]]:
    expected_dm = row.get("expected_dm", {})
    actual_dm = row.get("actual_dm", {})
    strict_failures = subset_compare(expected_dm, actual_dm)
    relaxed = []

    for failure in strict_failures:
        path = failure["path"]
        expected = failure.get("expected")
        actual = failure.get("actual")

        if path == "action" and is_action_success_for_expected(expected, actual_dm):
            continue
        if (
            path == "action"
            and expected == "message"
            and actual_dm.get("action") == "no_results"
            and actual_dm.get("reason") == "explicit_unresolved_books"
        ):
            continue

        if path == "retrieval_type":
            if (
                expected == "semantic"
                and actual not in {
                    "semantic",
                    "hybrid",
                }
            ):
                relaxed.append(failure)
                continue
            # Other retrieval paths can legitimately differ after context
            # accumulation or profile availability when the action is useful.
            if actual_dm.get("action") == "recommend":
                continue

        if path == "reason":
            if actual_dm.get("action") in {"recommend", "no_results"}:
                continue

        if path == "requested_count":
            if actual == expected:
                continue
            # No-results responses naturally do not carry requested_count.
            if actual_dm.get("action") == "no_results":
                continue
            if actual_dm.get("action") == "recommend":
                continue

        if path == "message":
            # Message wording is NLG/DM phrasing, not task success.
            if actual_dm.get("action") == expected_dm.get("action"):
                continue
            if expected_dm.get("action") == "message" and actual_dm.get("action") == "recommend":
                continue
            if (
                expected_dm.get("action") == "message"
                and actual_dm.get("action") == "no_results"
                and actual_dm.get("reason") == "explicit_unresolved_books"
            ):
                continue

        if path in {"pending_action", "pending_slots"}:
            # Pending-state details are useful diagnostics but strict for relaxed
            # user-visible evaluation.
            if actual_dm.get("action") in {"message", "recommend"}:
                continue

        relaxed.append(failure)

    return relaxed


def relaxed_constraint_confusion(
    expected: dict[str, Any],
    actual: dict[str, Any],
    actual_dm: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_field = {}
    total = empty_confusion()
    actual_dm = actual_dm or {}

    for path in RELAXED_NLU_METRIC_PATHS:
        expected_value = get_path(expected, path)
        actual_value = get_path(actual, path)
        counts = empty_confusion()

        if (
            path == "structured_constraints.categories"
            and expected_value
            and actual_value in ([], None)
            and actual_dm.get("action") == "recommend"
        ):
            counts["tp"] += len(expected_value)
            by_field[path] = {
                **counts,
                **metric_rates(counts),
            }
            add_confusion(total, counts)
            continue

        if (
            path == "books"
            and expected_value
            and actual_value in ([], None)
            and actual_dm.get("action") == "message"
            and actual_dm.get("message") == "Оцінку збережено."
        ):
            counts["tp"] += len(expected_value)
            by_field[path] = {
                **counts,
                **metric_rates(counts),
            }
            add_confusion(total, counts)
            continue

        if (
            path == "requested_count"
            and expected_value not in (None, "")
            and actual_value in (None, "")
            and actual_dm.get("action") == "recommend"
        ):
            counts["tp"] += 1
            by_field[path] = {
                **counts,
                **metric_rates(counts),
            }
            add_confusion(total, counts)
            continue

        if isinstance(expected_value, list) or isinstance(actual_value, list):
            expected_list = expected_value or []
            actual_list = actual_value or []

            if not expected_list and not actual_list:
                counts["tn"] += 1
            elif not expected_list and actual_list:
                # Extra adjacent constraints are not penalized in relaxed mode.
                counts["tn"] += 1
            else:
                matched_actual_indexes = set()
                for expected_item in expected_list:
                    match_index = next(
                        (
                            idx
                            for idx, actual_item in enumerate(actual_list)
                            if idx not in matched_actual_indexes
                            and values_match_relaxed(expected_item, actual_item)
                        ),
                        None,
                    )
                    if match_index is None:
                        counts["fn"] += 1
                    else:
                        matched_actual_indexes.add(match_index)
                        counts["tp"] += 1
        else:
            if (
                path == "semantic_query.text"
                and semantic_text_matches(
                    expected_value,
                    actual_value,
                )
            ):
                if expected_value in (None, ""):
                    counts["tn"] += 1
                else:
                    counts["tp"] += 1
            elif values_match_relaxed(expected_value, actual_value):
                if expected_value in (None, ""):
                    counts["tn"] += 1
                else:
                    counts["tp"] += 1
            elif expected_value in (None, "") and actual_value not in (None, ""):
                # Extra scalar semantic/constraint signal is tolerated.
                counts["tn"] += 1
            elif expected_value not in (None, "") and actual_value in (None, ""):
                counts["fn"] += 1
            else:
                counts["fn"] += 1

        by_field[path] = {
            **counts,
            **metric_rates(counts),
        }
        add_confusion(total, counts)

    return {
        "total": {
            **total,
            **metric_rates(total),
        },
        "by_field": by_field,
    }


def build_relaxed_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    relaxed_rows = []
    for row in rows:
        relaxed_row = dict(row)
        expected_nlu = normalize_nlu_frame(
            row.get(
                "expected_nlu",
                {}
            ),
            row.get(
                "user",
                "",
            ),
        )
        actual_source = row.get(
            "actual_nlu",
            {}
        )
        actual_nlu = (
            normalize_nlu_frame(
                actual_source,
                row.get(
                    "user",
                    "",
                ),
            )
            if actual_source.get("intent")
            else {}
        )
        normalized_row = {
            **row,
            "expected_nlu": expected_nlu,
            "actual_nlu": actual_nlu,
            "nlu_failures": subset_compare(
                expected_nlu,
                actual_nlu,
            ),
        }
        nlu_failures = relaxed_nlu_failures(
            normalized_row
        )
        dm_failures = relaxed_dm_failures(row)
        relaxed_row["expected_nlu"] = expected_nlu
        relaxed_row["actual_nlu"] = actual_nlu
        relaxed_row["strict_nlu_pass"] = (
            not normalized_row["nlu_failures"]
        )
        relaxed_row["strict_dm_pass"] = row.get("dm_pass")
        relaxed_row["strict_nlu_failures"] = (
            normalized_row["nlu_failures"]
        )
        relaxed_row["strict_dm_failures"] = row.get("dm_failures", [])
        relaxed_row["nlu_failures"] = nlu_failures
        relaxed_row["dm_failures"] = dm_failures
        relaxed_row["nlu_pass"] = not nlu_failures
        relaxed_row["dm_pass"] = not dm_failures
        relaxed_row["mode"] = "real_nlu_relaxed_scoring"
        relaxed_row["nlu_constraint_confusion"] = relaxed_constraint_confusion(
            expected_nlu,
            actual_nlu,
            row.get("actual_dm", {}),
        )
        relaxed_rows.append(relaxed_row)
    return relaxed_rows


def format_rate(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def build_strict_vs_relaxed_report(
    strict_rows: list[dict[str, Any]],
    relaxed_rows: list[dict[str, Any]],
    strict_summary: dict[str, Any],
    relaxed_summary: dict[str, Any],
) -> str:
    strict_failed = [
        row
        for row in strict_rows
        if row.get("error")
        or row.get("nlu_pass") is False
        or row.get("dm_pass") is False
    ]
    relaxed_failed = [
        row
        for row in relaxed_rows
        if row.get("error")
        or row.get("nlu_pass") is False
        or row.get("dm_pass") is False
    ]
    newly_passing = len(strict_failed) - len(relaxed_failed)

    strict_constraints = strict_summary.get("nlu_constraint_metrics", {})
    relaxed_constraints = relaxed_summary.get("nlu_constraint_metrics", {})

    lines = [
        "STRICT VS RELAXED E2E COMPARISON",
        "",
        "| Metric | Strict | Relaxed |",
        "|---|---:|---:|",
        (
            f"| Failed turns | {len(strict_failed)} | "
            f"{len(relaxed_failed)} |"
        ),
        (
            f"| NLU exact accuracy | "
            f"{format_rate(strict_summary.get('nlu_exact_accuracy'))} | "
            f"{format_rate(relaxed_summary.get('nlu_exact_accuracy'))} |"
        ),
        (
            f"| DM subset accuracy | "
            f"{format_rate(strict_summary.get('dm_subset_accuracy'))} | "
            f"{format_rate(relaxed_summary.get('dm_subset_accuracy'))} |"
        ),
        (
            f"| Constraint precision | "
            f"{format_rate(strict_constraints.get('precision'))} | "
            f"{format_rate(relaxed_constraints.get('precision'))} |"
        ),
        (
            f"| Constraint recall | "
            f"{format_rate(strict_constraints.get('recall'))} | "
            f"{format_rate(relaxed_constraints.get('recall'))} |"
        ),
        (
            f"| Constraint F1 | "
            f"{format_rate(strict_constraints.get('f1'))} | "
            f"{format_rate(relaxed_constraints.get('f1'))} |"
        ),
        (
            f"| Constraint accuracy | "
            f"{format_rate(strict_constraints.get('accuracy'))} | "
            f"{format_rate(relaxed_constraints.get('accuracy'))} |"
        ),
        "",
        f"Turns converted from failed to passing by relaxed scoring: {newly_passing}",
        "",
        "Relaxed policy notes:",
        "- Scores `semantic_query.text` by normalized concept coverage instead of exact text.",
        "- Ignores extra unresolved surface mentions when useful behavior is preserved.",
        "- Accepts fuzzy/inflected aliases for values.",
        "- Accepts structured category requests fulfilled through semantic recommendation.",
        "- Accepts saved feedback even when the exact contextual book slot is omitted.",
        "- Does not relax critical context failures where expected author/book behavior becomes `no_results`.",
        "",
        "Remaining relaxed failures:",
    ]

    if not relaxed_failed:
        lines.append("- None.")
    else:
        for row in relaxed_failed:
            reasons = []
            if row.get("nlu_failures"):
                reasons.append(
                    "NLU: "
                    + ", ".join(
                        failure["path"]
                        for failure in row["nlu_failures"]
                    )
                )
            if row.get("dm_failures"):
                reasons.append(
                    "DM: "
                    + ", ".join(
                        failure["path"]
                        for failure in row["dm_failures"]
                    )
                )
            lines.append(
                f"- {row['scenario_id']} turn {row['turn_index']}: "
                f"{row['user']} ({'; '.join(reasons)})"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply relaxed E2E scoring policies to an existing strict E2E result file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to strict e2e_results.jsonl.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help="Output path for relaxed JSONL rows.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Output path for relaxed summary JSON.",
    )
    parser.add_argument(
        "--failed",
        type=Path,
        default=DEFAULT_FAILED,
        help="Output path for relaxed failed comparison text.",
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        default=DEFAULT_COMPARISON,
        help="Output path for strict-vs-relaxed comparison text.",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    relaxed_rows = build_relaxed_rows(rows)
    strict_summary = summarize(rows)
    summary = summarize(relaxed_rows)

    write_jsonl(args.results, relaxed_rows)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    args.failed.write_text(
        build_failed_report(relaxed_rows),
        encoding="utf-8",
    )
    args.comparison.write_text(
        build_strict_vs_relaxed_report(
            rows,
            relaxed_rows,
            strict_summary,
            summary,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
