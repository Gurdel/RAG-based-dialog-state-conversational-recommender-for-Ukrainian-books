import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from RAG.nlu.schemas import ParsedUtterance, SemanticQuery


EXPERIMENT_DIR = Path(__file__).resolve().parent
SCENARIOS_PATH = EXPERIMENT_DIR / "scenarios.jsonl"
RESULTS_DIR = EXPERIMENT_DIR / "results"


EMPTY_CONSTRAINTS = {
    "authors": [],
    "categories": [],
    "series": [],
    "publishers": [],
    "languages": [],
    "periods": [],
    "types": [],
    "year_from": None,
    "year_to": None,
    "pages_min": None,
    "pages_max": None,
}

EMPTY_SEMANTIC = {
    "text": None,
}

EMPTY_UNRESOLVED = {
    "authors": [],
    "books": [],
    "categories": [],
    "series": [],
    "publishers": [],
    "languages": [],
    "periods": [],
    "types": [],
}

NLU_CONSTRAINT_METRIC_PATHS = [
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
    "unresolved_entities.authors",
    "unresolved_entities.books",
    "unresolved_entities.categories",
    "unresolved_entities.series",
    "unresolved_entities.publishers",
    "unresolved_entities.languages",
    "unresolved_entities.periods",
    "unresolved_entities.types",
]


def load_scenarios(path: Path = SCENARIOS_PATH) -> list[dict[str, Any]]:
    scenarios = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scenarios.append(json.loads(line))
    return scenarios


def resolve_expected_nlu_context(
    turn: dict[str, Any],
    state: Any,
    books_repository: Any,
) -> dict[str, Any]:
    """Resolve dynamic gold references without coupling tests to ranked titles."""
    frame = deepcopy(turn["expected_nlu"])
    context_books = turn.get("expected_context_books")
    if context_books is None:
        return frame
    if context_books != "current_focus":
        raise ValueError(
            f"Unsupported expected_context_books value: {context_books}"
        )

    books = books_repository.get_books(
        list(state.current_focus_book_ids)
    )
    frame["books"] = [book["name"] for book in books]
    return frame


def normalize_nlu_frame(frame: dict[str, Any], raw_utterance: str) -> dict[str, Any]:
    constraints = dict(EMPTY_CONSTRAINTS)
    constraints.update(frame.get("structured_constraints", {}))

    semantic = {
        **EMPTY_SEMANTIC,
        **SemanticQuery(
            **frame.get(
                "semantic_query",
                {}
            )
        ).model_dump(),
    }

    unresolved = dict(EMPTY_UNRESOLVED)
    unresolved.update(frame.get("unresolved_entities", {}))

    return {
        "intent": frame["intent"],
        "structured_constraints": constraints,
        "semantic_query": semantic,
        "books": frame.get("books", []),
        "requested_count": frame.get("requested_count"),
        "unresolved_entities": unresolved,
        "raw_utterance": frame.get("raw_utterance", raw_utterance),
    }


def parsed_from_expected(frame: dict[str, Any], raw_utterance: str) -> ParsedUtterance:
    return ParsedUtterance(**normalize_nlu_frame(frame, raw_utterance))


def model_dump(obj: Any) -> dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def get_path(data: dict[str, Any], dotted_path: str) -> Any:
    current: Any = data
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def empty_value(value: Any) -> bool:
    return value in (None, "", [], {})


def empty_confusion() -> dict[str, int]:
    return {
        "tp": 0,
        "tn": 0,
        "fp": 0,
        "fn": 0,
    }


def add_confusion(
    target: dict[str, int],
    source: dict[str, int],
) -> None:
    for key in ("tp", "tn", "fp", "fn"):
        target[key] += source.get(key, 0)


def compare_constraint_value(
    expected: Any,
    actual: Any,
) -> dict[str, int]:
    counts = empty_confusion()

    if isinstance(expected, list) or isinstance(actual, list):
        expected_set = set(expected or [])
        actual_set = set(actual or [])

        if not expected_set and not actual_set:
            counts["tn"] += 1
            return counts

        counts["tp"] += len(expected_set & actual_set)
        counts["fn"] += len(expected_set - actual_set)
        counts["fp"] += len(actual_set - expected_set)
        return counts

    expected_empty = empty_value(expected)
    actual_empty = empty_value(actual)

    if expected_empty and actual_empty:
        counts["tn"] += 1
    elif not expected_empty and actual_empty:
        counts["fn"] += 1
    elif expected_empty and not actual_empty:
        counts["fp"] += 1
    elif expected == actual:
        counts["tp"] += 1
    else:
        counts["fn"] += 1
        counts["fp"] += 1

    return counts


def metric_rates(
    counts: dict[str, int],
) -> dict[str, float | None]:
    tp = counts.get("tp", 0)
    tn = counts.get("tn", 0)
    fp = counts.get("fp", 0)
    fn = counts.get("fn", 0)

    precision_denominator = tp + fp
    recall_denominator = tp + fn
    accuracy_denominator = tp + tn + fp + fn

    precision = (
        tp / precision_denominator
        if precision_denominator
        else None
    )
    recall = (
        tp / recall_denominator
        if recall_denominator
        else None
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and precision + recall
        else None
    )
    accuracy = (
        (tp + tn) / accuracy_denominator
        if accuracy_denominator
        else None
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def nlu_constraint_confusion(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> dict[str, Any]:
    by_field = {}
    total = empty_confusion()

    for path in NLU_CONSTRAINT_METRIC_PATHS:
        field_counts = compare_constraint_value(
            get_path(expected, path),
            get_path(actual, path),
        )
        by_field[path] = {
            **field_counts,
            **metric_rates(field_counts),
        }
        add_confusion(total, field_counts)

    return {
        "total": {
            **total,
            **metric_rates(total),
        },
        "by_field": by_field,
    }


def subset_compare(expected: dict[str, Any], actual: dict[str, Any], prefix: str = "") -> list[dict[str, Any]]:
    failures = []
    for key, expected_value in expected.items():
        path = f"{prefix}.{key}" if prefix else key
        actual_value = actual.get(key) if isinstance(actual, dict) else None

        if isinstance(expected_value, dict):
            if not isinstance(actual_value, dict):
                failures.append(
                    {
                        "path": path,
                        "expected": expected_value,
                        "actual": actual_value,
                    }
                )
            else:
                failures.extend(subset_compare(expected_value, actual_value, path))
            continue

        if expected_value != actual_value:
            failures.append(
                {
                    "path": path,
                    "expected": expected_value,
                    "actual": actual_value,
                }
            )

    return failures


def score_failures(failures: list[dict[str, Any]]) -> float:
    return 1.0 if not failures else 0.0


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_recommendation_audit(
    row: dict[str, Any],
    books_repository: Any,
    previously_seen_work_keys: set[str],
) -> dict[str, Any] | None:
    """Resolve recommendation IDs to metadata for later relevance/diversity review."""
    recommendation_ids = (
        row.get("actual_dm", {}).get("recommendation_ids")
        or []
    )
    if not recommendation_ids:
        return None

    books = books_repository.get_books_for_nlg(recommendation_ids)
    work_keys = books_repository.get_work_keys(recommendation_ids)
    audit_books = []
    current_work_keys = []
    for rank, book in enumerate(books, start=1):
        work_key = work_keys.get(book["id"], book["id"])
        current_work_keys.append(work_key)
        audit_books.append(
            {
                "rank": rank,
                "id": book["id"],
                "work_key": work_key,
                "name": book.get("name"),
                "authors": book.get("authors", []),
                "categories": book.get("categories", []),
                "description": book.get("description"),
                "language": book.get("language"),
                "type": book.get("type"),
                "year": book.get("year"),
                "pages": book.get("pages"),
                "publisher": book.get("publisher"),
                "period": book.get("period"),
                "series": book.get("series"),
            }
        )

    duplicate_work_keys = sorted(
        {
            work_key
            for work_key in current_work_keys
            if current_work_keys.count(work_key) > 1
        }
    )
    repeated_work_keys = sorted(
        set(current_work_keys) & previously_seen_work_keys
    )
    previously_seen_work_keys.update(current_work_keys)

    return {
        "scenario_id": row["scenario_id"],
        "scenario_name": row["scenario_name"],
        "turn_index": row["turn_index"],
        "user": row["user"],
        "actual_nlu": row.get("actual_nlu", row.get("expected_nlu", {})),
        "retrieval_type": row.get("actual_dm", {}).get("retrieval_type"),
        "reason": row.get("actual_dm", {}).get("reason"),
        "total_found": row.get("actual_dm", {}).get("total_found"),
        "requested_count": row.get("actual_dm", {}).get("requested_count"),
        "nlg_output": row.get("nlg_output", ""),
        "recommendation_count": len(audit_books),
        "unique_work_count": len(set(current_work_keys)),
        "duplicate_work_keys": duplicate_work_keys,
        "repeated_from_previous_turns_work_keys": repeated_work_keys,
        "books": audit_books,
    }


def evaluate_recommendations(
    expected: dict[str, Any],
    audit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Evaluate recommendation-list properties that DM subset checks cannot see."""
    if not expected:
        return []
    if audit is None:
        return [
            {
                "path": "recommendations",
                "expected": "a recommendation list",
                "actual": None,
            }
        ]

    failures = []
    count = audit["recommendation_count"]
    if "exact_count" in expected and count != expected["exact_count"]:
        failures.append(
            {
                "path": "recommendations.count",
                "expected": expected["exact_count"],
                "actual": count,
            }
        )
    if "min_count" in expected and count < expected["min_count"]:
        failures.append(
            {
                "path": "recommendations.min_count",
                "expected": expected["min_count"],
                "actual": count,
            }
        )
    if expected.get("unique_works") and audit["duplicate_work_keys"]:
        failures.append(
            {
                "path": "recommendations.unique_works",
                "expected": True,
                "actual": audit["duplicate_work_keys"],
            }
        )
    if (
        expected.get("exclude_previously_recommended")
        and audit["repeated_from_previous_turns_work_keys"]
    ):
        failures.append(
            {
                "path": "recommendations.exclude_previously_recommended",
                "expected": True,
                "actual": audit["repeated_from_previous_turns_work_keys"],
            }
        )

    excluded_names = set(expected.get("exclude_book_names", []))
    if excluded_names:
        returned_excluded_names = sorted(
            {
                book.get("name")
                for book in audit["books"]
                if book.get("name") in excluded_names
            }
        )
        if returned_excluded_names:
            failures.append(
                {
                    "path": "recommendations.exclude_book_names",
                    "expected": sorted(excluded_names),
                    "actual": returned_excluded_names,
                }
            )

    list_fields = {"authors", "categories"}
    lower_bound_fields = {"year_from": "year", "pages_min": "pages"}
    upper_bound_fields = {"year_to": "year", "pages_max": "pages"}
    for field, accepted_values in expected.get("all_books_match", {}).items():
        mismatches = []
        for book in audit["books"]:
            if field in lower_bound_fields:
                value = book.get(lower_bound_fields[field])
                matches = value is not None and value >= accepted_values
            elif field in upper_bound_fields:
                value = book.get(upper_bound_fields[field])
                matches = value is not None and value <= accepted_values
            else:
                accepted = set(accepted_values)
                value = book.get(field)
                matches = (
                    bool(set(value or []) & accepted)
                    if field in list_fields
                    else value in accepted
                )
            if not matches:
                mismatches.append(book["id"])
        if mismatches:
            failures.append(
                {
                    "path": f"recommendations.all_books_match.{field}",
                    "expected": accepted_values,
                    "actual": mismatches,
                }
            )

    return failures


def write_text_log(path: Path, scenarios: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows_by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_scenario.setdefault(row["scenario_id"], []).append(row)

    lines = []
    for scenario in scenarios:
        scenario_rows = rows_by_scenario.get(scenario["scenario_id"], [])
        lines.append(f"SCENARIO {scenario['name']}")
        lines.append(f"ID: {scenario['scenario_id']}")
        if scenario.get("description"):
            lines.append(f"Description: {scenario['description']}")
        if scenario.get("tags"):
            lines.append(f"Tags: {', '.join(scenario['tags'])}")
        lines.append("")

        for row in scenario_rows:
            lines.append(f"> TURN {row['turn_index']}")
            lines.append("User utterance:")
            lines.append(row["user"])
            lines.append("")

            if "expected_nlu" in row:
                lines.append("Expected NLU:")
                lines.append(json.dumps(row["expected_nlu"], ensure_ascii=False, indent=2))
                lines.append("")

            lines.append("NLU output:")
            lines.append(
                json.dumps(
                    row.get("actual_nlu", row.get("expected_nlu", {})),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            lines.append("")

            if "expected_dm" in row:
                lines.append("Expected DM:")
                lines.append(json.dumps(row["expected_dm"], ensure_ascii=False, indent=2))
                lines.append("")

            lines.append("DM output:")
            lines.append(json.dumps(row.get("actual_dm", {}), ensure_ascii=False, indent=2))
            lines.append("")

            lines.append("NLG output:")
            lines.append(row.get("nlg_output") or "")
            lines.append("")

            if row.get("nlu_failures"):
                lines.append("NLU failures:")
                lines.append(json.dumps(row["nlu_failures"], ensure_ascii=False, indent=2))
                lines.append("")
            if row.get("dm_failures"):
                lines.append("DM failures:")
                lines.append(json.dumps(row["dm_failures"], ensure_ascii=False, indent=2))
                lines.append("")
            if row.get("recommendation_failures"):
                lines.append("Recommendation failures:")
                lines.append(
                    json.dumps(
                        row["recommendation_failures"],
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                lines.append("")
            if row.get("error"):
                lines.append("Error:")
                lines.append(row["error"])
                lines.append("")

        lines.append("=" * 80)
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_turns = len(rows)
    if total_turns == 0:
        return {"total_turns": 0}

    nlu_evaluated = [r for r in rows if "nlu_pass" in r]
    dm_evaluated = [r for r in rows if "dm_pass" in r]
    recommendation_evaluated = [
        r
        for r in rows
        if "recommendation_pass" in r
    ]
    nlu_constraint_evaluated = [
        r
        for r in rows
        if r.get("nlu_constraint_confusion")
        or (
            "expected_nlu" in r
            and
            "actual_nlu" in r
        )
    ]

    constraint_total = empty_confusion()
    constraint_by_field = {
        path: empty_confusion()
        for path in NLU_CONSTRAINT_METRIC_PATHS
    }

    for row in nlu_constraint_evaluated:
        row_confusion = row.get("nlu_constraint_confusion")
        if not row_confusion:
            row_confusion = nlu_constraint_confusion(
                row.get("expected_nlu", {}),
                row.get("actual_nlu", {}),
            )
        add_confusion(
            constraint_total,
            row_confusion.get("total", {}),
        )
        for path, field_counts in row_confusion.get("by_field", {}).items():
            if path not in constraint_by_field:
                constraint_by_field[path] = empty_confusion()
            add_confusion(
                constraint_by_field[path],
                field_counts,
            )

    constraint_summary = {
        **constraint_total,
        **metric_rates(constraint_total),
    }
    constraint_field_summary = {
        path: {
            **counts,
            **metric_rates(counts),
        }
        for path, counts in constraint_by_field.items()
    }

    return {
        "total_turns": total_turns,
        "nlu_turns": len(nlu_evaluated),
        "dm_turns": len(dm_evaluated),
        "nlu_exact_accuracy": (
            sum(1 for r in nlu_evaluated if r["nlu_pass"]) / len(nlu_evaluated)
            if nlu_evaluated
            else None
        ),
        "dm_subset_accuracy": (
            sum(1 for r in dm_evaluated if r["dm_pass"]) / len(dm_evaluated)
            if dm_evaluated
            else None
        ),
        "recommendation_assertion_turns": len(recommendation_evaluated),
        "recommendation_assertion_accuracy": (
            sum(
                1
                for row in recommendation_evaluated
                if row["recommendation_pass"]
            )
            / len(recommendation_evaluated)
            if recommendation_evaluated
            else None
        ),
        "nlu_constraint_metrics": constraint_summary,
        "nlu_constraint_metrics_by_field": constraint_field_summary,
    }
