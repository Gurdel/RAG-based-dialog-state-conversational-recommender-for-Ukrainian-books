import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from RAG.evaluation_experiment.common import RESULTS_DIR


DEFAULT_INPUT = RESULTS_DIR / "e2e_recommendations.jsonl"


def load_audits(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Recommendation log does not exist: {path}. Run E2E first."
        )
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def summarize_recommendations(
    audits: list[dict[str, Any]],
) -> dict[str, Any]:
    books = [
        book
        for audit in audits
        for book in audit.get("books", [])
    ]
    work_keys = [book["work_key"] for book in books]
    authors = {
        author
        for book in books
        for author in book.get("authors", [])
    }
    categories = {
        category
        for book in books
        for category in book.get("categories", [])
    }
    repeated_across_turns = sum(
        len(audit.get("repeated_from_previous_turns_work_keys", []))
        for audit in audits
    )
    intra_list_duplicates = sum(
        len(audit.get("duplicate_work_keys", []))
        for audit in audits
    )

    scenarios: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "recommendation_turns": 0,
            "book_placements": 0,
            "work_keys": set(),
            "authors": set(),
            "categories": set(),
        }
    )
    for audit in audits:
        target = scenarios[audit["scenario_id"]]
        target["recommendation_turns"] += 1
        target["book_placements"] += len(audit.get("books", []))
        for book in audit.get("books", []):
            target["work_keys"].add(book["work_key"])
            target["authors"].update(book.get("authors", []))
            target["categories"].update(book.get("categories", []))

    scenario_summary = {}
    for scenario_id, values in scenarios.items():
        placements = values["book_placements"]
        unique_works = len(values["work_keys"])
        scenario_summary[scenario_id] = {
            "recommendation_turns": values["recommendation_turns"],
            "book_placements": placements,
            "unique_works": unique_works,
            "unique_work_ratio": unique_works / placements if placements else None,
            "unique_authors": len(values["authors"]),
            "unique_categories": len(values["categories"]),
        }

    return {
        "recommendation_turns": len(audits),
        "book_placements": len(books),
        "unique_book_ids": len({book["id"] for book in books}),
        "unique_works": len(set(work_keys)),
        "unique_work_ratio": (
            len(set(work_keys)) / len(work_keys)
            if work_keys
            else None
        ),
        "unique_authors": len(authors),
        "unique_categories": len(categories),
        "intra_list_duplicate_works": intra_list_duplicates,
        "repeated_works_across_turns_in_same_scenario": repeated_across_turns,
        "retrieval_types": dict(
            Counter(audit.get("retrieval_type") or "unknown" for audit in audits)
        ),
        "by_scenario": scenario_summary,
    }


def write_tsv(path: Path, audits: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scenario_id",
        "turn_index",
        "user",
        "retrieval_type",
        "rank",
        "book_id",
        "work_key",
        "name",
        "authors",
        "categories",
        "language",
        "type",
        "year",
        "pages",
        "publisher",
        "period",
        "series",
        "description",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for audit in audits:
            for book in audit.get("books", []):
                writer.writerow(
                    {
                        "scenario_id": audit["scenario_id"],
                        "turn_index": audit["turn_index"],
                        "user": audit["user"],
                        "retrieval_type": audit.get("retrieval_type"),
                        "rank": book.get("rank"),
                        "book_id": book.get("id"),
                        "work_key": book.get("work_key"),
                        "name": book.get("name"),
                        "authors": " | ".join(book.get("authors", [])),
                        "categories": " | ".join(book.get("categories", [])),
                        "language": book.get("language"),
                        "type": book.get("type"),
                        "year": book.get("year"),
                        "pages": book.get("pages"),
                        "publisher": book.get("publisher"),
                        "period": book.get("period"),
                        "series": book.get("series"),
                        "description": book.get("description"),
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize and flatten recommendation lists from an E2E/oracle run."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=RESULTS_DIR / "e2e_recommendation",
    )
    args = parser.parse_args()

    audits = load_audits(args.input)
    summary = summarize_recommendations(audits)
    summary_path = Path(f"{args.output_prefix}_summary.json")
    tsv_path = Path(f"{args.output_prefix}_books.tsv")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_tsv(tsv_path, audits)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"TSV: {tsv_path}")


if __name__ == "__main__":
    main()
