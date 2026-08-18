"""Sequential evaluation runner for the current NLU parser.

The synthetic gold dataset is generated with the OpenAI Batch API in
``dataset_generation/``. Evaluation itself is intentionally sequential
because each call executes the complete local NLU pipeline.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path

from RAG.evaluation_experiment.common import (
    normalize_nlu_frame,
)
from RAG.nlu.parser import NLUParser


NLU_TEST_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = NLU_TEST_DIR / "gold" / "nlu_test_input.txt"
DEFAULT_RESULTS_DIR = NLU_TEST_DIR / "results" / "current"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the current NLU parser on the gold dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Gold file in 'expected -> utterance' format.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for output, resume cache, and error log.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process at most this many examples (useful for smoke tests).",
    )
    parser.add_argument(
        "--only-field",
        help="Run only examples whose expected frame contains this field.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle examples before applying --limit.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used with --shuffle.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Discard current output/cache before running.",
    )
    return parser.parse_args()


STRUCTURED_FIELDS = (
    "authors",
    "categories",
    "series",
    "publishers",
    "languages",
    "periods",
    "types",
    "year_from",
    "year_to",
    "pages_min",
    "pages_max",
)

LEGACY_TOP_LEVEL_FIELDS = frozenset(
    {
        *STRUCTURED_FIELDS,
        "free_text",
        "moods",
        "themes",
        "similar_to_authors",
        "similar_to_books",
    }
)

CURRENT_TOP_LEVEL_FIELDS = frozenset(
    {
        "intent",
        "structured_constraints",
        "semantic_query",
        "books",
        "requested_count",
        "unresolved_entities",
        "raw_utterance",
    }
)


def parse_current_gold(
    raw_frame: str,
    utterance: str,
) -> dict:
    current = ast.literal_eval(raw_frame)
    if not isinstance(current, dict):
        raise ValueError("gold frame must be a dictionary")

    legacy_fields = sorted(
        LEGACY_TOP_LEVEL_FIELDS.intersection(
            current
        )
    )
    if legacy_fields:
        joined = ", ".join(legacy_fields)
        raise ValueError(
            "legacy top-level NLU fields are not supported: "
            f"{joined}. Use structured_constraints, "
            "semantic_query.text, and books."
        )

    unknown_fields = sorted(
        set(current) - CURRENT_TOP_LEVEL_FIELDS
    )
    if unknown_fields:
        joined = ", ".join(unknown_fields)
        raise ValueError(
            f"unknown top-level NLU fields: {joined}"
        )

    semantic_query = current.get(
        "semantic_query",
        {},
    )
    if (
        not isinstance(semantic_query, dict)
        or set(semantic_query) - {"text"}
    ):
        raise ValueError(
            "semantic_query may contain only the current 'text' field"
        )

    structured_constraints = current.get(
        "structured_constraints",
        {},
    )
    if (
        not isinstance(
            structured_constraints,
            dict,
        )
        or set(structured_constraints)
        - set(STRUCTURED_FIELDS)
    ):
        raise ValueError(
            "structured_constraints contains an unknown field"
        )

    return normalize_nlu_frame(
        current,
        utterance,
    )


def load_examples(path: Path) -> list[tuple[dict, str]]:
    examples: list[tuple[dict, str]] = []
    seen: set[str] = set()

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        if "->" not in line:
            raise ValueError(
                f"{path}:{line_number}: expected 'frame -> utterance'"
            )

        expected, utterance = line.split("->", 1)
        utterance = utterance.strip()
        expected = parse_current_gold(
            expected.strip(),
            utterance,
        )

        if utterance in seen:
            continue
        seen.add(utterance)
        examples.append((expected, utterance))

    return examples


def load_processed(path: Path) -> set[str]:
    if not path.exists():
        return set()

    processed: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        processed.add(row["text"])
    return processed


def frame_has_non_empty_field(
    frame: dict,
    field_name: str,
) -> bool:
    field_name = field_name.rsplit(
        ".",
        1,
    )[-1]

    for key, value in frame.items():
        if (
            key == field_name
            and value not in (
                None,
                "",
                [],
                {},
            )
        ):
            return True
        if (
            isinstance(
                value,
                dict,
            )
            and frame_has_non_empty_field(
                value,
                field_name,
            )
        ):
            return True
    return False


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.results_dir / "nlu_test_output.txt"
    processed_path = args.results_dir / "nlu_processed_log.jsonl"
    error_path = args.results_dir / "nlu_errors.jsonl"

    if args.fresh:
        for path in (output_path, processed_path, error_path):
            path.unlink(missing_ok=True)

    examples = load_examples(args.input)
    if args.only_field:
        examples = [
            example
            for example in examples
            if frame_has_non_empty_field(
                example[0],
                args.only_field,
            )
        ]
    if args.shuffle:
        random.Random(args.seed).shuffle(examples)
    if args.limit is not None:
        examples = examples[: args.limit]

    processed = load_processed(processed_path)
    nlu_parser = NLUParser()

    completed = 0
    skipped = 0
    failed = 0

    with (
        output_path.open("a", encoding="utf-8") as output_file,
        processed_path.open("a", encoding="utf-8") as processed_file,
        error_path.open("a", encoding="utf-8") as error_file,
    ):
        for index, (expected, utterance) in enumerate(examples, start=1):
            if utterance in processed:
                skipped += 1
                print(f"{index}/{len(examples)} skipped")
                continue

            try:
                result = nlu_parser.parse(utterance).model_dump()
            except Exception as exc:
                failed += 1
                error_file.write(
                    json.dumps(
                        {
                            "expected": expected,
                            "text": utterance,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                error_file.flush()
                print(f"{index}/{len(examples)} error: {type(exc).__name__}")
                continue

            processed_file.write(
                json.dumps(
                    {
                        "expected": expected,
                        "text": utterance,
                        "result": result,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            processed_file.flush()

            output_file.write(
                f"{expected} -> {utterance} -> "
                f"{json.dumps(result, ensure_ascii=False)}\n"
            )
            output_file.flush()

            processed.add(utterance)
            completed += 1
            print(f"{index}/{len(examples)} completed")

    print(
        f"Done: completed={completed}, skipped={skipped}, failed={failed}. "
        f"Results: {output_path}"
    )


if __name__ == "__main__":
    main()
