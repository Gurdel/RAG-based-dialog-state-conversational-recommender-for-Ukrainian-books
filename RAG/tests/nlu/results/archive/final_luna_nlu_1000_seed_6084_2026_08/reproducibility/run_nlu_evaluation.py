"""Sequential evaluation runner for the current NLU parser.

The synthetic gold dataset is generated with the OpenAI Batch API in
``dataset_generation/``. Evaluation itself is intentionally sequential
because each call executes the complete local NLU pipeline.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path

from RAG.config.settings import settings
from RAG.evaluation_experiment.common import (
    normalize_nlu_frame,
)
from RAG.nlu.parser import NLUParser
from RAG.nlu.llm_response_cache import LLMResponseCache


NLU_TEST_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = NLU_TEST_DIR / "gold" / "nlu_test_input.txt"
DEFAULT_RESULTS_DIR = NLU_TEST_DIR / "results" / "current"
DEFAULT_LLM_CACHE = NLU_TEST_DIR / "cache" / "llm_responses.jsonl"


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
        "--offset",
        type=int,
        default=0,
        help=(
            "Skip this many examples after filtering and deterministic "
            "shuffling. Use the same seed with successive offsets to create "
            "non-overlapping batches."
        ),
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
        help=(
            "Discard files in --results-dir before running. The shared LLM "
            "response cache is intentionally preserved."
        ),
    )
    parser.add_argument(
        "--llm-cache",
        type=Path,
        default=DEFAULT_LLM_CACHE,
        help=(
            "Append-only cache of raw Mention Extractor and NLU responses. "
            "Shared across result directories and expanding input batches."
        ),
    )
    parser.add_argument(
        "--no-llm-cache",
        action="store_true",
        help="Disable reading and writing the shared LLM response cache.",
    )
    parser.add_argument(
        "--refresh-llm-cache",
        action="store_true",
        help=(
            "Bypass saved responses and append fresh API responses for the "
            "selected examples."
        ),
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help=(
            "Replay cached responses only. A missing stage becomes an error "
            "instead of making an API request."
        ),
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
    if args.offset < 0:
        raise ValueError("--offset must be non-negative")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer")
    if args.no_llm_cache and args.refresh_llm_cache:
        raise ValueError(
            "--no-llm-cache and --refresh-llm-cache cannot be combined"
        )
    if args.no_llm_cache and args.cache_only:
        raise ValueError("--no-llm-cache and --cache-only cannot be combined")
    if args.refresh_llm_cache and args.cache_only:
        raise ValueError(
            "--refresh-llm-cache and --cache-only cannot be combined"
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.results_dir / "nlu_test_output.txt"
    processed_path = args.results_dir / "nlu_processed_log.jsonl"
    error_path = args.results_dir / "nlu_errors.jsonl"
    manifest_path = args.results_dir / "run_manifest.json"

    if args.fresh:
        for path in (
            output_path,
            processed_path,
            error_path,
            manifest_path,
        ):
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

    population_count = len(examples)
    selection_end = (
        None
        if args.limit is None
        else args.offset + args.limit
    )
    examples = examples[
        args.offset:selection_end
    ]

    processed = load_processed(processed_path)
    remaining_count = sum(
        utterance not in processed
        for _, utterance in examples
    )

    input_bytes = args.input.read_bytes()
    llm_cache = (
        None
        if args.no_llm_cache
        else LLMResponseCache(
            args.llm_cache,
            refresh=args.refresh_llm_cache,
            cache_only=args.cache_only,
        )
    )
    signature = {
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "only_field": args.only_field,
        "shuffle": args.shuffle,
        "seed": args.seed if args.shuffle else None,
        "offset": args.offset,
        "limit": args.limit,
        "mention_model": settings.OPENAI_MENTION_MODEL,
        "mention_reasoning_effort": (
            settings.OPENAI_MENTION_REASONING_EFFORT
        ),
        "nlu_model": settings.OPENAI_NLU_MODEL,
        "nlu_reasoning_effort": settings.OPENAI_NLU_REASONING_EFFORT,
        "llm_cache": (
            None
            if llm_cache is None
            else str(args.llm_cache.resolve())
        ),
        "cache_only": args.cache_only,
    }
    if manifest_path.exists():
        previous_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if previous_manifest.get("signature") != signature:
            raise ValueError(
                "The results directory already belongs to a different "
                "input/model/seed/batch configuration. Choose another "
                "--results-dir or use --fresh intentionally."
            )

    manifest = {
        "signature": signature,
        "population_examples": population_count,
        "selected_examples": len(examples),
        "remaining_examples_at_start": remaining_count,
        "maximum_api_calls_per_uncached_example": 2,
        "llm_cache_at_start": (
            None if llm_cache is None else llm_cache.stats()
        ),
        "files": {
            "results": output_path.name,
            "processed_log": processed_path.name,
            "errors": error_path.name,
            "llm_cache": (
                None
                if llm_cache is None
                else str(args.llm_cache.resolve())
            ),
        },
    }
    manifest_path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    first_position = min(
        args.offset + 1,
        population_count,
    )
    last_position = min(
        args.offset + len(examples),
        population_count,
    )
    print(
        f"[NLU] model={settings.OPENAI_NLU_MODEL}, "
        f"mention_model={settings.OPENAI_MENTION_MODEL}"
    )
    print(
        f"[NLU] selected={len(examples)} from {population_count}, "
        f"positions={first_position}-{last_position}, "
        f"remaining={remaining_count}; each uncached example uses up to "
        "2 API calls"
    )
    if llm_cache is not None:
        print(
            f"[NLU] shared cache={args.llm_cache} | "
            f"entries={llm_cache.entry_count} | "
            f"refresh={'yes' if args.refresh_llm_cache else 'no'}"
        )

    nlu_parser = NLUParser(llm_cache=llm_cache)

    completed = 0
    skipped = 0
    failed = 0
    request_index = 0

    with (
        output_path.open("a", encoding="utf-8") as output_file,
        processed_path.open("a", encoding="utf-8") as processed_file,
        error_path.open("a", encoding="utf-8") as error_file,
    ):
        for batch_index, (expected, utterance) in enumerate(
            examples,
            start=1,
        ):
            if utterance in processed:
                skipped += 1
                continue

            request_index += 1
            source_position = args.offset + batch_index
            print(
                f"[NLU] request {request_index}/{remaining_count} | "
                f"batch {batch_index}/{len(examples)} | "
                f"selection {source_position}/{population_count}",
                flush=True,
            )

            try:
                result = nlu_parser.parse(utterance).model_dump()
            except Exception as exc:
                failed += 1
                error_file.write(
                    json.dumps(
                        {
                            "expected": expected,
                            "text": utterance,
                            "mention_model": settings.OPENAI_MENTION_MODEL,
                            "nlu_model": settings.OPENAI_NLU_MODEL,
                            "llm_sources": nlu_parser.last_llm_sources,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                error_file.flush()
                print(
                    f"[NLU] request {request_index}/{remaining_count} "
                    f"error: {type(exc).__name__}",
                    flush=True,
                )
                continue

            processed_file.write(
                json.dumps(
                    {
                        "expected": expected,
                        "text": utterance,
                        "result": result,
                        "mention_model": settings.OPENAI_MENTION_MODEL,
                        "nlu_model": settings.OPENAI_NLU_MODEL,
                        "llm_sources": nlu_parser.last_llm_sources,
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
            print(
                "[NLU] LLM sources | "
                f"mention={nlu_parser.last_llm_sources['mention_extractor']} "
                f"nlu={nlu_parser.last_llm_sources['nlu']}",
                flush=True,
            )

    manifest["llm_cache_at_end"] = (
        None if llm_cache is None else llm_cache.stats()
    )
    manifest["completed"] = completed
    manifest["skipped"] = skipped
    manifest["failed"] = failed
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Done: completed={completed}, skipped={skipped}, failed={failed}. "
        f"Results: {output_path}. Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
