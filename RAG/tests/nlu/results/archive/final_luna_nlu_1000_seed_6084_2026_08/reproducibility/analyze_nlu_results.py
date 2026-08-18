"""Re-score a saved standalone NLU run without making API requests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from RAG.evaluation_experiment.common import (
    NLU_CONSTRAINT_METRIC_PATHS,
    add_confusion,
    get_path,
    metric_rates,
    nlu_constraint_confusion,
    normalize_nlu_frame,
)
from RAG.evaluation_experiment.score_e2e_relaxed_new import (
    metric_actual_frame,
    strict_user_visible_nlu_failures,
)
from RAG.tests.nlu.run_nlu_evaluation import load_examples


NLU_DIR = Path(__file__).resolve().parent
DEFAULT_GOLD = NLU_DIR / "gold" / "nlu_test_balanced_2026_08_v2.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-score stored NLU outputs against the current gold by utterance."
        )
    )
    parser.add_argument(
        "--processed",
        type=Path,
        required=True,
        help="Existing nlu_processed_log.jsonl produced by the runner.",
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON summary path; defaults next to the processed log.",
    )
    return parser.parse_args()


def percentage(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def main() -> None:
    args = parse_args()
    output = args.output or args.processed.with_name(
        "nlu_rescore_current_gold.json"
    )
    gold_by_text = {
        utterance: expected
        for expected, utterance in load_examples(args.gold)
    }

    rows = [
        json.loads(line)
        for line in args.processed.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluated = 0
    strict_passes = 0
    relaxed_new_passes = 0
    intent_passes = 0
    missing_from_current_gold = []
    strict_confusion = {key: 0 for key in ("tp", "tn", "fp", "fn")}
    relaxed_confusion = {key: 0 for key in ("tp", "tn", "fp", "fn")}
    field_exact = Counter()
    intent_counts = Counter()
    intent_relaxed_passes = Counter()

    for row in rows:
        text = row["text"]
        expected = gold_by_text.get(text)
        if expected is None:
            missing_from_current_gold.append(text)
            continue

        actual = normalize_nlu_frame(row["result"], text)
        evaluated += 1
        intent = expected["intent"]
        intent_counts[intent] += 1
        if expected["intent"] == actual["intent"]:
            intent_passes += 1

        if expected == actual:
            strict_passes += 1

        failures = strict_user_visible_nlu_failures(expected, actual)
        if not failures:
            relaxed_new_passes += 1
            intent_relaxed_passes[intent] += 1

        strict = nlu_constraint_confusion(expected, actual)
        add_confusion(strict_confusion, strict["total"])
        relaxed_actual = metric_actual_frame(expected, actual)
        relaxed = nlu_constraint_confusion(expected, relaxed_actual)
        add_confusion(relaxed_confusion, relaxed["total"])

        for path in NLU_CONSTRAINT_METRIC_PATHS:
            if get_path(expected, path) == get_path(actual, path):
                field_exact[path] += 1

    summary = {
        "processed_rows": len(rows),
        "evaluated_against_current_gold": evaluated,
        "excluded_not_in_current_gold": len(missing_from_current_gold),
        "excluded_utterances": missing_from_current_gold,
        "strict_exact_accuracy": strict_passes / evaluated if evaluated else None,
        "relaxed_new_exact_accuracy": (
            relaxed_new_passes / evaluated if evaluated else None
        ),
        "intent_accuracy": intent_passes / evaluated if evaluated else None,
        "strict_constraint_metrics": {
            **strict_confusion,
            **metric_rates(strict_confusion),
        },
        "relaxed_new_constraint_metrics": {
            **relaxed_confusion,
            **metric_rates(relaxed_confusion),
        },
        "field_exact_accuracy": {
            path: field_exact[path] / evaluated if evaluated else None
            for path in NLU_CONSTRAINT_METRIC_PATHS
        },
        "by_intent": {
            intent: {
                "count": count,
                "relaxed_new_exact_accuracy": (
                    intent_relaxed_passes[intent] / count
                ),
            }
            for intent, count in sorted(intent_counts.items())
        },
        "gold": str(args.gold),
        "processed": str(args.processed),
    }
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Evaluated: {evaluated}/{len(rows)}")
    print(f"Strict exact: {percentage(summary['strict_exact_accuracy'])}")
    print(
        "Relaxed new exact: "
        f"{percentage(summary['relaxed_new_exact_accuracy'])}"
    )
    print(f"Intent: {percentage(summary['intent_accuracy'])}")
    print(
        "Relaxed new constraint F1: "
        f"{percentage(summary['relaxed_new_constraint_metrics']['f1'])}"
    )
    print(f"Summary: {output}")


if __name__ == "__main__":
    main()
