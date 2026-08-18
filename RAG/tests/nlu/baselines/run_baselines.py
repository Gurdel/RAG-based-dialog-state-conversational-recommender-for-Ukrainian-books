"""Run and score deterministic NLU baselines on a frozen JSONL selection."""

from __future__ import annotations

import argparse
import hashlib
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
from RAG.tests.nlu.baselines.parsers import (
    CombinedParser,
    FuzzyNgramParser,
    Metadata,
    RuleBasedParser,
)


ROOT = Path(__file__).resolve().parents[4]
FINAL_NLU = ROOT / "RAG/tests/nlu/results/archive/final_luna_nlu_1000_seed_6084_2026_08"
DEFAULT_INPUT = FINAL_NLU / "reproducibility/selected_input_1000.jsonl"
DEFAULT_LLM = FINAL_NLU / "nlu_processed_log.jsonl"
DEFAULT_OUTPUT = ROOT / "RAG/tests/nlu/results/archive/baseline_comparison_final_1000_seed_6084_2026_08"
DEFAULT_DB = ROOT / "data/gold/sqlite/books_v3.db"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--llm-results", type=Path, default=DEFAULT_LLM)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--parsers",
        nargs="+",
        choices=["rule_based", "fuzzy_ngram", "combined"],
        default=["rule_based", "fuzzy_ngram", "combined"],
    )
    parser.add_argument(
        "--rehash-only",
        action="store_true",
        help="Refresh SHA256SUMS for an existing output without parsing.",
    )
    return parser.parse_args()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_rows(rows: list[dict]) -> dict:
    strict_passes = relaxed_passes = intent_passes = 0
    strict_confusion = {key: 0 for key in ("tp", "tn", "fp", "fn")}
    relaxed_confusion = {key: 0 for key in ("tp", "tn", "fp", "fn")}
    field_exact = Counter()
    intent_counts = Counter()
    intent_relaxed = Counter()
    for row in rows:
        expected = normalize_nlu_frame(row["expected"], row["text"])
        actual = normalize_nlu_frame(row["result"], row["text"])
        intent = expected["intent"]
        intent_counts[intent] += 1
        intent_passes += expected["intent"] == actual["intent"]
        strict_passes += expected == actual
        failures = strict_user_visible_nlu_failures(expected, actual)
        if not failures:
            relaxed_passes += 1
            intent_relaxed[intent] += 1
        add_confusion(strict_confusion, nlu_constraint_confusion(expected, actual)["total"])
        relaxed_actual = metric_actual_frame(expected, actual)
        add_confusion(relaxed_confusion, nlu_constraint_confusion(expected, relaxed_actual)["total"])
        for path in NLU_CONSTRAINT_METRIC_PATHS:
            field_exact[path] += get_path(expected, path) == get_path(actual, path)
    count = len(rows)
    return {
        "evaluated": count,
        "strict_exact_accuracy": strict_passes / count,
        "relaxed_new_exact_accuracy": relaxed_passes / count,
        "intent_accuracy": intent_passes / count,
        "strict_constraint_metrics": {**strict_confusion, **metric_rates(strict_confusion)},
        "relaxed_new_constraint_metrics": {**relaxed_confusion, **metric_rates(relaxed_confusion)},
        "field_exact_accuracy": {path: field_exact[path] / count for path in NLU_CONSTRAINT_METRIC_PATHS},
        "by_intent": {
            intent: {"count": value, "relaxed_new_exact_accuracy": intent_relaxed[intent] / value}
            for intent, value in sorted(intent_counts.items())
        },
    }


def write_run(name: str, rows: list[dict], output: Path) -> dict:
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    processed = directory / "nlu_processed_log.jsonl"
    processed.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    readable = []
    for index, row in enumerate(rows, 1):
        readable.extend([
            f"=== {index}/{len(rows)} ===", f"USER: {row['text']}",
            "GOLD: " + json.dumps(row["expected"], ensure_ascii=False),
            "ACTUAL: " + json.dumps(row["result"], ensure_ascii=False), "",
        ])
    (directory / "nlu_test_output.txt").write_text("\n".join(readable), encoding="utf-8")
    metrics = score_rows(rows)
    (directory / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def report(metrics: dict[str, dict], input_path: Path) -> str:
    labels = {"llm_luna": "LLM NLU (Luna)", "rule_based": "Rule-based", "fuzzy_ngram": "Fuzzy n-gram", "combined": "Combined"}
    lines = [
        "# NLU baseline comparison — final 1,000-row Luna selection", "",
        "All parsers were evaluated on the same ordered 1,000 utterances and embedded current-schema gold frames.",
        "Strict and relaxed-new scoring is identical to the archived LLM NLU scorer.", "",
        "| Parser | Strict exact | Relaxed-new exact | Intent | Strict constraint F1 | Relaxed-new constraint F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ["llm_luna", "rule_based", "fuzzy_ngram", "combined"]:
        value = metrics[key]
        lines.append(
            f"| {labels[key]} | {pct(value['strict_exact_accuracy'])} | {pct(value['relaxed_new_exact_accuracy'])} | "
            f"{pct(value['intent_accuracy'])} | {pct(value['strict_constraint_metrics']['f1'])} | "
            f"{pct(value['relaxed_new_constraint_metrics']['f1'])} |"
        )
    lines.extend(["", "## Per-field exact accuracy", "", "| Field | LLM Luna | Rule-based | Fuzzy n-gram | Combined |", "|---|---:|---:|---:|---:|"])
    for path in NLU_CONSTRAINT_METRIC_PATHS:
        lines.append("| " + path + " | " + " | ".join(pct(metrics[key]["field_exact_accuracy"][path]) for key in ["llm_luna", "rule_based", "fuzzy_ngram", "combined"]) + " |")
    lines.extend([
        "", "## Interpretation notes", "",
        "- The baselines are deterministic and make no API calls.",
        "- They are faithful Python extractions of the strategies preserved in `nlu_test_alternatives.ipynb`; only the legacy-to-current schema adapter is new.",
        "- The parsers do not infer unresolved entities or conversational context, and the notebook baselines do not extract requested counts. Those limitations remain part of the comparison.",
        "- Per-field exact accuracy is dominated by empty values for sparse fields (especially semantic text and unresolved entities); use exact-frame accuracy and constraint F1 for the headline comparison.",
        "- The older `baseline_2026-06` report used 3,201 examples and a legacy flat schema, so its numbers must not be compared directly with this table.",
        f"- Frozen input: `{input_path}`.", "",
    ])
    return "\n".join(lines)


def write_hashes(output_dir: Path) -> None:
    hashes = []
    for path in sorted(
        item
        for item in output_dir.rglob("*")
        if item.is_file() and item.name != "SHA256SUMS"
    ):
        hashes.append(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
            f"{path.relative_to(output_dir)}"
        )
    (output_dir / "SHA256SUMS").write_text(
        "\n".join(hashes) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = arguments()
    if args.rehash_only:
        write_hashes(args.output_dir)
        print(f"Refreshed: {args.output_dir / 'SHA256SUMS'}")
        return
    examples = jsonl(args.input)
    metadata = Metadata(args.db)
    available = {
        parser.name: parser
        for parser in [RuleBasedParser(metadata), FuzzyNgramParser(metadata), CombinedParser(metadata)]
    }
    parsers = [available[name] for name in args.parsers]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, dict] = {}
    for parser in parsers:
        rows = []
        for index, example in enumerate(examples, 1):
            rows.append({"index": example.get("index", index), "expected": example["expected_nlu"], "text": example["utterance"], "result": parser.parse(example["utterance"]), "parser": parser.name})
            if args.progress_every and index % args.progress_every == 0:
                print(f"[{parser.name}] {index}/{len(examples)}")
        all_metrics[parser.name] = write_run(parser.name, rows, args.output_dir)

    for name in ["rule_based", "fuzzy_ngram", "combined"]:
        metrics_path = args.output_dir / name / "metrics.json"
        if name not in all_metrics and metrics_path.exists():
            all_metrics[name] = json.loads(metrics_path.read_text(encoding="utf-8"))
    missing = [name for name in ["rule_based", "fuzzy_ngram", "combined"] if name not in all_metrics]
    if missing:
        raise RuntimeError(f"Missing baseline results: {', '.join(missing)}")

    llm_by_text = {row["text"]: row for row in jsonl(args.llm_results)}
    llm_rows = [{"index": example.get("index", index), "expected": example["expected_nlu"], "text": example["utterance"], "result": llm_by_text[example["utterance"]]["result"], "parser": "llm_luna"} for index, example in enumerate(examples, 1)]
    all_metrics["llm_luna"] = write_run("llm_luna_reference", llm_rows, args.output_dir)
    (args.output_dir / "comparison.json").write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "COMPARISON.md").write_text(report(all_metrics, args.input), encoding="utf-8")
    manifest = {
        "result_id": "NLU-BASELINES-FINAL1000-SEED6084-2026-08",
        "input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "llm_results": str(args.llm_results), "database": str(args.db), "examples": len(examples),
        "parsers": ["rule_based", "fuzzy_ngram", "combined"], "api_calls": 0,
    }
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_hashes(args.output_dir)
    print(report(all_metrics, args.input).split("## Per-field")[0])
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
