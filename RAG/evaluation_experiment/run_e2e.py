import argparse
import json
import os
from pathlib import Path

from RAG.config.settings import settings
from RAG.dm.clarification_service import ClarificationService
from RAG.dm.dialog_manager import DialogManager
from RAG.dm.interaction_service import InteractionService
from RAG.dm.ranking_service import RankingService
from RAG.dm.repositories.books_repository import BooksRepository
from RAG.dm.repositories.chroma_repository import ChromaRepository
from RAG.dm.repositories.state_repository import StateRepository
from RAG.dm.retrieval_service import RetrievalService
from RAG.dm.user_profile_service import UserProfileService
from RAG.evaluation_experiment.common import (
    RESULTS_DIR,
    build_recommendation_audit,
    evaluate_recommendations,
    load_scenarios,
    model_dump,
    nlu_constraint_confusion,
    normalize_nlu_frame,
    resolve_expected_nlu_context,
    subset_compare,
    summarize,
    write_text_log,
    write_jsonl,
)
from RAG.evaluation_experiment.in_memory_users_repository import (
    InMemoryUsersRepository,
    isolated_chroma_copy,
)
from RAG.evaluation_experiment.report_failed_e2e import build_failed_report
from RAG.nlg.schemas import NLGResponse
from RAG.nlu.parser import NLUParser
from RAG.recommender_service import RecommenderService


class StubNLGService:
    def generate(self, dialog_response, user_utterance=None, recommendation_books=None):
        return NLGResponse(text=f"[stub_nlg] {dialog_response.action}")


def build_real_nlg_service():
    from RAG.nlg.llm_client import LLMClient
    from RAG.nlg.nlg_service import NLGService
    from RAG.nlg.repositories.prompt_repository import PromptRepository

    prompts_dir = Path("RAG/nlg/prompts")
    return NLGService(
        llm_client=LLMClient(
            api_key=settings.OPENAI_API_KEY,
            model=settings.OPENAI_NLG_MODEL,
        ),
        prompt_repository=PromptRepository(str(prompts_dir)),
    )


def build_recommender():
    books_db_path = settings.BOOKS_DB_PATH or "data/gold/sqlite/books_v3.db"
    source_chroma_db_path = (
        settings.CHROMA_DB_PATH
        or "data/gold/chroma/books"
    )
    (
        temporary_chroma_directory,
        chroma_db_path,
    ) = isolated_chroma_copy(
        source_chroma_db_path
    )
    books_repository = BooksRepository(books_db_path)
    users_repository = InMemoryUsersRepository()
    chroma_repository = ChromaRepository(
        chroma_db_path,
        persist_user_profiles=False,
    )
    retrieval_service = RetrievalService(
        books_repository=books_repository,
        chroma_repository=chroma_repository,
        ranking_service=RankingService(),
        clarification_service=ClarificationService(),
        users_repository=users_repository,
    )
    profile_service = UserProfileService(
        users_repository=users_repository,
        chroma_repository=chroma_repository,
    )
    interaction_service = InteractionService(
        users_repository=users_repository,
        profile_service=profile_service,
    )
    state_repository = StateRepository()
    dialog_manager = DialogManager(
        retrieval_service=retrieval_service,
        interaction_service=interaction_service,
        state_repository=state_repository,
    )
    recommender = RecommenderService(
        nlu_parser=NLUParser(),
        dialog_manager=dialog_manager,
        nlg_service=(
            StubNLGService()
            if os.getenv("EVAL_STUB_NLG") == "1"
            else build_real_nlg_service()
        ),
        books_repository=books_repository,
        state_repository=state_repository,
        interaction_service=interaction_service,
    )
    return (
        recommender,
        users_repository,
        chroma_repository,
        temporary_chroma_directory,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real-NLU E2E scenarios."
    )
    parser.add_argument(
        "--scenario-id",
        action="append",
        default=[],
        help="Run only this scenario ID; may be repeated.",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Run scenarios containing any selected tag; may be repeated.",
    )
    parser.add_argument(
        "--failed-from",
        type=Path,
        help=(
            "Run complete scenarios that have a failed turn in an existing "
            "strict/relaxed result JSONL."
        ),
    )
    parser.add_argument(
        "--output-prefix",
        default="e2e",
        help="Result filename prefix inside the results directory.",
    )
    args = parser.parse_args()

    if (
        (args.scenario_id or args.tag or args.failed_from)
        and args.output_prefix == "e2e"
    ):
        parser.error(
            "Filtered runs require --output-prefix so the full e2e results "
            "are not overwritten."
        )

    scenarios = load_scenarios()
    selected_ids = set(args.scenario_id)
    if args.failed_from:
        failed_rows = [
            json.loads(line)
            for line in args.failed_from.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        selected_ids.update(
            row["scenario_id"]
            for row in failed_rows
            if (
                row.get("error")
                or row.get("nlu_pass") is False
                or row.get("dm_pass") is False
                or row.get("recommendation_pass") is False
            )
        )

    selected_tags = set(args.tag)
    if selected_ids or selected_tags:
        scenarios = [
            scenario
            for scenario in scenarios
            if (
                scenario["scenario_id"] in selected_ids
                or selected_tags.intersection(
                    scenario.get("tags", [])
                )
            )
        ]
    if not scenarios:
        parser.error("No scenarios matched the requested filters.")

    scenario_count = len(scenarios)
    (
        recommender,
        users_repository,
        chroma_repository,
        temporary_chroma_directory,
    ) = build_recommender()
    user_base = int(
        os.getenv(
            "EVAL_USER_BASE",
            "900000000",
        )
    )
    rows = []
    recommendation_audits = []

    for scenario_index, scenario in enumerate(scenarios, start=1):
        user_id = int(scenario.get("user_id", user_base + scenario_index))
        recommender.state_repository.reset(
            user_id
        )
        users_repository.reset_user(
            user_id
        )
        chroma_repository.reset_user_embedding(
            user_id
        )
        previously_seen_work_keys = set()
        scenario_turn_count = len(scenario["turns"])
        for turn_index, turn in enumerate(scenario["turns"], start=1):
            print(
                f"[E2E] s {scenario_index}/{scenario_count}, "
                f"r {turn_index}/{scenario_turn_count} — "
                f"{scenario['scenario_id']}"
            )
            expected_nlu_frame = resolve_expected_nlu_context(
                turn,
                recommender.state_repository.get(user_id),
                recommender.books_repository,
            )
            expected_nlu = normalize_nlu_frame(
                expected_nlu_frame,
                turn["user"],
            )
            expected_dm = turn.get("expected_dm", {})

            try:
                result = recommender.handle(user_id, turn["user"])
                actual_nlu = model_dump(result.parsed)
                actual_dm = model_dump(result.dialog_response)
                nlg_output = result.text
                error = None
            except Exception as exc:
                actual_nlu = {}
                actual_dm = {}
                nlg_output = ""
                error = f"{type(exc).__name__}: {exc}"

            nlu_failures = subset_compare(expected_nlu, actual_nlu)
            dm_failures = subset_compare(expected_dm, actual_dm)
            constraint_confusion = nlu_constraint_confusion(
                expected_nlu,
                actual_nlu,
            )

            row = {
                "scenario_id": scenario["scenario_id"],
                "scenario_name": scenario["name"],
                "user_id": user_id,
                "turn_index": turn_index,
                "user": turn["user"],
                "mode": (
                    "real_nlu_stub_nlg"
                    if os.getenv("EVAL_STUB_NLG") == "1"
                    else "real_nlu_real_nlg"
                ),
                "expected_nlu": expected_nlu,
                "actual_nlu": actual_nlu,
                "expected_dm": expected_dm,
                "actual_dm": actual_dm,
                "nlg_output": nlg_output,
                "nlu_pass": not nlu_failures,
                "nlu_failures": nlu_failures,
                "nlu_constraint_confusion": constraint_confusion,
                "dm_pass": not dm_failures,
                "dm_failures": dm_failures,
                "error": error,
                "expected_behavior": turn.get("expected_behavior"),
                "expected_recommendations": turn.get(
                    "expected_recommendations"
                ),
            }
            audit = build_recommendation_audit(
                row,
                recommender.books_repository,
                previously_seen_work_keys,
            )
            if audit is not None:
                recommendation_audits.append(audit)
            if turn.get("expected_recommendations"):
                recommendation_failures = evaluate_recommendations(
                    turn["expected_recommendations"],
                    audit,
                )
                row["recommendation_pass"] = not recommendation_failures
                row["recommendation_failures"] = recommendation_failures
            rows.append(row)
    prefix = args.output_prefix
    write_jsonl(RESULTS_DIR / f"{prefix}_results.jsonl", rows)
    write_jsonl(
        RESULTS_DIR / f"{prefix}_recommendations.jsonl",
        recommendation_audits,
    )
    write_text_log(
        RESULTS_DIR / f"{prefix}_log.txt",
        scenarios,
        rows,
    )
    (RESULTS_DIR / f"{prefix}_failed_comparison.txt").write_text(
        build_failed_report(rows),
        encoding="utf-8",
    )
    summary = summarize(rows)
    Path(RESULTS_DIR / f"{prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_chroma_directory.cleanup()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
