import json
import os
from pathlib import Path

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
    parsed_from_expected,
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
from RAG.evaluation_experiment.report_failed_e2e import (
    build_failed_report,
)
from RAG.nlg.schemas import NLGResponse


class StubNLGService:
    def generate(self, dialog_response, user_utterance=None, recommendation_books=None):
        return NLGResponse(text=f"[oracle_stub_nlg] {dialog_response.action}")


def load_rag_env() -> None:
    env_path = Path("RAG/.env")
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def build_real_nlg_service():
    from RAG.config.settings import settings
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


def build_dialog_manager():
    books_db_path = "data/gold/sqlite/books_v3.db"
    (
        temporary_chroma_directory,
        chroma_db_path,
    ) = isolated_chroma_copy(
        "data/gold/chroma/books"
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
    dm = DialogManager(
        retrieval_service=retrieval_service,
        interaction_service=interaction_service,
        state_repository=state_repository,
    )
    return (
        dm,
        books_repository,
        users_repository,
        chroma_repository,
        state_repository,
        temporary_chroma_directory,
    )


def generate_text(nlg_service, books_repository, dialog_response, user_utterance):
    recommendation_books = []
    if dialog_response.action == "recommend":
        recommendation_books = books_repository.get_books_for_nlg(
            dialog_response.recommendation_ids
        )
    return nlg_service.generate(
        dialog_response,
        user_utterance=user_utterance,
        recommendation_books=recommendation_books,
    ).text


def main() -> None:
    load_rag_env()
    scenarios = load_scenarios()
    scenario_count = len(scenarios)
    (
        dm,
        books_repository,
        users_repository,
        chroma_repository,
        state_repository,
        temporary_chroma_directory,
    ) = build_dialog_manager()
    user_base = int(
        os.getenv(
            "EVAL_USER_BASE",
            "900000000",
        )
    )
    nlg_service = (
        build_real_nlg_service()
        if os.getenv("EVAL_REAL_NLG") == "1"
        else StubNLGService()
    )
    rows = []
    recommendation_audits = []

    for scenario_index, scenario in enumerate(scenarios, start=1):
        user_id = int(scenario.get("user_id", user_base + scenario_index))
        state_repository.reset(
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
                f"[ORACLE] s {scenario_index}/{scenario_count}, "
                f"r {turn_index}/{scenario_turn_count} — "
                f"{scenario['scenario_id']}"
            )
            expected_nlu_frame = resolve_expected_nlu_context(
                turn,
                state_repository.get(user_id),
                books_repository,
            )
            parsed = parsed_from_expected(
                expected_nlu_frame,
                turn["user"],
            )
            response = dm.handle(user_id, parsed)
            actual_dm = model_dump(response)
            nlg_output = generate_text(
                nlg_service,
                books_repository,
                response,
                turn["user"],
            )
            expected_dm = turn.get("expected_dm", {})
            dm_failures = subset_compare(expected_dm, actual_dm)

            row = {
                    "scenario_id": scenario["scenario_id"],
                    "scenario_name": scenario["name"],
                    "user_id": user_id,
                    "turn_index": turn_index,
                    "user": turn["user"],
                    "mode": "oracle_nlu",
                    "expected_nlu": model_dump(parsed),
                    "actual_dm": actual_dm,
                    "expected_dm": expected_dm,
                    "nlg_output": nlg_output,
                    "dm_pass": not dm_failures,
                    "dm_failures": dm_failures,
                    "expected_behavior": turn.get("expected_behavior"),
                    "expected_recommendations": turn.get(
                        "expected_recommendations"
                    ),
                }
            audit = build_recommendation_audit(
                row,
                books_repository,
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

    write_jsonl(RESULTS_DIR / "oracle_results.jsonl", rows)
    write_jsonl(
        RESULTS_DIR / "oracle_recommendations.jsonl",
        recommendation_audits,
    )
    write_text_log(RESULTS_DIR / "oracle_log.txt", scenarios, rows)
    (
        RESULTS_DIR
        / "oracle_failed_comparison.txt"
    ).write_text(
        build_failed_report(
            rows,
            mode="ORACLE",
        ),
        encoding="utf-8",
    )
    summary = summarize(rows)
    (RESULTS_DIR / "oracle_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_chroma_directory.cleanup()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
