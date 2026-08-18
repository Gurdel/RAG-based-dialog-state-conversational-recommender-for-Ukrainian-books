import ast
import json
import tempfile
import unittest
from pathlib import Path

from RAG.dm.repositories.chroma_repository import ChromaRepository
from RAG.dm.repositories.state_repository import StateRepository
from RAG.dm.utils import merge_semantic_query
from RAG.evaluation_experiment.common import normalize_nlu_frame
from RAG.evaluation_experiment.in_memory_users_repository import (
    InMemoryUsersRepository,
)
from RAG.evaluation_experiment.score_e2e_relaxed import (
    semantic_text_matches,
)
from RAG.evaluation_experiment.score_e2e_relaxed_new import (
    strict_user_visible_nlu_failures,
)
from RAG.evaluation_experiment.validate_gold_alignment import (
    audit_e2e,
    lexically_present,
    remove_unsupported_authors,
    remove_unsupported_fields,
    value_is_supported,
)
from RAG.nlu.schemas import SemanticQuery
from RAG.nlu.schemas import ParsedUtterance
from RAG.nlu.entity_extraction.mention_schemas import MentionExtraction
from RAG.nlu.validator import NLUValidator
from RAG.debug import compact_data


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LEGACY_NLU_FIELDS = {
    "free_text",
    "moods",
    "themes",
    "similar_to_authors",
    "similar_to_books",
}


class SemanticQueryTests(unittest.TestCase):

    def test_compact_debug_data_removes_empty_fields_but_keeps_zero(self):
        compact = compact_data(
            {
                "intent": "recommend_book",
                "authors": [],
                "semantic": None,
                "requested_count": 0,
                "too_many": False,
            }
        )

        self.assertEqual(
            compact,
            {
                "intent": "recommend_book",
                "requested_count": 0,
            },
        )

    def test_unresolved_author_aliases_are_deduplicated(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Фентезі ОСтапа Мирного",
            unresolved_entities={
                "authors": [
                    "Остап Мирний",
                    "ОСтапа Мирного",
                ]
            },
        )

        validated = NLUValidator.cleanup_unresolved_entities(
            parsed,
            candidates={},
        )

        self.assertEqual(
            validated.unresolved_entities.authors,
            ["Остап Мирний"],
        )

    def test_exact_category_candidate_is_promoted_from_semantic_parse(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Порадь фентезі",
            semantic_query={"text": "фентезі"},
        )

        result = NLUValidator.promote_exact_metadata_candidates(
            parsed,
            MentionExtraction(possible_categories=["фентезі"]),
            {
                "_by_mention": {
                    "categories": {
                        "фентезі": ["Фентезі", "Темне фентезі"]
                    }
                }
            },
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Фентезі"],
        )

    def test_period_phrase_is_not_promoted_to_duplicate_category(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Порадь сучасну літературу",
            structured_constraints={
                "periods": ["Сучасна література"]
            },
        )

        result = NLUValidator.promote_exact_metadata_candidates(
            parsed,
            MentionExtraction(
                possible_categories=["сучасна література"]
            ),
            {
                "_by_mention": {
                    "categories": {
                        "сучасна література": [
                            "Сучасна література"
                        ]
                    }
                }
            },
        )

        self.assertEqual(
            result.structured_constraints.categories,
            [],
        )

    def test_cross_slot_unresolved_value_is_removed(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Порадь арабську аудіокнигу",
            structured_constraints={
                "languages": ["Арабська"],
                "types": ["Аудіо"],
            },
            unresolved_entities={
                "categories": ["арабську"],
            },
        )

        result = NLUValidator.cleanup_unresolved_entities(
            parsed,
            candidates={},
        )

        self.assertEqual(result.unresolved_entities.categories, [])

    def test_thanks_overrides_false_feedback_intent(self):
        parsed = ParsedUtterance(
            intent="feedback_like",
            raw_utterance="Дуже дякую!",
            books=["Тигролови"],
        )

        result = NLUValidator.normalize_intent(parsed)

        self.assertEqual(result.intent, "acknowledgement")
        self.assertEqual(result.books, [])

    def test_context_dependent_update_keeps_clarification_intent(self):
        parsed = ParsedUtterance(
            intent="clarification_answer",
            raw_utterance="Тепер тільки 2",
            requested_count=2,
        )

        result = NLUValidator.normalize_intent(
            parsed,
            dialog_context={
                "active_constraints": {
                    "categories": ["Фентезі"]
                }
            },
        )

        self.assertEqual(result.intent, "clarification_answer")

    def test_current_semantic_text(self):
        query = SemanticQuery(
            text="про війну і пам'ять"
        )

        self.assertEqual(
            query.model_dump(),
            {
                "text": "про війну і пам'ять"
            },
        )

    def test_legacy_free_text_is_migrated(self):
        query = SemanticQuery(
            free_text="темна атмосфера",
            moods=["темна"],
            themes=["атмосфера"],
        )

        self.assertEqual(
            query.text,
            "темна атмосфера",
        )

    def test_legacy_moods_and_themes_are_fallback(self):
        query = SemanticQuery(
            moods=["меланхолійне"],
            themes=["кохання"],
        )

        self.assertEqual(
            query.text,
            "меланхолійне кохання",
        )

    def test_merge_avoids_duplicate_semantic_tokens(self):
        merged = merge_semantic_query(
            SemanticQuery(
                text="про війну"
            ),
            SemanticQuery(
                text="війну і пам'ять"
            ),
        )

        self.assertEqual(
            merged.text,
            "про війну і пам'ять",
        )

    def test_gold_frame_migrates_legacy_semantic_fields(self):
        frame = normalize_nlu_frame(
            {
                "intent": "recommend_book",
                "semantic_query": {
                    "themes": [
                        "війна",
                        "пам'ять",
                    ]
                },
            },
            "Порадь щось про війну і пам'ять",
        )

        self.assertEqual(
            frame["semantic_query"],
            {
                "text": "війна пам'ять"
            },
        )

    def test_semantic_text_uses_concept_coverage(self):
        self.assertTrue(
            semantic_text_matches(
                "книжка про війну, пам'ять і втрату",
                "історії про пам'ять та втрати під час війни",
            )
        )
        self.assertTrue(
            semantic_text_matches(
                "цікаві твори",
                "що цікаве написав",
            )
        )
        self.assertFalse(
            semantic_text_matches(
                "про війну і пам'ять",
                None,
            )
        )

    def test_relaxed_new_accepts_semantic_paraphrase(self):
        expected = normalize_nlu_frame(
            {
                "intent": "recommend_book",
                "semantic_query": {
                    "text": "про війну і пам'ять"
                },
            },
            "Порадь книгу",
        )
        actual = normalize_nlu_frame(
            {
                "intent": "recommend_book",
                "semantic_query": {
                    "text": "пам'ять під час війни"
                },
            },
            "Порадь книгу",
        )

        self.assertEqual(
            strict_user_visible_nlu_failures(expected, actual),
            [],
        )

    def test_relaxed_new_does_not_forgive_missing_slots_or_intent_aliases(self):
        expected = normalize_nlu_frame(
            {
                "intent": "recommend_book",
                "structured_constraints": {
                    "categories": ["Фентезі"]
                },
            },
            "Привіт, порадь фентезі",
        )
        actual = normalize_nlu_frame(
            {
                "intent": "greeting",
            },
            "Привіт, порадь фентезі",
        )

        paths = {
            failure["path"]
            for failure in strict_user_visible_nlu_failures(
                expected,
                actual,
            )
        }
        self.assertEqual(
            paths,
            {"intent", "structured_constraints.categories"},
        )


class EvaluationSchemaTests(unittest.TestCase):

    def test_gold_audit_accepts_two_letter_surname(self):
        self.assertTrue(
            lexically_present(
                "Галина Ів",
                "Розкажи про Демарьова, Ів і Вражливого",
            )
        )

    def test_gold_audit_rejects_weak_accidental_fuzzy_match(self):
        self.assertFalse(
            lexically_present(
                "Микола Вінграновський. Вибрані твори",
                "Мені сподобалися Кобзар і Ким ми були",
            )
        )

    def test_gold_audit_keeps_configured_orthographic_alias(self):
        self.assertTrue(
            value_is_supported(
                "books",
                "VIS-A-VIS",
                "Щось схоже на ви-са-ві?",
            )
        )

    def test_gold_author_repair_removes_empty_and_absent_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gold.txt"
            path.write_text(
                (
                    "{'intent': 'author_query', "
                    "'structured_constraints': {'authors': "
                    "['Галина Ів', '', 'Зайвий Автор']}} "
                    "-> Розкажи про Ів\n"
                ),
                encoding="utf-8",
            )

            summary = remove_unsupported_authors(path)
            expected_raw, _ = path.read_text(
                encoding="utf-8"
            ).split("->", 1)
            expected = ast.literal_eval(expected_raw.strip())

        self.assertEqual(summary["removed_author_values"], 2)
        self.assertEqual(
            expected["structured_constraints"]["authors"],
            ["Галина Ів"],
        )

    def test_gold_field_repair_keeps_century_alias_and_repairs_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gold.txt"
            path.write_text(
                (
                    "{'intent': 'recommend_book', "
                    "'structured_constraints': {"
                    "'categories': ['Зайва категорія'], "
                    "'periods': ['Література XX ст.'], "
                    "'pages_min': 111, 'pages_max': 999}} "
                    "-> Порадь книги з літератури 20 століття "
                    "на 300-450 сторінок\n"
                ),
                encoding="utf-8",
            )

            summary = remove_unsupported_fields(path)
            expected_raw, _ = path.read_text(
                encoding="utf-8"
            ).split("->", 1)
            expected = ast.literal_eval(expected_raw.strip())

        constraints = expected["structured_constraints"]
        self.assertNotIn("categories", constraints)
        self.assertEqual(
            constraints["periods"],
            ["Література XX ст."],
        )
        self.assertEqual(constraints["pages_min"], 300)
        self.assertEqual(constraints["pages_max"], 450)
        self.assertGreater(summary["total_changes"], 0)

    def assert_current_frame(self, frame):
        self.assertFalse(
            LEGACY_NLU_FIELDS.intersection(
                frame
            ),
            frame,
        )
        self.assertFalse(
            {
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
            }.intersection(frame),
            frame,
        )
        self.assertLessEqual(
            set(
                frame.get(
                    "semantic_query",
                    {},
                )
            ),
            {
                "text"
            },
        )

    def test_e2e_scenarios_use_current_nlu_schema(self):
        path = (
            REPOSITORY_ROOT
            / "RAG"
            / "evaluation_experiment"
            / "scenarios.jsonl"
        )
        for raw_line in path.read_text(
            encoding="utf-8"
        ).splitlines():
            scenario = json.loads(raw_line)
            for turn in scenario["turns"]:
                self.assert_current_frame(
                    turn["expected_nlu"]
                )

    def test_e2e_gold_entities_are_supported_by_utterance_or_context(self):
        path = (
            REPOSITORY_ROOT
            / "RAG"
            / "evaluation_experiment"
            / "scenarios.jsonl"
        )

        self.assertEqual(audit_e2e(path), [])

    def test_nlu_gold_uses_current_schema(self):
        path = (
            REPOSITORY_ROOT
            / "RAG"
            / "tests"
            / "nlu"
            / "gold"
            / "nlu_test_input.txt"
        )
        for raw_line in path.read_text(
            encoding="utf-8"
        ).splitlines():
            expected, _ = raw_line.split(
                "->",
                1,
            )
            self.assert_current_frame(
                ast.literal_eval(
                    expected.strip()
                )
            )

    def test_nlu_generation_inputs_use_current_schema(self):
        generation_dir = (
            REPOSITORY_ROOT
            / "RAG"
            / "tests"
            / "nlu"
            / "dataset_generation"
        )

        for path in (
            generation_dir
            / "tags_input"
        ).glob("*.txt"):
            for raw_line in path.read_text(
                encoding="utf-8"
            ).splitlines():
                self.assert_current_frame(
                    json.loads(raw_line)
                )

        for path in generation_dir.glob(
            "dataset_p*.jsonl"
        ):
            for raw_line in path.read_text(
                encoding="utf-8"
            ).splitlines():
                self.assert_current_frame(
                    json.loads(raw_line)[
                        "input"
                    ]
                )


class EvaluationIsolationTests(unittest.TestCase):

    def test_dialog_state_can_be_reset_between_scenarios(self):
        repository = StateRepository()
        state = repository.get(101)
        state.current_focus_author_names = [
            "Пантелеймон Куліш"
        ]
        repository.save(state)

        reset_state = repository.reset(101)

        self.assertEqual(
            reset_state.current_focus_author_names,
            [],
        )

    def test_user_feedback_is_kept_only_in_memory(self):
        repository = InMemoryUsersRepository()
        repository.save_rating(
            101,
            "tygrolovy",
            1,
        )
        self.assertEqual(
            repository.get_user_ratings(101),
            [
                {
                    "book_id": "tygrolovy",
                    "rating": 1,
                }
            ],
        )

        repository.reset_user(101)

        self.assertEqual(
            repository.get_user_ratings(101),
            [],
        )

    def test_user_embeddings_can_be_ephemeral(self):
        repository = ChromaRepository.__new__(
            ChromaRepository
        )
        repository.persist_user_profiles = False
        repository._user_embeddings = {}

        self.assertIsNone(
            repository.get_user_embedding(101)
        )

        repository.upsert_user_embedding(
            101,
            [1.0, 2.0, 3.0],
        )
        self.assertEqual(
            repository.get_user_embedding(101),
            [1.0, 2.0, 3.0],
        )

        repository.reset_user_embedding(101)
        self.assertIsNone(
            repository.get_user_embedding(101)
        )

    def test_legacy_zero_user_embedding_is_treated_as_missing(self):
        repository = ChromaRepository.__new__(
            ChromaRepository
        )
        repository.persist_user_profiles = True
        repository.users_collection = type(
            "UsersCollection",
            (),
            {
                "get": lambda self, **kwargs: {
                    "ids": ["101"],
                    "embeddings": [[0.0, 0.0, 0.0]],
                },
                "delete": lambda self, **kwargs: None,
            },
        )()

        self.assertIsNone(
            repository.get_user_embedding(101)
        )


if __name__ == "__main__":
    unittest.main()
