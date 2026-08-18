import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from RAG.config.settings import settings
from RAG.dm.clarification_service import ClarificationService
from RAG.dm.dialog_manager import DialogManager
from RAG.dm.repositories.books_repository import BooksRepository
from RAG.dm.repositories.state_repository import StateRepository
from RAG.dm.schemas import RetrievalResult
from RAG.nlu.entity_extraction.mention_schemas import MentionExtraction
from RAG.nlu.entity_extraction.mention_extractor import MentionExtractor
from RAG.nlu.parser import NLUParser
from RAG.nlu.retrieval.candidate_retriever import CandidateRetriever
from RAG.nlu.retrieval.fuzzy_matcher import FuzzyMatcher
from RAG.nlu.schemas import ParsedUtterance
from RAG.nlu.validator import NLUValidator


class FakeBooksRepository:

    def deduplicate_book_ids(self, book_ids, limit=None):
        unique = list(dict.fromkeys(book_ids))
        return unique[:limit] if limit is not None else unique

    def suggest_metadata(self, entity_type, values, limit=5):
        suggestions = {
            "authors": [
                "Остап Вишня",
                "Панас Мирний",
                "Степан Мишанич",
                "Осип Турянський",
                "Степан Любомирський",
            ],
            "books": ["Чорна рада"],
        }
        return suggestions.get(
            entity_type,
            [],
        )[:limit]

    def get_author_names_for_books(self, book_ids):
        if "focus-book" in book_ids:
            return ["Пантелеймон Куліш"]
        return []

    def get_books(self, book_ids):
        names = {
            "focus-book": "Чорна рада",
            "kulish-book": "Чорна рада",
        }
        return [
            {
                "id": book_id,
                "name": names[book_id],
            }
            for book_id in book_ids
            if book_id in names
        ]

    def get_books_for_nlg(self, book_ids):
        return self.get_books(book_ids)

    def search_book_ids(self, constraints):
        if "Пантелеймон Куліш" in constraints.authors:
            return ["kulish-book"]
        return []

    def get_authors_by_names(self, author_names):
        return [
            {
                "name": name,
            }
            for name in author_names
        ]

    def get_book_ids_by_names(self, book_names):
        return [
            "focus-book"
            for name in book_names
            if name in (
                "Чорна рада",
                "Тореадори з Васюківки",
            )
        ]


class FakeRetrievalService:

    def __init__(self):
        self.books_repository = FakeBooksRepository()
        self.last_parsed = None

    def recommend(self, user_id, parsed):
        self.last_parsed = parsed.model_copy(
            deep=True
        )
        constraints = parsed.structured_constraints
        has_constraints = any(
            [
                constraints.authors,
                constraints.categories,
                constraints.series,
                constraints.publishers,
                constraints.languages,
                constraints.periods,
                constraints.types,
                constraints.year_from is not None,
                constraints.year_to is not None,
                constraints.pages_min is not None,
                constraints.pages_max is not None,
            ]
        )
        retrieval_type = (
            "sql"
            if has_constraints
            else "semantic"
            if parsed.semantic_query.text
            else "profile"
        )
        return RetrievalResult(
            book_ids=[],
            retrieval_type=retrieval_type,
            reason="test",
            total_found=0,
            requested_count=parsed.requested_count or 5,
        )


class NoResultsRetrievalService(FakeRetrievalService):

    def recommend(self, user_id, parsed):
        self.last_parsed = parsed.model_copy(
            deep=True
        )
        return ClarificationService().no_results()


class FakeInteractionService:

    def __init__(self):
        self.ratings = []
        self.recommendations = {}

    def save_rating(self, user_id, book_id, rating):
        self.ratings.append(
            (user_id, book_id, rating)
        )

    def record_recommendations(self, user_id, book_ids):
        self.recommendations.setdefault(
            user_id,
            [],
        ).extend(book_ids)

    def get_recommended_book_ids(self, user_id, limit=None):
        book_ids = list(
            reversed(
                self.recommendations.get(
                    user_id,
                    [],
                )
            )
        )
        return book_ids[:limit] if limit is not None else book_ids


class ColdStartRetrievalService(FakeRetrievalService):

    def __init__(self, interaction_service):
        super().__init__()
        self.interaction_service = interaction_service

    def recommend(self, user_id, parsed):
        if not self.interaction_service.ratings:
            return ClarificationService().profile_cold_start()

        return RetrievalResult(
            book_ids=["kulish-book"],
            retrieval_type="profile",
            reason="user_embedding",
            total_found=1,
            requested_count=parsed.requested_count or 5,
        )


def parsed_frame(
    intent,
    utterance,
    **values,
):
    return ParsedUtterance(
        intent=intent,
        raw_utterance=utterance,
        **values,
    )


class ContextCandidateTests(unittest.TestCase):

    def test_no_results_names_active_author_and_category(self):
        parsed = parsed_frame(
            "recommend_book",
            "так, панас мирний",
            structured_constraints={
                "authors": ["Панас Мирний"],
                "categories": ["Фентезі"],
            },
        )

        message = DialogManager._no_results_message(
            parsed
        )

        self.assertEqual(
            message,
            (
                "Не знайшов у базі книг жанру «Фентезі» автора "
                "«Панас Мирний». Пошукати книги жанру «Фентезі» "
                "інших авторів чи книги автора «Панас Мирний» "
                "в інших жанрах?"
            ),
        )

    def test_mention_extractor_uses_dedicated_model(self):
        fake_client = MagicMock()
        (
            fake_client
            .chat
            .completions
            .create
            .return_value
        ) = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="{}"
                    )
                )
            ]
        )

        with patch(
            "RAG.nlu.entity_extraction.mention_extractor.client",
            fake_client,
        ):
            MentionExtractor().extract("Книги Жадана")

        request = (
            fake_client
            .chat
            .completions
            .create
            .call_args
            .kwargs
        )
        self.assertEqual(
            request["model"],
            settings.OPENAI_MENTION_MODEL,
        )
        self.assertEqual(
            request.get("reasoning_effort"),
            settings.OPENAI_MENTION_REASONING_EFFORT,
        )

    def test_pending_author_query_resumes_from_clarification_answer(self):
        interactions = FakeInteractionService()
        retrieval = FakeRetrievalService()
        states = StateRepository()
        manager = DialogManager(
            retrieval_service=retrieval,
            interaction_service=interactions,
            state_repository=states,
        )
        state = states.get(71)
        state.pending_action = "author_query"
        state.pending_slots = ["authors"]
        states.save(state)

        response = manager.handle(
            71,
            parsed_frame(
                "clarification_answer",
                "Пантелеймон Куліш",
                structured_constraints={
                    "authors": ["Пантелеймон Куліш"]
                },
            ),
        )

        self.assertEqual(response.action, "message")
        self.assertEqual(
            response.message,
            "Користувач запитує інформацію про автора.",
        )
        self.assertIsNone(retrieval.last_parsed)

    def test_acknowledgement_does_not_save_rating(self):
        interactions = FakeInteractionService()
        manager = DialogManager(
            retrieval_service=FakeRetrievalService(),
            interaction_service=interactions,
            state_repository=StateRepository(),
        )

        response = manager.handle(
            72,
            parsed_frame(
                "acknowledgement",
                "Дякую",
            ),
        )

        self.assertEqual(response.reason, "acknowledgement")
        self.assertEqual(interactions.ratings, [])

    def test_validator_preserves_self_contained_new_searches(self):
        cases = (
            (
                "Покажи 2 книги Ліни Костенко",
                {
                    "structured_constraints": {
                        "authors": ["Ліна Костенко"],
                    },
                    "requested_count": 2,
                },
            ),
            (
                "Хочу книжку про війну, пам'ять і втрату",
                {
                    "semantic_query": {
                        "text": "про війну, пам'ять і втрату",
                    },
                },
            ),
            (
                "Дай нуль книг поезії",
                {
                    "structured_constraints": {
                        "categories": ["Поезія"],
                    },
                    "requested_count": 0,
                },
            ),
        )

        for utterance, values in cases:
            with self.subTest(utterance=utterance):
                parsed = parsed_frame(
                    "recommend_book",
                    utterance,
                    **values,
                )

                normalized = NLUValidator.normalize_intent(
                    parsed,
                    dialog_context={
                        "active_constraints": {
                            "periods": ["Сучасна література"],
                        },
                    },
                )

                self.assertEqual(
                    normalized.intent,
                    "recommend_book",
                )

    def test_validator_does_not_override_new_search_for_pending_state(self):
        cases = (
            (
                "author_query",
                "recommend_book",
                "Порадь 2 книги Ліни Костенко",
                {
                    "structured_constraints": {
                        "authors": ["Ліна Костенко"],
                    },
                    "requested_count": 2,
                },
            ),
            (
                "book_query",
                "similar_book",
                "Порадь щось схоже на Тигролови",
                {
                    "books": ["Тигролови"],
                },
            ),
            (
                "profile_cold_start",
                "recommend_book",
                "Порадь містичні книги",
                {
                    "structured_constraints": {
                        "categories": ["Містичні книги"],
                    },
                },
            ),
        )

        for pending_action, intent, utterance, values in cases:
            with self.subTest(pending_action=pending_action):
                parsed = parsed_frame(
                    intent,
                    utterance,
                    **values,
                )

                normalized = NLUValidator.normalize_intent(
                    parsed,
                    dialog_context={
                        "pending_action": pending_action,
                    },
                )

                self.assertEqual(
                    normalized.intent,
                    intent,
                )

    def test_validator_resumes_real_pending_answers(self):
        author = NLUValidator.normalize_intent(
            parsed_frame(
                "clarification_answer",
                "Пантелеймон Куліш",
                structured_constraints={
                    "authors": ["Пантелеймон Куліш"],
                },
            ),
            dialog_context={
                "pending_action": "author_query",
                "pending_slots": ["authors"],
            },
        )
        book = NLUValidator.normalize_intent(
            parsed_frame(
                "clarification_answer",
                "Тигролови",
                books=["Тигролови"],
            ),
            dialog_context={
                "pending_action": "book_query",
                "pending_slots": ["books"],
            },
        )
        cold_start = NLUValidator.normalize_intent(
            parsed_frame(
                "clarification_answer",
                "Краще фентезі",
                structured_constraints={
                    "categories": ["Фентезі"],
                },
            ),
            dialog_context={
                "pending_action": "profile_cold_start",
                "pending_slots": ["categories"],
            },
        )

        self.assertEqual(author.intent, "author_query")
        self.assertEqual(book.intent, "book_query")
        self.assertEqual(cold_start.intent, "clarification_answer")

    def test_explicit_recommendation_target_overrides_clarification_intent(self):
        explicit = NLUValidator.normalize_intent(
            parsed_frame(
                "clarification_answer",
                "Тепер порекомендуй 4 книги жанру фентезі",
                structured_constraints={
                    "categories": ["Фентезі"],
                },
                requested_count=4,
            ),
            dialog_context={
                "active_constraints": {
                    "authors": ["Панас Мирний"],
                },
            },
        )
        contextual = NLUValidator.normalize_intent(
            parsed_frame(
                "clarification_answer",
                "Порадь ще 2",
                requested_count=2,
            ),
            dialog_context={
                "active_constraints": {
                    "authors": ["Панас Мирний"],
                },
            },
        )

        self.assertEqual(explicit.intent, "recommend_book")
        self.assertEqual(contextual.intent, "clarification_answer")

    def test_parser_adds_context_after_explicit_candidates(self):
        candidates = {
            "authors": ["Новий Автор"],
            "books": ["Нова книга"],
            "categories": [],
            "series": [],
            "publishers": [],
            "_by_mention": {},
        }
        enriched = NLUParser._add_context_candidates(
            candidates,
            {
                "current_focus_authors": [
                    "Пантелеймон Куліш"
                ],
                "current_focus_books": [
                    "Чорна рада"
                ],
                "last_recommended_books": [
                    "Нова книга",
                    "Тигролови",
                ],
                "pending_candidates": {
                    "authors": [
                        "Микола Куліш"
                    ]
                },
            },
        )

        self.assertEqual(
            enriched["authors"],
            [
                "Новий Автор",
                "Пантелеймон Куліш",
                "Микола Куліш",
            ],
        )
        self.assertEqual(
            enriched["books"],
            [
                "Нова книга",
                "Чорна рада",
                "Тигролови",
            ],
        )

    def test_candidate_retriever_recovers_multitoken_catalog_categories(self):
        retriever = CandidateRetriever(
            settings.BOOKS_DB_PATH
        )

        love_mentions = retriever.enrich_exact_category_mentions(
            MentionExtraction(),
            "Порекомендуй 7 меланхолійних книг про кохання",
        )
        prose_mentions = retriever.enrich_exact_category_mentions(
            MentionExtraction(),
            "Хочу 25 рекомендацій сучасної прози",
        )

        self.assertIn(
            "книг про кохання",
            love_mentions.possible_categories,
        )
        self.assertIn(
            "сучасної прози",
            prose_mentions.possible_categories,
        )
        self.assertIn(
            "Книги про кохання",
            retriever.retrieve(love_mentions)["categories"],
        )
        self.assertIn(
            "Сучасна проза",
            retriever.retrieve(prose_mentions)["categories"],
        )

    def test_category_enrichment_does_not_add_broader_duplicate(self):
        retriever = CandidateRetriever(
            settings.BOOKS_DB_PATH
        )
        mentions = MentionExtraction(
            possible_categories=["фентезі"],
        )

        enriched = retriever.enrich_exact_category_mentions(
            mentions,
            "Тепер порекомендуй 4 книги жанру фентезі",
        )

        self.assertEqual(
            enriched.possible_categories,
            ["фентезі"],
        )

    def test_exact_category_promotion_removes_only_its_semantic_phrase(self):
        parsed = parsed_frame(
            "recommend_book",
            "Порекомендуй меланхолійних книг про кохання",
            semantic_query={
                "text": "меланхолійні книги про кохання",
            },
        )
        mentions = MentionExtraction(
            possible_categories=[
                "книг про кохання",
            ],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "книг про кохання": [
                        "Книги про кохання",
                    ],
                },
            },
        }

        promoted = NLUValidator.promote_exact_metadata_candidates(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(
            promoted.structured_constraints.categories,
            ["Книги про кохання"],
        )
        self.assertEqual(
            promoted.semantic_query.text,
            "меланхолійні",
        )

    def test_cleanup_drops_category_phrase_already_used_semantically(self):
        parsed = parsed_frame(
            "recommend_book",
            "Хочу книжку про війну, пам'ять і втрату",
            semantic_query={
                "text": "війна, пам'ять і втрата",
            },
            unresolved_entities={
                "categories": ["книги про війну"],
            },
        )

        cleaned = NLUValidator.cleanup_unresolved_entities(
            parsed,
            {},
        )

        self.assertEqual(
            cleaned.unresolved_entities.categories,
            [],
        )

    def test_cleanup_drops_generic_category_phrase_resolved_as_period(self):
        parsed = parsed_frame(
            "recommend_book",
            "Порадь сучасні книги",
            structured_constraints={
                "periods": ["Сучасна література"],
            },
            unresolved_entities={
                "categories": ["сучасні книги"],
            },
        )

        cleaned = NLUValidator.cleanup_unresolved_entities(
            parsed,
            {},
        )

        self.assertEqual(
            cleaned.unresolved_entities.categories,
            [],
        )

    def test_validator_canonicalizes_contextual_inflection(self):
        parsed = parsed_frame(
            "author_query",
            "Про Пантелеймона",
            structured_constraints={
                "authors": [
                    "Пантелеймона"
                ]
            },
        )

        validated = NLUValidator.validate_allowed_values(
            parsed=parsed,
            allowed_languages=[],
            allowed_periods=[],
            allowed_types=[],
            allowed_authors=[
                "Пантелеймон Куліш"
            ],
            allowed_books=[],
            allowed_categories=[],
            allowed_series=[],
            allowed_publishers=[],
        )

        self.assertEqual(
            validated.structured_constraints.authors,
            ["Пантелеймон Куліш"],
        )
        self.assertEqual(
            validated.unresolved_entities.authors,
            [],
        )

    def test_parser_keeps_author_restored_from_dialog_context(self):
        parser = NLUParser.__new__(
            NLUParser
        )
        parser.languages = []
        parser.periods = []
        parser.types = []
        parser.mention_extractor = MagicMock()
        parser.mention_extractor.extract.return_value = (
            MentionExtraction(
                possible_authors=["автора"]
            )
        )
        parser.candidates = MagicMock()
        parser.candidates.retrieve.return_value = {
            "authors": [],
            "books": [],
            "categories": [],
            "series": [],
            "publishers": [],
            "_by_mention": {
                "authors": {},
                "books": {},
                "categories": {},
                "series": {},
                "publishers": {},
            },
        }
        response_data = {
            "intent": "author_query",
            "structured_constraints": {
                "authors": [
                    "Пантелеймон Куліш"
                ]
            },
            "semantic_query": {
                "text": None
            },
            "books": [],
            "unresolved_entities": {},
            "raw_utterance": (
                "А що відомо про автора?"
            ),
        }
        fake_client = MagicMock()
        (
            fake_client
            .chat
            .completions
            .create
            .return_value
        ) = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            response_data,
                            ensure_ascii=False,
                        )
                    )
                )
            ]
        )

        with patch(
            "RAG.nlu.parser.client",
            fake_client,
        ):
            parsed = parser.parse(
                "А що відомо про автора?",
                dialog_context={
                    "current_focus_authors": [
                        "Пантелеймон Куліш"
                    ]
                },
            )

        request = (
            fake_client
            .chat
            .completions
            .create
            .call_args
            .kwargs
        )
        self.assertEqual(
            request["model"],
            settings.OPENAI_NLU_MODEL,
        )
        self.assertEqual(
            request.get("reasoning_effort"),
            settings.OPENAI_NLU_REASONING_EFFORT,
        )

        self.assertEqual(
            parsed.structured_constraints.authors,
            ["Пантелеймон Куліш"],
        )
        self.assertEqual(
            parsed.unresolved_entities.authors,
            [],
        )


class UkrainianAliasTests(unittest.TestCase):

    def test_author_inflections_resolve_deterministically(self):
        authors = [
            "Володимир Куліш",
            "Микола Куліш",
            "Пантелеймон Куліш",
        ]
        self.assertEqual(
            FuzzyMatcher.match(
                "Куліша",
                authors,
            ),
            authors,
        )
        self.assertEqual(
            FuzzyMatcher.match(
                "Пантелеймона",
                authors,
            ),
            ["Пантелеймон Куліш"],
        )

    def test_exact_category_alias_wins_over_broader_categories(self):
        categories = [
            "Книги жанру фентезі",
            "Темне фентезі",
            "Фентезі",
        ]
        self.assertEqual(
            FuzzyMatcher.match(
                "фентезі",
                categories,
            ),
            ["Фентезі"],
        )

    def test_candidate_order_is_stable(self):
        retriever = CandidateRetriever.__new__(
            CandidateRetriever
        )
        retriever.authors = [
            "Володимир Куліш",
            "Микола Куліш",
            "Пантелеймон Куліш",
        ]
        retriever.books = []
        retriever.publishers = []
        retriever.series = []
        retriever.categories = []
        mentions = MentionExtraction(
            possible_authors=[
                "Куліша",
                "Пантелеймона",
            ]
        )

        first = retriever.retrieve(
            mentions
        )["authors"]
        second = retriever.retrieve(
            mentions
        )["authors"]

        self.assertEqual(first, second)
        self.assertEqual(
            first,
            [
                "Володимир Куліш",
                "Микола Куліш",
                "Пантелеймон Куліш",
            ],
        )

    def test_pending_author_filter_understands_inflection(self):
        repository = BooksRepository(
            ":memory:"
        )
        candidates = [
            "Пантелеймон Куліш",
            "Микола Куліш",
            "Володимир Куліш",
        ]

        self.assertEqual(
            repository.filter_author_names(
                "Маю на увазі Пантелеймона",
                candidates,
            ),
            ["Пантелеймон Куліш"],
        )


class DialogContextAndSearchTests(unittest.TestCase):

    def setUp(self):
        self.retrieval = FakeRetrievalService()
        self.states = StateRepository()
        self.interactions = FakeInteractionService()
        self.manager = DialogManager(
            retrieval_service=self.retrieval,
            interaction_service=self.interactions,
            state_repository=self.states,
        )

    def test_contextual_unresolved_author_is_promoted_before_rejection(self):
        state = self.states.get(1)
        state.current_focus_author_names = [
            "Пантелеймон Куліш"
        ]
        parsed = parsed_frame(
            "author_query",
            "А що відомо про Пантелеймона?",
            unresolved_entities={
                "authors": [
                    "Пантелеймона"
                ]
            },
        )

        response = self.manager.handle(
            1,
            parsed,
        )

        self.assertEqual(
            response.action,
            "message",
        )
        self.assertEqual(
            parsed.structured_constraints.authors,
            ["Пантелеймон Куліш"],
        )
        self.assertEqual(
            parsed.unresolved_entities.authors,
            [],
        )

    def test_explicit_unknown_author_is_not_replaced_by_context(self):
        state = self.states.get(2)
        state.current_focus_author_names = [
            "Пантелеймон Куліш"
        ]
        parsed = parsed_frame(
            "author_query",
            "Розкажи про автора Омара Хаяма",
            unresolved_entities={
                "authors": [
                    "Омар Хаям"
                ]
            },
        )

        response = self.manager.handle(
            2,
            parsed,
        )

        self.assertEqual(
            response.action,
            "clarification",
        )
        self.assertEqual(
            response.pending_action,
            "resolve_metadata",
        )
        self.assertIn(
            "Панас Мирний",
            response.pending_candidates["authors"],
        )

    def test_unresolved_author_is_not_ignored_when_category_is_valid(self):
        parsed = parsed_frame(
            "recommend_book",
            "Порекомендуй фентезі Остапа Мирного",
            structured_constraints={
                "categories": ["Фентезі"]
            },
            unresolved_entities={
                "authors": ["Остап Мирний"]
            },
        )

        response = self.manager.handle(
            20,
            parsed,
        )

        self.assertEqual(
            response.action,
            "clarification",
        )
        self.assertEqual(
            response.pending_action,
            "resolve_metadata",
        )
        self.assertIn(
            "Не знайшов автора",
            response.message,
        )
        self.assertEqual(
            self.states.get(20).current_constraints.categories,
            ["Фентезі"],
        )

        follow_up = parsed_frame(
            "clarification_answer",
            "Панас Мирний",
            structured_constraints={
                "authors": ["Панас Мирний"]
            },
        )
        recommendation = self.manager.handle(
            20,
            follow_up,
        )

        self.assertEqual(
            recommendation.action,
            "recommend",
        )
        self.assertEqual(
            self.retrieval.last_parsed.structured_constraints.authors,
            ["Панас Мирний"],
        )
        self.assertEqual(
            self.retrieval.last_parsed.structured_constraints.categories,
            ["Фентезі"],
        )

    def test_no_results_then_other_genres_keeps_only_confirmed_author(self):
        retrieval = NoResultsRetrievalService()
        states = StateRepository()
        manager = DialogManager(
            retrieval_service=retrieval,
            interaction_service=FakeInteractionService(),
            state_repository=states,
        )

        manager.handle(
            22,
            parsed_frame(
                "recommend_book",
                "Порекомендуй фентезі Остапа Мирного",
                structured_constraints={
                    "categories": ["Фентезі"],
                },
                unresolved_entities={
                    "authors": ["Остап Мирний"],
                },
            ),
        )
        no_results = manager.handle(
            22,
            parsed_frame(
                "clarification_answer",
                "Так, Панас",
                structured_constraints={
                    "authors": ["Панас Мирний"],
                },
            ),
        )

        self.assertEqual(
            no_results.pending_action,
            "relax_constraints",
        )
        self.assertEqual(
            no_results.pending_slots,
            ["authors", "categories"],
        )

        manager.handle(
            22,
            parsed_frame(
                "recommend_book",
                "в інших жарнах",
                semantic_query={
                    "text": "в інших жарнах",
                },
                unresolved_entities={
                    "categories": ["жарнах"],
                },
            ),
        )

        relaxed = retrieval.last_parsed
        self.assertEqual(
            relaxed.structured_constraints.authors,
            ["Панас Мирний"],
        )
        self.assertEqual(
            relaxed.structured_constraints.categories,
            [],
        )
        self.assertIsNone(
            relaxed.semantic_query.text
        )
        self.assertEqual(
            relaxed.unresolved_entities.categories,
            [],
        )

    def test_other_authors_keeps_category_and_drops_author(self):
        state = self.states.get(23)
        state.current_constraints.authors = [
            "Панас Мирний"
        ]
        state.current_constraints.categories = [
            "Фентезі"
        ]
        state.pending_action = "relax_constraints"
        state.pending_slots = [
            "authors",
            "categories",
        ]

        self.manager.handle(
            23,
            parsed_frame(
                "recommend_book",
                "тоді інших авторів",
                semantic_query={
                    "text": "інші автори",
                },
            ),
        )

        constraints = (
            self.retrieval.last_parsed
            .structured_constraints
        )
        self.assertEqual(constraints.authors, [])
        self.assertEqual(
            constraints.categories,
            ["Фентезі"],
        )

    def test_fuzzy_metadata_suggestions_return_top_five_authors(self):
        repository = BooksRepository(
            settings.BOOKS_DB_PATH
        )

        suggestions = repository.suggest_metadata(
            "authors",
            ["Остап Мирний"],
        )

        self.assertEqual(len(suggestions), 5)
        self.assertIn(
            "Панас Мирний",
            suggestions,
        )

    def test_book_suggestions_reject_unrelated_partial_word_matches(self):
        repository = BooksRepository(
            settings.BOOKS_DB_PATH
        )

        self.assertEqual(
            repository.suggest_metadata(
                "books",
                ["Відьмак", "Гаррі Поттер"],
            ),
            [],
        )
        self.assertEqual(
            repository.suggest_metadata(
                "books",
                ["Тореадори з Васюківка"],
            ),
            ["Тореадори з Васюківки"],
        )

    def test_book_suggestions_prioritize_informative_title_tokens(self):
        repository = BooksRepository(
            settings.BOOKS_DB_PATH
        )

        suggestions = repository.suggest_metadata(
            "books",
            ["збірка рубаї"],
        )

        self.assertTrue(suggestions)
        self.assertEqual(
            suggestions[0],
            (
                "Петро Сорока. Вибрані твори. Том 1. "
                "Поезії, рубаї, вірші, казки та оповідання для дітей"
            ),
        )
        self.assertNotEqual(
            suggestions[0],
            "Збірка «Ротації»",
        )

    def test_real_book_repository_collapses_editions_by_work(self):
        repository = BooksRepository(
            settings.BOOKS_DB_PATH
        )
        poviya_ids = (
            repository.get_book_ids_by_names(
                ["Повія"]
            )
        )
        all_poviya_ids = (
            repository.search_book_ids(
                ParsedUtterance(
                    intent="recommend_book",
                    raw_utterance="Книги Панаса Мирного",
                    structured_constraints={
                        "authors": ["Панас Мирний"],
                    },
                ).structured_constraints
            )
        )
        poviya_editions = [
            book_id
            for book_id in all_poviya_ids
            if repository.get_books([book_id])[0]["name"]
            == "Повія"
        ]

        self.assertTrue(poviya_ids)
        self.assertGreater(len(poviya_editions), 1)
        self.assertEqual(
            len(
                repository.deduplicate_book_ids(
                    poviya_editions
                )
            ),
            1,
        )

    def test_work_key_normalizes_latin_i_in_ukrainian_title(self):
        repository = BooksRepository(
            settings.BOOKS_DB_PATH
        )
        ids = [
            "lisova-pisnja-1853170",
            "lisova-pisnja-2346517",
        ]

        keys = repository.get_work_keys(ids)

        self.assertEqual(
            keys[ids[0]],
            keys[ids[1]],
        )
        self.assertEqual(
            repository.deduplicate_book_ids(ids),
            [ids[0]],
        )

    def test_recommendation_history_is_scoped_to_current_user(self):
        self.interactions.record_recommendations(
            24,
            ["kulish-book"],
        )
        self.interactions.record_recommendations(
            25,
            ["focus-book"],
        )

        response = self.manager.handle(
            24,
            parsed_frame(
                "recommendation_history",
                "Що ти рекомендував раніше?",
            ),
        )

        self.assertEqual(response.action, "message")
        self.assertEqual(
            response.reason,
            "recommendation_history",
        )
        self.assertEqual(
            [
                book["id"]
                for book in response.payload["books"]
            ],
            ["kulish-book"],
        )

    def test_new_recommendation_cancels_metadata_resolution(self):
        self.manager.handle(
            21,
            parsed_frame(
                "recommend_book",
                "Порекомендуй фентезі Остапа Мирного",
                structured_constraints={
                    "categories": ["Фентезі"]
                },
                unresolved_entities={
                    "authors": ["Остап Мирний"]
                },
            ),
        )

        response = self.manager.handle(
            21,
            parsed_frame(
                "recommend_book",
                "Ні, краще китайську мангу",
                semantic_query={
                    "text": "китайська манга"
                },
            ),
        )

        self.assertEqual(response.action, "recommend")
        self.assertEqual(
            self.retrieval.last_parsed.semantic_query.text,
            "китайська манга",
        )
        self.assertEqual(
            self.retrieval.last_parsed.structured_constraints.categories,
            [],
        )
        self.assertIsNone(
            self.states.get(21).pending_action
        )

    def test_new_recommendation_does_not_inherit_old_filters_or_text(self):
        state = self.states.get(3)
        state.current_constraints.periods = [
            "Сучасна література"
        ]
        state.current_semantic_query.text = (
            "меланхолійна атмосфера"
        )
        parsed = parsed_frame(
            "recommend_book",
            "Дай нуль книг поезії",
            structured_constraints={
                "categories": ["Поезія"]
            },
            requested_count=0,
        )

        response = self.manager.handle(
            3,
            parsed,
        )

        self.assertEqual(response.action, "recommend")
        self.assertEqual(
            self.retrieval.last_parsed.structured_constraints.categories,
            ["Поезія"],
        )
        self.assertEqual(
            self.retrieval.last_parsed.structured_constraints.periods,
            [],
        )
        self.assertIsNone(
            self.retrieval.last_parsed.semantic_query.text
        )

    def test_profile_request_starts_with_clean_search_state(self):
        state = self.states.get(4)
        state.current_constraints.authors = [
            "Ліна Костенко"
        ]
        state.current_semantic_query.text = "поезія"
        parsed = parsed_frame(
            "recommend_book",
            "Тепер порадь 4 книги для мене",
            requested_count=4,
        )

        response = self.manager.handle(
            4,
            parsed,
        )

        self.assertEqual(
            response.retrieval_type,
            "profile",
        )
        self.assertEqual(
            self.retrieval.last_parsed.structured_constraints.authors,
            [],
        )
        self.assertIsNone(
            self.retrieval.last_parsed.semantic_query.text
        )

    def test_clarification_still_merges_with_current_search(self):
        state = self.states.get(5)
        state.current_constraints.periods = [
            "Сучасна література"
        ]
        parsed = parsed_frame(
            "clarification_answer",
            "Краще фентезі",
            structured_constraints={
                "categories": ["Фентезі"]
            },
        )

        self.manager.handle(
            5,
            parsed,
        )

        constraints = (
            self.retrieval
            .last_parsed
            .structured_constraints
        )
        self.assertEqual(
            constraints.periods,
            ["Сучасна література"],
        )
        self.assertEqual(
            constraints.categories,
            ["Фентезі"],
        )

    def test_profile_cold_start_accepts_liked_books_and_recommends(self):
        interactions = FakeInteractionService()
        retrieval = ColdStartRetrievalService(
            interactions
        )
        states = StateRepository()
        manager = DialogManager(
            retrieval_service=retrieval,
            interaction_service=interactions,
            state_repository=states,
        )

        clarification = manager.handle(
            6,
            parsed_frame(
                "recommend_book",
                "Порадь щось для мене",
            ),
        )

        self.assertEqual(
            clarification.action,
            "clarification",
        )
        self.assertEqual(
            clarification.pending_action,
            "profile_cold_start",
        )

        recommendation = manager.handle(
            6,
            parsed_frame(
                "feedback_like",
                "Мені сподобалася Чорна рада",
                books=["Чорна рада"],
            ),
        )

        self.assertEqual(
            interactions.ratings,
            [(6, "focus-book", 2)],
        )
        self.assertEqual(
            recommendation.action,
            "recommend",
        )
        self.assertEqual(
            recommendation.retrieval_type,
            "profile",
        )
        self.assertEqual(
            interactions.recommendations,
            {
                6: ["kulish-book"],
            },
        )
        self.assertIsNone(
            states.get(6).pending_action
        )

    def test_partial_cold_start_uses_resolved_book_and_does_not_block(self):
        interactions = FakeInteractionService()
        retrieval = ColdStartRetrievalService(
            interactions
        )
        states = StateRepository()
        manager = DialogManager(
            retrieval_service=retrieval,
            interaction_service=interactions,
            state_repository=states,
        )
        manager.handle(
            7,
            parsed_frame(
                "recommend_book",
                "Що порекомендуєш почитати?",
            ),
        )

        response = manager.handle(
            7,
            parsed_frame(
                "clarification_answer",
                "Відьмак, Гаррі Поттер, Тореадори з Васюківки",
                books=["Тореадори з Васюківки"],
                unresolved_entities={
                    "books": ["Відьмак", "Гаррі Поттер"],
                },
            ),
        )

        self.assertEqual(
            interactions.ratings,
            [(7, "focus-book", 2)],
        )
        self.assertEqual(response.action, "recommend")
        self.assertEqual(response.retrieval_type, "profile")
        self.assertIn(
            "Врахував у ваших уподобаннях: «Тореадори з Васюківки»",
            response.message,
        )
        self.assertIn("«Відьмак»", response.message)
        self.assertIn("«Гаррі Поттер»", response.message)
        self.assertIsNone(states.get(7).pending_action)

    def test_metadata_resolution_resumes_profile_cold_start(self):
        interactions = FakeInteractionService()
        retrieval = ColdStartRetrievalService(
            interactions
        )
        states = StateRepository()
        manager = DialogManager(
            retrieval_service=retrieval,
            interaction_service=interactions,
            state_repository=states,
        )
        manager.handle(
            8,
            parsed_frame(
                "recommend_book",
                "Що порекомендуєш почитати?",
            ),
        )
        clarification = manager.handle(
            8,
            parsed_frame(
                "clarification_answer",
                "Чорна рдаа",
                unresolved_entities={
                    "books": ["Чорна рдаа"],
                },
            ),
        )

        self.assertEqual(
            clarification.pending_action,
            "resolve_metadata",
        )
        self.assertEqual(
            states.get(8).pending_resume_action,
            "profile_cold_start",
        )

        recommendation = manager.handle(
            8,
            parsed_frame(
                "clarification_answer",
                "Чорна рада",
                books=["Чорна рада"],
            ),
        )

        self.assertEqual(
            interactions.ratings,
            [(8, "focus-book", 2)],
        )
        self.assertEqual(recommendation.action, "recommend")
        self.assertEqual(recommendation.retrieval_type, "profile")
        self.assertIsNone(states.get(8).pending_action)


if __name__ == "__main__":
    unittest.main()
