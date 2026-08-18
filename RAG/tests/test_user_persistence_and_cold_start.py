import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

from RAG.dm.clarification_service import ClarificationService
from RAG.dm.schemas import DialogResponse
from RAG.dm.repositories.users_repository import UsersRepository
from RAG.dm.retrieval_service import RetrievalService
from RAG.dm.user_profile_service import UserProfileService
from RAG.nlg.nlg_service import NLGService
from RAG.nlg.schemas import BookForNLG
from RAG.nlg.schemas import RecommendationContext
from RAG.nlu.schemas import ParsedUtterance


SCHEMA = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    display_name TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE books (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE user_ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    book_id TEXT NOT NULL,
    rating INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id),
    FOREIGN KEY (book_id) REFERENCES books(id),
    CHECK (rating >= -2 AND rating <= 2),
    UNIQUE(user_id, book_id)
);
CREATE TABLE user_interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    book_id TEXT NOT NULL,
    interaction_type TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id),
    FOREIGN KEY (book_id) REFERENCES books(id)
);
"""


class UsersRepositoryTests(unittest.TestCase):

    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.db_path = str(
            Path(self.temporary_directory.name)
            / "users.db"
        )
        conn = sqlite3.connect(self.db_path)
        conn.executescript(SCHEMA)
        conn.execute(
            "INSERT INTO books (id, name) VALUES (?, ?)",
            ("book-1", "Книга"),
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_user_is_created_by_id_with_optional_fields_empty(self):
        repository = UsersRepository(self.db_path)

        repository.ensure_user(42)

        conn = sqlite3.connect(self.db_path)
        row = conn.execute(
            "SELECT id, username, display_name FROM users WHERE id = ?",
            (42,),
        ).fetchone()
        conn.close()
        self.assertEqual(
            row,
            (42, None, None),
        )

    def test_activity_writes_create_user_and_keep_foreign_keys_valid(self):
        repository = UsersRepository(self.db_path)

        repository.save_rating(51, "book-1", 2)
        repository.add_interaction(
            52,
            "book-1",
            "select",
        )

        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        users = conn.execute(
            "SELECT id FROM users ORDER BY id"
        ).fetchall()
        violations = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()
        conn.close()
        self.assertEqual(users, [(51,), (52,)])
        self.assertEqual(violations, [])

    def test_existing_orphan_activity_is_backfilled_on_startup(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO user_ratings (user_id, book_id, rating)
            VALUES (?, ?, ?)
            """,
            (77, "book-1", 2),
        )
        conn.commit()
        conn.close()

        UsersRepository(self.db_path)

        conn = sqlite3.connect(self.db_path)
        user = conn.execute(
            "SELECT id FROM users WHERE id = ?",
            (77,),
        ).fetchone()
        conn.execute("PRAGMA foreign_keys = ON")
        violations = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()
        conn.close()
        self.assertEqual(user, (77,))
        self.assertEqual(violations, [])

    def test_recommendation_interactions_are_returned_newest_first(self):
        repository = UsersRepository(self.db_path)
        repository.add_interaction(
            81,
            "book-1",
            "recommend",
        )
        repository.add_interaction(
            81,
            "book-1",
            "select",
        )
        repository.add_interaction(
            81,
            "book-1",
            "recommend",
        )

        self.assertEqual(
            repository.get_interaction_book_ids(
                81,
                interaction_type="recommend",
            ),
            ["book-1", "book-1"],
        )


class UserProfileTests(unittest.TestCase):

    def test_profile_is_weighted_sum_without_normalization(self):
        users_repository = MagicMock()
        users_repository.get_user_ratings.return_value = [
            {"book_id": "liked", "rating": 2},
            {"book_id": "disliked", "rating": -2},
        ]
        chroma_repository = MagicMock()
        chroma_repository.get_book_embeddings.return_value = {
            "liked": [3.0, 4.0],
            "disliked": [1.0, 2.0],
        }
        service = UserProfileService(
            users_repository,
            chroma_repository,
        )

        profile = service.rebuild_profile(1)

        self.assertEqual(profile, [4.0, 4.0])
        chroma_repository.upsert_user_embedding.assert_called_once_with(
            user_id=1,
            embedding=[4.0, 4.0],
        )

    def test_profile_is_removed_when_user_has_no_ratings(self):
        users_repository = MagicMock()
        users_repository.get_user_ratings.return_value = []
        chroma_repository = MagicMock()
        service = UserProfileService(
            users_repository,
            chroma_repository,
        )

        self.assertIsNone(service.rebuild_profile(1))
        chroma_repository.reset_user_embedding.assert_called_once_with(1)

    def test_zero_weighted_sum_is_not_stored_as_profile(self):
        users_repository = MagicMock()
        users_repository.get_user_ratings.return_value = [
            {"book_id": "first", "rating": 2},
            {"book_id": "second", "rating": -2},
        ]
        chroma_repository = MagicMock()
        chroma_repository.get_book_embeddings.return_value = {
            "first": [1.0, 2.0],
            "second": [1.0, 2.0],
        }
        service = UserProfileService(
            users_repository,
            chroma_repository,
        )

        self.assertIsNone(service.rebuild_profile(1))
        chroma_repository.reset_user_embedding.assert_called_once_with(1)
        chroma_repository.upsert_user_embedding.assert_not_called()


class ProfileColdStartTests(unittest.TestCase):

    def test_novelty_filter_prefers_unseen_works_not_only_unseen_editions(self):
        books_repository = MagicMock()
        books_repository.deduplicate_book_ids.side_effect = (
            lambda book_ids: list(dict.fromkeys(book_ids))
        )
        books_repository.get_work_keys.side_effect = (
            lambda book_ids: {
                book_id: {
                    "old-edition": "повія::панас мирний",
                    "new-edition": "повія::панас мирний",
                    "fresh-book": "серед степів::панас мирний",
                }[book_id]
                for book_id in book_ids
            }
        )
        users_repository = MagicMock()
        users_repository.get_interaction_book_ids.return_value = [
            "old-edition"
        ]
        users_repository.get_user_ratings.return_value = []
        service = RetrievalService(
            books_repository=books_repository,
            chroma_repository=MagicMock(),
            ranking_service=MagicMock(),
            clarification_service=ClarificationService(),
            users_repository=users_repository,
        )

        selected, total = service._novelty_first(
            1,
            ["new-edition", "fresh-book"],
            2,
        )

        self.assertEqual(
            selected,
            ["fresh-book", "new-edition"],
        )
        self.assertEqual(total, 2)

    def test_novelty_filter_excludes_rated_works_and_other_editions(self):
        books_repository = MagicMock()
        books_repository.deduplicate_book_ids.side_effect = (
            lambda book_ids: list(dict.fromkeys(book_ids))
        )
        work_keys = {
            "liked-edition": "тореадори::всеволод нестайко",
            "another-edition": "тореадори::всеволод нестайко",
            "fresh-book": "інший твір::інший автор",
        }
        books_repository.get_work_keys.side_effect = (
            lambda book_ids: {
                book_id: work_keys[book_id]
                for book_id in book_ids
            }
        )
        users_repository = MagicMock()
        users_repository.get_interaction_book_ids.return_value = []
        users_repository.get_user_ratings.return_value = [
            {
                "book_id": "liked-edition",
                "rating": 2,
            }
        ]
        service = RetrievalService(
            books_repository=books_repository,
            chroma_repository=MagicMock(),
            ranking_service=MagicMock(),
            clarification_service=ClarificationService(),
            users_repository=users_repository,
        )

        selected, total = service._novelty_first(
            1,
            ["another-edition", "fresh-book"],
            2,
        )

        self.assertEqual(selected, ["fresh-book"])
        self.assertEqual(total, 1)

    def test_default_recommendation_count_is_five(self):
        service = RetrievalService(
            books_repository=MagicMock(),
            chroma_repository=MagicMock(),
            ranking_service=MagicMock(),
            clarification_service=ClarificationService(),
        )

        self.assertEqual(
            service._requested_count(
                ParsedUtterance(
                    intent="recommend_book",
                    raw_utterance="Порадь книги",
                )
            ),
            5,
        )

    def test_profile_request_without_ratings_asks_for_preferences(self):
        chroma_repository = MagicMock()
        chroma_repository.get_user_embedding.return_value = None
        service = RetrievalService(
            books_repository=MagicMock(),
            chroma_repository=chroma_repository,
            ranking_service=MagicMock(),
            clarification_service=ClarificationService(),
        )

        result = service.recommend(
            1,
            ParsedUtterance(
                intent="recommend_book",
                raw_utterance="Порадь щось для мене",
            ),
        )

        self.assertEqual(result.response_type, "clarification")
        self.assertEqual(
            result.pending_action,
            "profile_cold_start",
        )
        self.assertIn("books", result.missing_fields)
        chroma_repository.books_collection.query.assert_not_called()

    def test_structured_filters_work_without_profile(self):
        books_repository = MagicMock()
        books_repository.search_book_ids.return_value = [
            "book-1",
            "book-2",
            "book-3",
            "book-4",
        ]
        books_repository.deduplicate_book_ids.side_effect = (
            lambda book_ids, limit=None: (
                list(dict.fromkeys(book_ids))[:limit]
                if limit is not None
                else list(dict.fromkeys(book_ids))
            )
        )
        chroma_repository = MagicMock()
        chroma_repository.get_user_embedding.return_value = None
        service = RetrievalService(
            books_repository=books_repository,
            chroma_repository=chroma_repository,
            ranking_service=MagicMock(),
            clarification_service=ClarificationService(),
        )

        result = service.recommend(
            1,
            ParsedUtterance(
                intent="clarification_answer",
                raw_utterance="Краще фентезі українською",
                structured_constraints={
                    "categories": ["Фентезі"],
                    "languages": ["Українська"],
                },
                requested_count=3,
            ),
        )

        self.assertEqual(result.response_type, "recommendation")
        self.assertEqual(
            result.book_ids,
            ["book-1", "book-2", "book-3"],
        )

class FakeLLMClient:

    def __init__(self):
        self.calls = 0

    def generate(self, system_prompt, user_prompt):
        self.calls += 1
        return "Згенерована частина відповіді."


class FakePromptRepository:

    def load(self, name):
        return name


class NLGContractTests(unittest.TestCase):

    def setUp(self):
        self.llm_client = FakeLLMClient()
        self.service = NLGService(
            llm_client=self.llm_client,
            prompt_repository=FakePromptRepository(),
        )

    def test_no_results_starts_with_exact_dm_message(self):
        message = "Не знайшов автора «Остап Мирний» в базі."

        response = self.service.generate(
            DialogResponse(
                action="no_results",
                message=message,
            )
        )

        self.assertTrue(
            response.text.startswith(message)
        )

    def test_deterministic_no_results_uses_exact_dm_message_without_llm(self):
        message = (
            "Не знайшов у базі книг жанру «Фентезі» автора "
            "«Панас Мирний»."
        )

        response = self.service.generate(
            DialogResponse(
                action="no_results",
                message=message,
                reason="no_matching_constraint_combination",
            )
        )

        self.assertEqual(response.text, message)
        self.assertEqual(self.llm_client.calls, 0)

    def test_metadata_clarification_uses_exact_dm_message_without_llm(self):
        message = (
            "Не знайшов автора «Остап Мирний» в базі. "
            "Можливо, ви мали на увазі: «Остап Вишня», «Панас Мирний»?"
        )

        response = self.service.generate(
            DialogResponse(
                action="clarification",
                message=message,
                pending_action="resolve_metadata",
                pending_slots=["authors"],
            ),
        )

        self.assertEqual(
            response.text,
            message,
        )
        self.assertEqual(self.llm_client.calls, 0)

    def test_recommendation_preserves_dialog_manager_notice(self):
        notice = (
            "Врахував у ваших уподобаннях: «Тореадори з Васюківки». "
            "Не знайшов у базі: «Відьмак», «Гаррі Поттер»."
        )
        response = self.service.generate(
            DialogResponse(
                action="recommend",
                message=notice,
                recommendation_ids=["book-1"],
                retrieval_type="profile",
            ),
            recommendation_books=[
                BookForNLG(
                    id="book-1",
                    name="Книга",
                )
            ],
        )

        self.assertTrue(response.text.startswith(notice))
        self.assertEqual(self.llm_client.calls, 1)

    def test_recommendation_builder_passes_all_explicit_books_to_nlg(self):
        books = [
            BookForNLG(
                id=f"book-{index}",
                name=f"Книга {index}",
            )
            for index in range(1, 7)
        ]

        block = self.service.response_builder.build_books_block(
            RecommendationContext(
                retrieval_type="semantic",
                reason="test",
                books=books,
            )
        )

        self.assertIn("6. Книга 6", block)
        self.assertEqual(block.count("Опис відсутній у базі."), 6)

    def test_result_note_reports_default_five_as_subset(self):
        note = self.service._build_result_note(
            RecommendationContext(
                retrieval_type="sql",
                reason="test",
                books=[
                    BookForNLG(id=str(index), name=str(index))
                    for index in range(5)
                ],
                total_found=231,
                requested_count=5,
            )
        )

        self.assertEqual(
            note,
            "Знайдено 231 книг. Покажи 5 із них.",
        )

    def test_history_is_compact_and_skips_llm(self):
        response = self.service.generate(
            DialogResponse(
                action="message",
                message="Останні рекомендації:",
                reason="recommendation_history",
                payload={
                    "books": [
                        {
                            "id": "book-1",
                            "name": "Книга",
                            "authors": ["Автор"],
                            "type": "Паперова",
                            "year": 2024,
                        }
                    ]
                },
            )
        )

        self.assertEqual(
            response.text,
            "Останні рекомендації:\n1. Книга — Автор (Паперова, 2024)",
        )
        self.assertEqual(self.llm_client.calls, 0)


if __name__ == "__main__":
    unittest.main()
