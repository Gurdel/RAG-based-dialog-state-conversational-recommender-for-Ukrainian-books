import unittest
from types import SimpleNamespace

from RAG.evaluation_experiment.analyze_recommendations import (
    summarize_recommendations,
)
from RAG.evaluation_experiment.common import (
    evaluate_recommendations,
    resolve_expected_nlu_context,
)


class RecommendationAuditTests(unittest.TestCase):
    def setUp(self):
        self.audit = {
            "scenario_id": "S-test",
            "recommendation_count": 2,
            "unique_work_count": 2,
            "duplicate_work_keys": [],
            "repeated_from_previous_turns_work_keys": [],
            "retrieval_type": "sql",
            "books": [
                {
                    "id": "book-1",
                    "work_key": "work-1",
                    "authors": ["Автор А"],
                    "categories": ["Фентезі"],
                    "language": "Українська",
                    "series": "Рідне",
                    "publisher": "Фоліо",
                    "year": 2021,
                    "pages": 240,
                },
                {
                    "id": "book-2",
                    "work_key": "work-2",
                    "authors": ["Автор А"],
                    "categories": ["Фентезі", "Пригоди"],
                    "language": "Українська",
                    "series": "Рідне",
                    "publisher": "Фоліо",
                    "year": 2024,
                    "pages": 480,
                },
            ],
        }

    def test_recommendation_assertions_cover_count_diversity_and_metadata(self):
        failures = evaluate_recommendations(
            {
                "exact_count": 2,
                "unique_works": True,
                "exclude_previously_recommended": True,
                "exclude_book_names": ["Прочитана книга"],
                "all_books_match": {
                    "authors": ["Автор А"],
                    "categories": ["Фентезі"],
                    "language": ["Українська"],
                    "series": ["Рідне"],
                    "publisher": ["Фоліо"],
                    "year_from": 2020,
                    "year_to": 2024,
                    "pages_min": 100,
                    "pages_max": 500,
                },
            },
            self.audit,
        )
        self.assertEqual(failures, [])

    def test_recommendation_assertions_report_numeric_bound_violations(self):
        self.audit["books"][0]["year"] = 2019
        self.audit["books"][1]["pages"] = 501
        failures = evaluate_recommendations(
            {
                "all_books_match": {
                    "year_from": 2020,
                    "year_to": 2024,
                    "pages_min": 100,
                    "pages_max": 500,
                }
            },
            self.audit,
        )
        self.assertEqual(
            [failure["path"] for failure in failures],
            [
                "recommendations.all_books_match.year_from",
                "recommendations.all_books_match.pages_max",
            ],
        )

    def test_recommendation_assertions_report_duplicates_and_wrong_metadata(self):
        self.audit["duplicate_work_keys"] = ["work-1"]
        self.audit["repeated_from_previous_turns_work_keys"] = ["work-1"]
        self.audit["books"][0]["name"] = "Прочитана книга"
        failures = evaluate_recommendations(
            {
                "unique_works": True,
                "exclude_previously_recommended": True,
                "exclude_book_names": ["Прочитана книга"],
                "all_books_match": {"authors": ["Інший автор"]},
            },
            self.audit,
        )
        self.assertEqual(len(failures), 4)

    def test_diversity_summary_distinguishes_book_ids_from_works(self):
        second = {
            **self.audit,
            "books": [
                {
                    "id": "another-edition",
                    "work_key": "work-1",
                    "authors": ["Автор А"],
                    "categories": ["Фентезі"],
                }
            ],
            "recommendation_count": 1,
            "unique_work_count": 1,
            "repeated_from_previous_turns_work_keys": ["work-1"],
        }
        summary = summarize_recommendations([self.audit, second])
        self.assertEqual(summary["book_placements"], 3)
        self.assertEqual(summary["unique_book_ids"], 3)
        self.assertEqual(summary["unique_works"], 2)
        self.assertEqual(
            summary["repeated_works_across_turns_in_same_scenario"],
            1,
        )

    def test_dynamic_context_gold_resolves_current_focus_without_mutation(self):
        turn = {
            "expected_nlu": {"intent": "feedback_like"},
            "expected_context_books": "current_focus",
        }
        state = SimpleNamespace(current_focus_book_ids=["book-1"])

        class Repository:
            @staticmethod
            def get_books(book_ids):
                self.assertEqual(book_ids, ["book-1"])
                return [{"id": "book-1", "name": "Контекстна книга"}]

        resolved = resolve_expected_nlu_context(
            turn,
            state,
            Repository(),
        )
        self.assertEqual(resolved["books"], ["Контекстна книга"])
        self.assertNotIn("books", turn["expected_nlu"])


if __name__ == "__main__":
    unittest.main()
