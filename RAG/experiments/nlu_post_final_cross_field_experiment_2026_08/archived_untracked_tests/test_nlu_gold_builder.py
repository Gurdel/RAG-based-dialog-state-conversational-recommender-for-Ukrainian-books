import unittest

from RAG.tests.nlu.build_balanced_gold import (
    apply_v2_ambiguous_author_patches,
    apply_v2_gold_patches,
    apply_v2_semantic_category_policy,
    apply_v2_temporal_policy,
)


class NLUGoldBuilderTests(unittest.TestCase):

    def test_gold_patch_preserves_unrelated_constraints(self):
        utterance = (
            "Поради якусь книгу видану у 90-х від Комори або "
            "Видавництва Валерія Падяка чи Час Змін Інформ."
        )
        frame = {
            "intent": "recommend_book",
            "structured_constraints": {
                "publishers": [
                    "Комора",
                    "Видавництво Валерія Падяка",
                    "Час Змін Інформ",
                ],
            },
        }

        result = apply_v2_gold_patches(frame, utterance)

        self.assertEqual(
            result["structured_constraints"]["publishers"],
            frame["structured_constraints"]["publishers"],
        )
        self.assertEqual(result["structured_constraints"]["year_from"], 1990)
        self.assertEqual(result["structured_constraints"]["year_to"], 1999)

    def test_ambiguous_surname_becomes_unresolved(self):
        utterance = "Порадь атмосферні книги від Симоненка"
        frame = {
            "intent": "recommend_book",
            "structured_constraints": {
                "authors": ["Василь Симоненко"],
            },
        }

        result = apply_v2_ambiguous_author_patches(frame, utterance)

        self.assertEqual(result["structured_constraints"]["authors"], [])
        self.assertEqual(
            result["unresolved_entities"]["authors"],
            ["Симоненка"],
        )

    def test_ambiguous_short_book_title_is_not_expanded_to_random_volume(self):
        utterance = (
            "Що ще можна почитати, якщо сподобалися Азбука Морзе, "
            "Темна синя вода і Чак?"
        )
        frame = {
            "intent": "similar_book",
            "books": [
                "Азбука Морзе. Новела",
                "Темна синя вода. Ручай",
                "Чак. Книга 1. На повітряних островах",
            ],
        }

        result = apply_v2_gold_patches(frame, utterance)

        self.assertEqual(
            result["books"],
            ["Азбука Морзе. Новела", "Темна синя вода"],
        )
        self.assertEqual(result["unresolved_entities"]["books"], ["Чак"])

    def test_gold_semantic_policy_promotes_only_general_catalog_concept(self):
        frame = {
            "intent": "recommend_book",
            "semantic_query": {"text": "сумний пригоди"},
        }

        result = apply_v2_semantic_category_policy(
            frame,
            "Порадь сумні книги з пригодами",
        )

        self.assertIn(
            "Пригоди",
            result["structured_constraints"]["categories"],
        )
        self.assertEqual(result["semantic_query"]["text"], "сумний")

    def test_gold_temporal_policy_repairs_missing_explicit_range(self):
        frame = {
            "intent": "recommend_book",
            "structured_constraints": {"pages_min": 424, "pages_max": 680},
        }

        result = apply_v2_temporal_policy(
            frame,
            "Порадь книги між 80м і 2004м роками на 424-680 сторінок",
        )

        self.assertEqual(result["structured_constraints"]["year_from"], 1980)
        self.assertEqual(result["structured_constraints"]["year_to"], 2004)


if __name__ == "__main__":
    unittest.main()
