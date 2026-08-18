import unittest

from RAG.nlu.entity_extraction.mention_schemas import MentionExtraction
from RAG.nlu.schemas import ParsedUtterance
from RAG.nlu.validator import NLUValidator


class NLUGroundingPolicyTests(unittest.TestCase):

    def test_broad_theme_is_not_narrowed_to_specific_categories(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "categories": [
                    "Книги про Другу світову війну",
                    "Книги про російську-українську війну",
                ],
            },
            raw_utterance="Порадь книги про війну",
        )
        mentions = MentionExtraction(
            possible_categories=["книги про війну"],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "книги про війну": [
                        "Книги про Другу світову війну",
                        "Книги про російську-українську війну",
                    ],
                },
            },
        }

        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(result.structured_constraints.categories, [])
        self.assertEqual(result.semantic_query.text, "війну")
        self.assertEqual(result.unresolved_entities.categories, [])

    def test_exact_category_and_mood_are_split(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            semantic_query={"text": "сумні пригоди"},
            raw_utterance="Порадь сумні пригоди",
        )

        result = NLUValidator.promote_semantic_catalog_categories(
            parsed,
            ["Пригоди", "Книги про пригоди"],
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Пригоди"],
        )
        self.assertEqual(result.semantic_query.text, "сумні")

    def test_semantic_adjective_is_not_split_into_wrong_country_category(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            semantic_query={"text": "українська езотерика"},
            raw_utterance="Порадь щось з української езотерики",
        )

        result = NLUValidator.promote_semantic_catalog_categories(
            parsed,
            ["Україна", "Практична езотерика"],
        )

        self.assertEqual(result.structured_constraints.categories, [])
        self.assertEqual(
            result.semantic_query.text,
            "українська езотерика",
        )

    def test_combined_mentions_ground_full_category(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "categories": [
                    "Книги про космос і космічні подорожі",
                ],
            },
            raw_utterance="Порадь книги про космос і космічні подорожі",
        )
        mentions = MentionExtraction(
            possible_categories=["космос", "космічні подорожі"],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "космос": [
                        "Книги про космос і космічні подорожі",
                    ],
                    "космічні подорожі": [
                        "Книги про космос і космічні подорожі",
                    ],
                },
            },
        }

        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Книги про космос і космічні подорожі"],
        )
        self.assertIsNone(result.semantic_query.text)

    def test_inflected_exact_category_is_kept(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "categories": ["Психологічний трилер"],
            },
            raw_utterance="Порадь щось з психологічних трилерів",
        )
        mentions = MentionExtraction(
            possible_categories=["психологічних трилерів"],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "психологічних трилерів": [
                        "Психологічний трилер",
                    ],
                },
            },
        }

        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Психологічний трилер"],
        )

    def test_catalog_tagline_can_use_named_prefix(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "categories": [
                    "Сильні жінки – потужні історії",
                ],
            },
            raw_utterance="Порадь книги про сильних жінок",
        )
        mentions = MentionExtraction(
            possible_categories=["сильних жінок"],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "сильних жінок": [
                        "Сильні жінки – потужні історії",
                    ],
                },
            },
        }

        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Сильні жінки – потужні історії"],
        )

    def test_unique_lexical_category_alias_is_structured(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            semantic_query={"text": "мотиваційне"},
            raw_utterance="Порадь щось мотиваційне",
        )

        result = NLUValidator.promote_semantic_catalog_categories(
            parsed,
            ["Мотивація", "Мотиваційна література для підлітків"],
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Мотивація"],
        )
        self.assertIsNone(result.semantic_query.text)

    def test_compact_long_category_is_recovered_from_whole_utterance(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={"categories": ["Поезія"]},
            raw_utterance="Порадь поезію для дітей",
        )

        result = NLUValidator.promote_grounded_utterance_categories(
            parsed,
            ["Поезія", "Книги про поезію для дітей"],
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Книги про поезію для дітей"],
        )

    def test_distant_category_words_are_not_combined(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance=(
                "Порадь пригодницькі книги з категорій музиканти, "
                "проза про тварин або про війну"
            ),
        )

        result = NLUValidator.promote_grounded_utterance_categories(
            parsed,
            ["Пригодницька проза", "Проза про тварин"],
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Проза про тварин"],
        )

    def test_fuzzy_category_does_not_combine_distant_utterance_words(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "categories": ["Пригодницька проза", "Проза про тварин"],
            },
            raw_utterance=(
                "Порадь пригодницькі книги з категорій музиканти, "
                "проза про тварин"
            ),
        )
        mentions = MentionExtraction(
            possible_categories=["пригодницькі", "проза про тварин"],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "пригодницькі": [
                        "Пригодницька проза",
                        "Пригодницький туризм",
                        "Пригодницькі романи",
                    ],
                    "проза про тварин": ["Проза про тварин"],
                },
            },
        }

        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Проза про тварин"],
        )
        self.assertEqual(result.semantic_query.text, "пригодницькі")

    def test_grounded_category_keeps_unrepresented_modifier_as_semantic(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={"categories": ["Історія"]},
            raw_utterance="Порадь книги зі справжньої історії",
        )
        mentions = MentionExtraction(
            possible_categories=["справжня історія"],
        )
        candidates = {
            "_by_mention": {
                "categories": {
                    "справжня історія": [
                        "Історія",
                        "Історія СРСР",
                    ],
                },
            },
        }

        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )

        self.assertEqual(result.structured_constraints.categories, ["Історія"])
        self.assertEqual(result.semantic_query.text, "справжня")

    def test_catalog_category_aliases_are_recovered(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Порадь з комплектів про силу Кобзаря",
        )

        result = NLUValidator.promote_grounded_utterance_categories(
            parsed,
            ["Комплекти книжок", "Сила доробку Великого Кобзаря"],
        )

        self.assertEqual(
            result.structured_constraints.categories,
            ["Комплекти книжок"],
        )

        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Порадь книги про силу Кобзаря",
        )
        mentions = MentionExtraction(possible_categories=["сила Кобзаря"])
        candidates = {
            "_by_mention": {
                "categories": {
                    "сила Кобзаря": ["Сила доробку Великого Кобзаря"],
                },
            },
        }
        result = NLUValidator.enforce_category_grounding_policy(
            parsed,
            mentions,
            candidates,
        )
        self.assertEqual(
            result.structured_constraints.categories,
            ["Сила доробку Великого Кобзаря"],
        )

    def test_partial_unresolved_category_becomes_semantic_residual(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={"categories": ["Містичні книги"]},
            unresolved_entities={"categories": ["містичні оповідання"]},
            raw_utterance="Порадь містичні оповідання",
        )

        result = NLUValidator.move_unresolved_category_residuals_to_semantic(
            parsed
        )

        self.assertEqual(result.unresolved_entities.categories, [])
        self.assertEqual(result.semantic_query.text, "оповідання")

    def test_resolved_series_suppresses_category_from_its_name(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "series": ["Сучасний бестселер України"],
                "categories": ["Україна"],
            },
            raw_utterance="Порадь сучасні бестселери України",
        )

        result = NLUValidator.enforce_explicit_series_cues(parsed)

        self.assertEqual(result.structured_constraints.categories, [])

    def test_period_suppresses_duplicate_category(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={
                "categories": ["Середньовіччя"],
                "periods": ["Середньовічна література. Відродження"],
            },
            raw_utterance="Порадь пригоди в середньовіччі",
        )
        mentions = MentionExtraction(possible_periods=["середньовіччі"])

        result = NLUValidator.remove_nested_constraint_values(
            parsed,
            mentions,
        )

        self.assertEqual(result.structured_constraints.categories, [])

    def test_language_adjective_inside_category_is_not_language_filter(self):
        mentions = MentionExtraction(
            possible_categories=["поезія"],
            possible_languages=["українською", "французькою"],
        )

        result = NLUValidator.normalize_constraint_mentions(
            mentions,
            "Порадь українську поезію на французькій",
        )

        self.assertEqual(result.possible_languages, ["французькою"])

    def test_ambiguous_named_entity_is_rejected(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={"authors": ["Василь Симоненко"]},
            raw_utterance="Порадь книги Симоненка",
        )
        candidates = {
            "_by_mention": {
                "authors": {
                    "Симоненка": [
                        "Василь Симоненко",
                        "Валентин Симоненко",
                    ],
                },
            },
        }

        result = NLUValidator.reject_partial_metadata_resolutions(
            parsed,
            candidates,
        )

        self.assertEqual(result.structured_constraints.authors, [])
        self.assertEqual(
            result.unresolved_entities.authors,
            ["Симоненка"],
        )

    def test_decade_is_closed_range(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            structured_constraints={"year_from": 1980},
            raw_utterance="Порекомендуй книги з 80-х років",
        )

        result = NLUValidator.normalize_temporal_constraints(parsed)

        self.assertEqual(result.structured_constraints.year_from, 1980)
        self.assertEqual(result.structured_constraints.year_to, 1989)

    def test_short_and_full_year_range_is_expanded(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            raw_utterance="Порадь книги між 80м і 2004м роками",
        )

        result = NLUValidator.normalize_temporal_constraints(parsed)

        self.assertEqual(result.structured_constraints.year_from, 1980)
        self.assertEqual(result.structured_constraints.year_to, 2004)

    def test_century_range_is_not_a_publication_year_range(self):
        result = NLUValidator.extract_temporal_constraints(
            "Порадь літературу 19-20 століття"
        )

        self.assertIsNone(result["year_from"])
        self.assertIsNone(result["year_to"])

    def test_page_range_keeps_all_digits(self):
        result = NLUValidator.extract_temporal_constraints(
            "Порадь книги з кількістю сторінок від 361 до 822"
        )

        self.assertEqual(result["pages_min"], 361)
        self.assertEqual(result["pages_max"], 822)

    def test_page_minimum_and_explicit_publication_year(self):
        pages = NLUValidator.extract_temporal_constraints(
            "Порадь книги понад 577 сторінок"
        )
        year = NLUValidator.extract_temporal_constraints(
            "Порадь книги, видані у 1984 році"
        )

        self.assertEqual(pages["pages_min"], 577)
        self.assertIsNone(pages["pages_max"])
        self.assertEqual(year["year_from"], 1984)
        self.assertEqual(year["year_to"], 1984)

    def test_explicit_page_bounds_are_preserved(self):
        result = NLUValidator.extract_temporal_constraints(
            "Порадь книги не менше 178 і не більше 786 сторінок"
        )

        self.assertEqual(result["pages_min"], 178)
        self.assertEqual(result["pages_max"], 786)

    def test_verbose_page_maximum_is_preserved(self):
        result = NLUValidator.extract_temporal_constraints(
            "Порадь книгу не більше ніж на 350 сторінок"
        )

        self.assertIsNone(result["pages_min"])
        self.assertEqual(result["pages_max"], 350)

    def test_title_years_are_not_feedback_filters(self):
        parsed = ParsedUtterance(
            intent="feedback_like",
            structured_constraints={"year_from": 1960, "year_to": 1970},
            books=["Соняшник. Поезії 1960–1970 років"],
            raw_utterance=(
                "Соняшник. Поезії 1960–1970 років дуже сподобався"
            ),
        )

        result = NLUValidator.normalize_temporal_constraints(parsed)

        self.assertIsNone(result.structured_constraints.year_from)
        self.assertIsNone(result.structured_constraints.year_to)

    def test_title_years_are_not_similar_book_filters(self):
        parsed = ParsedUtterance(
            intent="similar_book",
            structured_constraints={"year_from": 1909, "year_to": 1910},
            books=["Memento. П’єси. 1909—1910 років"],
            raw_utterance=(
                "Порадь щось схоже на Memento. П’єси. 1909—1910 років"
            ),
        )

        result = NLUValidator.normalize_temporal_constraints(parsed)

        self.assertIsNone(result.structured_constraints.year_from)
        self.assertIsNone(result.structured_constraints.year_to)

    def test_singular_book_is_not_an_explicit_count(self):
        parsed = ParsedUtterance(
            intent="recommend_book",
            requested_count=1,
            raw_utterance="Порадуйте книгою польською",
        )

        result = NLUValidator.normalize_requested_count(parsed)

        self.assertIsNone(result.requested_count)


if __name__ == "__main__":
    unittest.main()
