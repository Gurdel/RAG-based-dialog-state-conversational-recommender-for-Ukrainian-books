import unittest
from pathlib import Path

from RAG.tests.nlu.baselines.parsers import (
    CombinedParser,
    Metadata,
    RuleBasedParser,
)


ROOT = Path(__file__).resolve().parents[2]


class BaselineParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = Metadata(ROOT / "data/gold/sqlite/books_v3.db")

    def test_rule_parser_emits_current_schema(self):
        utterance = "Порадь фентезі українською до 300 сторінок"
        result = RuleBasedParser(self.metadata).parse(utterance)

        self.assertEqual(result["intent"], "recommend_book")
        self.assertEqual(result["structured_constraints"]["categories"], ["Фентезі"])
        self.assertEqual(result["structured_constraints"]["languages"], ["Українська"])
        self.assertEqual(result["structured_constraints"]["pages_max"], 300)
        self.assertEqual(result["raw_utterance"], utterance)

    def test_combined_parser_uses_database_metadata_deterministically(self):
        utterance = "Порадь щось із серії Богданова шкільна наука"
        parser = CombinedParser(self.metadata)

        first = parser.parse(utterance)
        second = parser.parse(utterance)

        self.assertEqual(first, second)
        self.assertIn("Богданова шкільна наука", first["structured_constraints"]["series"])


if __name__ == "__main__":
    unittest.main()
