from RAG.nlu.retrieval.metadata_loader import (
    MetadataLoader
)

from RAG.nlu.retrieval.fuzzy_matcher import (
    FuzzyMatcher
)
from RAG.debug import debug_print


class CandidateRetriever:

    @staticmethod
    def _unique(values):
        return list(
            dict.fromkeys(
                values
            )
        )

    def __init__(
        self,
        db_path: str
    ):

        self.loader = MetadataLoader(
            db_path
        )

        self.authors = (
            self.loader.load_authors()
        )

        self.books = (
            self.loader.load_books()
        )

        self.publishers = (
            self.loader.load_publishers()
        )

        self.series = (
            self.loader.load_series()
        )

        self.categories = (
            self.loader.load_categories()
        )

        self._all_category_keys = {
            FuzzyMatcher.canonical_key(category)
            for category in self.categories
        }
        self._category_keys = {}
        for category in self.categories:
            key = FuzzyMatcher.canonical_key(
                category
            )
            if len(key) >= 2:
                self._category_keys.setdefault(
                    key,
                    [],
                ).append(category)

    def enrich_exact_category_mentions(
        self,
        mentions,
        utterance: str,
    ):
        """Recover catalog category phrases missed by the mention LLM."""
        words = FuzzyMatcher.normalize(
            utterance
        ).split()
        if not words:
            return mentions

        lengths = sorted(
            {
                len(key)
                for key in self._category_keys
                if len(key) <= len(words)
            },
            reverse=True,
        )
        matches = []
        for length in lengths:
            for start in range(
                len(words) - length + 1
            ):
                end = start + length
                surface = " ".join(
                    words[start:end]
                )
                key = FuzzyMatcher.canonical_key(
                    surface
                )
                if key in self._category_keys:
                    matches.append(
                        (start, end, surface)
                    )

        selected = []
        occupied = set()
        for start, end, surface in sorted(
            matches,
            key=lambda item: (
                -(item[1] - item[0]),
                item[0],
            ),
        ):
            positions = set(range(start, end))
            if positions & occupied:
                continue
            occupied.update(positions)
            selected.append(
                (start, surface)
            )

        existing_keys = {
            FuzzyMatcher.canonical_key(value)
            for value in mentions.possible_categories
        }
        for _, surface in sorted(selected):
            key = FuzzyMatcher.canonical_key(
                surface
            )
            if key in existing_keys:
                continue
            if any(
                self._contains_token_sequence(
                    key,
                    existing_key,
                )
                for existing_key in existing_keys
                if existing_key in self._all_category_keys
            ):
                continue
            mentions.possible_categories.append(
                surface
            )
            existing_keys.add(key)

        return mentions

    @staticmethod
    def _contains_token_sequence(
        outer: tuple[str, ...],
        inner: tuple[str, ...],
    ) -> bool:
        if not inner or len(inner) > len(outer):
            return False
        return any(
            outer[start:start + len(inner)] == inner
            for start in range(
                len(outer) - len(inner) + 1
            )
        )

    def retrieve(
        self,
        mentions
    ):

        author_candidates = []
        author_candidates_by_mention = {}
        for mention in mentions.possible_authors:
            matches = FuzzyMatcher.match(
                mention,
                self.authors
            )
            author_candidates_by_mention[mention] = matches
            author_candidates.extend(
                matches
            )

        book_candidates = []
        book_candidates_by_mention = {}
        for mention in mentions.possible_books:
            matches = FuzzyMatcher.match(
                mention,
                self.books
            )
            book_candidates_by_mention[mention] = matches
            book_candidates.extend(
                matches
            )

        publisher_candidates = []
        publisher_candidates_by_mention = {}
        for mention in mentions.possible_publishers:
            matches = FuzzyMatcher.match(
                mention,
                self.publishers
            )
            publisher_candidates_by_mention[mention] = matches
            publisher_candidates.extend(
                matches
            )

        series_candidates = []
        series_candidates_by_mention = {}
        for mention in mentions.possible_series:
            matches = FuzzyMatcher.match(
                mention,
                self.series
            )
            series_candidates_by_mention[mention] = matches
            series_candidates.extend(
                matches
            )

        category_candidates = []
        category_candidates_by_mention = {}
        for mention in mentions.possible_categories:
            matches = FuzzyMatcher.match(
                mention,
                self.categories
            )
            category_candidates_by_mention[mention] = matches
            category_candidates.extend(
                matches
            )

        result = {
            "authors": self._unique(author_candidates),
            "books": self._unique(book_candidates),
            "publishers": self._unique(publisher_candidates),
            "series": self._unique(series_candidates),
            "categories": self._unique(category_candidates),
            "_by_mention": {
                "authors": author_candidates_by_mention,
                "books": book_candidates_by_mention,
                "publishers": publisher_candidates_by_mention,
                "series": series_candidates_by_mention,
                "categories": category_candidates_by_mention,
            }
        }

        debug_print(
            "nlu.metadata_candidates",
            {
                field: [
                    {
                        "mention": mention,
                        "matches": matches,
                    }
                    for mention, matches in by_mention.items()
                ]
                for field, by_mention in result[
                    "_by_mention"
                ].items()
                if by_mention
            },
        )
        return result
