import re

from rapidfuzz import fuzz
from rapidfuzz import process


class FuzzyMatcher:

    _TOKEN_PATTERN = re.compile(
        r"[\w']+",
        re.UNICODE,
    )

    _UKRAINIAN_SUFFIXES = (
        "ями",
        "ами",
        "ові",
        "еві",
        "єві",
        "ого",
        "ому",
        "ої",
        "ими",
        "іми",
        "ою",
        "ею",
        "єю",
        "ів",
        "їв",
        "ев",
        "ам",
        "ям",
        "ах",
        "ях",
        "ом",
        "ем",
        "єм",
        "ий",
        "ій",
        "у",
        "ю",
        "а",
        "я",
        "и",
        "і",
        "ї",
        "е",
        "о",
    )

    _GENERIC_TITLE_TOKENS = {
        "книга",
        "книжка",
        "збірка",
        "том",
        "видання",
        "твір",
        "твори",
    }

    @staticmethod
    def normalize(value: str) -> str:
        value = (
            value
            .casefold()
            .replace("’", "'")
            .replace("`", "'")
            .replace("ʼ", "'")
        )
        return " ".join(
            FuzzyMatcher._TOKEN_PATTERN.findall(
                value
            )
        )

    @staticmethod
    def _stem_token(token: str) -> str:
        for suffix in FuzzyMatcher._UKRAINIAN_SUFFIXES:
            if (
                token.endswith(suffix)
                and
                len(token) - len(suffix) >= 3
            ):
                return token[:-len(suffix)]
        return token

    @staticmethod
    def _stemmed_tokens(value: str) -> tuple[str, ...]:
        return tuple(
            FuzzyMatcher._stem_token(token)
            for token in FuzzyMatcher.normalize(
                value
            ).split()
        )

    @staticmethod
    def _informative_title_tokens(value: str) -> set[str]:
        generic = {
            FuzzyMatcher._stem_token(token)
            for token in FuzzyMatcher._GENERIC_TITLE_TOKENS
        }
        tokens = {
            token
            for token in FuzzyMatcher._stemmed_tokens(value)
            if len(token) >= 3 and token not in generic
        }
        return tokens

    @staticmethod
    def canonical_key(
        value: str
    ) -> tuple[str, ...]:
        """Key for casing- and inflection-insensitive entity comparison."""
        return FuzzyMatcher._stemmed_tokens(
            value
        )

    @staticmethod
    def alias_matches(
        query: str,
        choices: list[str],
        limit: int = 10,
    ) -> list[str]:
        """Resolve casing and common Ukrainian inflections deterministically."""
        normalized_query = FuzzyMatcher.normalize(
            query
        )
        if not normalized_query:
            return []

        exact = [
            choice
            for choice in choices
            if FuzzyMatcher.normalize(choice)
            == normalized_query
        ]
        if exact:
            return exact[:limit]

        query_tokens = FuzzyMatcher._stemmed_tokens(
            query
        )
        if not query_tokens:
            return []

        matches = []
        for index, choice in enumerate(choices):
            choice_tokens = FuzzyMatcher._stemmed_tokens(
                choice
            )
            if all(
                token in choice_tokens
                for token in query_tokens
            ):
                matches.append(
                    (
                        len(choice_tokens) - len(query_tokens),
                        index,
                        choice,
                    )
                )

        matches.sort()
        return [
            choice
            for _, _, choice in matches[:limit]
        ]

    @staticmethod
    def match(
        query: str,
        choices: list[str],
        limit: int = 10,
        score_cutoff: int = 70
    ):

        if not query:
            return []

        aliases = FuzzyMatcher.alias_matches(
            query,
            choices,
            limit=limit,
        )
        if aliases:
            return aliases

        results = process.extract(
            query=query,
            choices=choices,
            scorer=fuzz.WRatio,
            processor=FuzzyMatcher.normalize,
            limit=limit,
            score_cutoff=score_cutoff,
        )

        return [
            match[0]
            for match in results
        ]

    @staticmethod
    def suggest(
        query: str,
        choices: list[str],
        limit: int = 5,
        strict: bool = False,
    ) -> list[str]:
        """Return metadata suggestions, optionally requiring title-like similarity."""
        if not query or not choices:
            return []

        token_matches = []
        if strict:
            query_tokens = (
                FuzzyMatcher
                ._informative_title_tokens(query)
            )
            if query_tokens:
                for index, choice in enumerate(choices):
                    choice_tokens = (
                        FuzzyMatcher
                        ._informative_title_tokens(choice)
                    )
                    if query_tokens <= choice_tokens:
                        token_matches.append(
                            (
                                len(choice_tokens - query_tokens),
                                index,
                                choice,
                            )
                        )
                token_matches.sort()

        results = process.extract(
            query=query,
            choices=choices,
            scorer=(
                fuzz.ratio
                if strict
                else fuzz.WRatio
            ),
            processor=FuzzyMatcher.normalize,
            limit=limit,
            score_cutoff=(
                65
                if strict
                else 0
            ),
        )
        suggestions = [
            choice
            for _, _, choice in token_matches
        ]
        for match in results:
            choice = match[0]
            if choice not in suggestions:
                suggestions.append(choice)
        return suggestions[:limit]
