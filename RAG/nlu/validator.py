import re

from RAG.nlu.retrieval.fuzzy_matcher import FuzzyMatcher
from RAG.nlu.schemas import ParsedUtterance


class NLUValidator:

    @staticmethod
    def _split_allowed(
        values,
        allowed_values
    ):
        allowed_values = list(
            allowed_values or []
        )
        allowed_set = set(allowed_values)
        valid = []
        invalid = []

        for value in values:
            if value in allowed_set:
                NLUValidator._append_unique(
                    valid,
                    [value],
                )
                continue

            aliases = FuzzyMatcher.alias_matches(
                value,
                allowed_values,
            )
            if aliases:
                NLUValidator._append_unique(
                    valid,
                    aliases,
                )
            else:
                NLUValidator._append_unique(
                    invalid,
                    [value],
                )

        return valid, invalid

    @staticmethod
    def _append_unique(
        target,
        values
    ):
        for value in values:
            if value not in target:
                target.append(
                    value
                )

    @staticmethod
    def preserve_unresolved_mentions(
        parsed: ParsedUtterance,
        mentions,
        candidates
    ) -> ParsedUtterance:
        NLUValidator._preserve_mentions_for_field(
            parsed.unresolved_entities.authors,
            mentions.possible_authors,
            candidates.get("authors"),
            parsed.structured_constraints.authors,
            candidates.get("_by_mention", {}).get(
                "authors",
                {}
            ),
        )
        NLUValidator._preserve_mentions_for_field(
            parsed.unresolved_entities.books,
            mentions.possible_books,
            candidates.get("books"),
            parsed.books,
            candidates.get("_by_mention", {}).get(
                "books",
                {}
            ),
        )
        NLUValidator._preserve_mentions_for_field(
            parsed.unresolved_entities.categories,
            mentions.possible_categories,
            candidates.get("categories"),
            parsed.structured_constraints.categories,
            candidates.get("_by_mention", {}).get(
                "categories",
                {}
            ),
            field_name="categories",
        )
        NLUValidator._preserve_mentions_for_field(
            parsed.unresolved_entities.series,
            mentions.possible_series,
            candidates.get("series"),
            parsed.structured_constraints.series,
            candidates.get("_by_mention", {}).get(
                "series",
                {}
            ),
        )
        NLUValidator._preserve_mentions_for_field(
            parsed.unresolved_entities.publishers,
            mentions.possible_publishers,
            candidates.get("publishers"),
            parsed.structured_constraints.publishers,
            candidates.get("_by_mention", {}).get(
                "publishers",
                {}
            ),
        )

        return parsed

    @staticmethod
    def normalize_temporal_constraints(
        parsed: ParsedUtterance
    ) -> ParsedUtterance:
        raw = parsed.raw_utterance.casefold()

        after_match = re.search(
            r"\bпісля\s+(\d{4})\b",
            raw
        )
        if after_match:
            parsed.structured_constraints.year_from = int(
                after_match.group(1)
            )

        before_match = re.search(
            r"\b(?:до|не\s+пізніше)\s+(\d{4})\b",
            raw,
        )
        if before_match:
            parsed.structured_constraints.year_to = int(
                before_match.group(1)
            )

        pages_min_match = re.search(
            r"\b(?:від|не\s+менше)\s+(\d+)\s+стор",
            raw,
        )
        if pages_min_match:
            parsed.structured_constraints.pages_min = int(
                pages_min_match.group(1)
            )

        pages_max_match = re.search(
            r"\b(?:до|не\s+більше)\s+(\d+)\s+стор",
            raw,
        )
        if pages_max_match:
            parsed.structured_constraints.pages_max = int(
                pages_max_match.group(1)
            )

        return parsed

    @staticmethod
    def normalize_semantic_query(
        parsed: ParsedUtterance
    ) -> ParsedUtterance:
        if parsed.semantic_query.text:
            parsed.semantic_query.text = re.sub(
                r"\s+",
                " ",
                parsed.semantic_query.text,
            ).strip() or None

        return parsed

    @staticmethod
    def cleanup_unresolved_entities(
        parsed: ParsedUtterance,
        candidates
    ) -> ParsedUtterance:
        candidates_by_field = candidates.get("_by_mention", {})
        resolved_values = [
            *parsed.books,
            *parsed.structured_constraints.authors,
            *parsed.structured_constraints.categories,
            *parsed.structured_constraints.series,
            *parsed.structured_constraints.publishers,
            *parsed.structured_constraints.languages,
            *parsed.structured_constraints.periods,
            *parsed.structured_constraints.types,
        ]

        for field in (
            "authors",
            "books",
            "categories",
            "series",
            "publishers",
            "languages",
            "periods",
            "types",
        ):
            values = getattr(parsed.unresolved_entities, field)
            cleaned = [
                value
                for value in values
                if not (
                    field == "categories"
                    and NLUValidator._is_non_category_constraint_phrase(value)
                )
                and not NLUValidator._matches_semantic_text(
                    value,
                    parsed.semantic_query.text,
                )
                and not (
                    field == "categories"
                    and NLUValidator._generic_mention_matches_resolved(
                        value,
                        resolved_values,
                    )
                )
                and not NLUValidator._matches_any_resolved_value(
                    value,
                    resolved_values,
                )
                and not NLUValidator._mention_resolved_by_candidates(
                    value,
                    resolved_values,
                    candidates_by_field.get(field, {}),
                )
            ]
            setattr(parsed.unresolved_entities, field, cleaned)

        for field in (
            "authors",
            "books",
            "categories",
            "series",
            "publishers",
            "languages",
            "periods",
            "types",
        ):
            values = getattr(
                parsed.unresolved_entities,
                field,
            )
            setattr(
                parsed.unresolved_entities,
                field,
                NLUValidator._dedupe_entity_aliases(
                    values
                ),
            )

        return parsed

    @staticmethod
    def promote_exact_metadata_candidates(
        parsed: ParsedUtterance,
        mentions,
        candidates,
    ) -> ParsedUtterance:
        """Prefer exact catalog metadata over a semantic-only interpretation."""
        field_specs = (
            (
                "categories",
                mentions.possible_categories,
                parsed.structured_constraints.categories,
            ),
        )
        by_mention = candidates.get("_by_mention", {})
        non_category_values = [
            *parsed.structured_constraints.languages,
            *parsed.structured_constraints.periods,
            *parsed.structured_constraints.types,
        ]

        for field, field_mentions, target in field_specs:
            mention_candidates = by_mention.get(field, {})
            for mention in field_mentions:
                if (
                    field == "categories"
                    and NLUValidator._matches_any_resolved_value(
                        mention,
                        non_category_values,
                    )
                ):
                    continue
                exact = NLUValidator._exact_candidate(
                    mention,
                    mention_candidates.get(mention, []),
                )
                if exact:
                    if exact not in target:
                        target.append(exact)
                    NLUValidator._remove_semantic_mention(
                        parsed,
                        mention,
                    )

        return parsed

    @staticmethod
    def _remove_semantic_mention(
        parsed: ParsedUtterance,
        mention: str,
    ) -> None:
        text = parsed.semantic_query.text
        mention_key = FuzzyMatcher.canonical_key(
            mention
        )
        if not text or not mention_key:
            return

        tokens = list(
            re.finditer(
                r"[\w']+",
                text,
                flags=re.UNICODE,
            )
        )
        length = len(mention_key)
        for start in range(
            len(tokens) - length + 1
        ):
            end = start + length
            phrase = " ".join(
                token.group(0)
                for token in tokens[start:end]
            )
            if (
                FuzzyMatcher.canonical_key(phrase)
                != mention_key
            ):
                continue

            before = text[:tokens[start].start()]
            after = text[tokens[end - 1].end():]
            remaining = re.sub(
                r"\s+",
                " ",
                f"{before} {after}",
            ).strip(" ,;:-")
            parsed.semantic_query.text = (
                remaining or None
            )
            return

    @staticmethod
    def _exact_candidate(
        mention: str,
        choices: list[str],
    ) -> str | None:
        mention_normalized = FuzzyMatcher.normalize(mention)
        mention_key = FuzzyMatcher.canonical_key(mention)
        for choice in choices:
            if (
                FuzzyMatcher.normalize(choice) == mention_normalized
                or FuzzyMatcher.canonical_key(choice) == mention_key
            ):
                return choice
        return None

    @staticmethod
    def _matches_any_resolved_value(
        value: str,
        resolved_values: list[str],
    ) -> bool:
        if not resolved_values:
            return False
        return bool(
            FuzzyMatcher.alias_matches(
                value,
                resolved_values,
                limit=1,
            )
        )

    @staticmethod
    def normalize_intent(
        parsed: ParsedUtterance,
        dialog_context: dict | None = None,
    ) -> ParsedUtterance:
        context = dialog_context or {}
        text = FuzzyMatcher.normalize(parsed.raw_utterance)

        if NLUValidator._is_acknowledgement(text):
            parsed.intent = "acknowledgement"
            parsed.books = []
            parsed.structured_constraints = type(
                parsed.structured_constraints
            )()
            parsed.semantic_query.text = None
            parsed.unresolved_entities = type(
                parsed.unresolved_entities
            )()
            return parsed

        if NLUValidator._is_explanation_request(text):
            parsed.intent = "explain_recommendation"
            return parsed

        if (
            parsed.intent == "greeting"
            and NLUValidator._contains_recommendation_request(text)
        ):
            parsed.intent = "recommend_book"

        pending_action = context.get("pending_action")
        can_resume_pending = parsed.intent in {
            "clarification_answer",
            "unknown",
        }
        if (
            can_resume_pending
            and pending_action == "author_query"
            and (
                parsed.structured_constraints.authors
                or parsed.unresolved_entities.authors
            )
        ):
            parsed.intent = "author_query"
        elif (
            can_resume_pending
            and pending_action == "book_query"
            and (
                parsed.books
                or parsed.unresolved_entities.books
            )
        ):
            parsed.intent = "book_query"
        elif (
            can_resume_pending
            and pending_action == "profile_cold_start"
            and (
                parsed.books
                or parsed.unresolved_entities.books
                or NLUValidator._has_search_preferences(parsed)
            )
        ):
            parsed.intent = "clarification_answer"

        if (
            parsed.intent == "clarification_answer"
            and NLUValidator._contains_recommendation_request(text)
            and NLUValidator._has_explicit_recommendation_target(
                parsed,
                text,
            )
        ):
            parsed.intent = "recommend_book"

        return parsed

    @staticmethod
    def _is_acknowledgement(text: str) -> bool:
        compact = text.strip(" .,!?")
        return compact in {
            "дякую",
            "дуже дякую",
            "спасибі",
            "добре",
            "гаразд",
            "зрозуміло",
            "ок",
            "окей",
        }

    @staticmethod
    def _is_explanation_request(text: str) -> bool:
        return any(
            marker in text
            for marker in (
                "чому саме ці",
                "чому ти це порад",
                "чому ти порад",
                "поясни чому",
                "поясни рекомендац",
                "поясни свій вибір",
            )
        )

    @staticmethod
    def _contains_recommendation_request(text: str) -> bool:
        return any(
            marker in text
            for marker in (
                "порад",
                "порекоменду",
                "що почитати",
                "що порекомендуєш почитати",
                "підбери книг",
            )
        )

    @staticmethod
    def _has_search_preferences(parsed: ParsedUtterance) -> bool:
        constraints = parsed.structured_constraints
        return bool(
            parsed.semantic_query.text
            or any(
                getattr(constraints, field)
                for field in (
                    "authors",
                    "categories",
                    "series",
                    "publishers",
                    "languages",
                    "periods",
                    "types",
                )
            )
            or any(
                getattr(constraints, field) is not None
                for field in (
                    "year_from",
                    "year_to",
                    "pages_min",
                    "pages_max",
                )
            )
        )

    @staticmethod
    def _has_explicit_recommendation_target(
        parsed: ParsedUtterance,
        text: str,
    ) -> bool:
        unresolved = parsed.unresolved_entities
        return bool(
            parsed.books
            or NLUValidator._has_search_preferences(parsed)
            or any(
                getattr(unresolved, field)
                for field in (
                    "authors",
                    "books",
                    "categories",
                    "series",
                    "publishers",
                    "languages",
                    "periods",
                    "types",
                )
            )
            or "для мене" in text
            or "моїми вподобаннями" in text
            or "персональн" in text
        )

    @staticmethod
    def _dedupe_entity_aliases(
        values
    ) -> list[str]:
        unique = []
        seen = set()

        for value in values:
            key = FuzzyMatcher.canonical_key(
                value
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(value)

        return unique

    @staticmethod
    def _preserve_mentions_for_field(
        target,
        mentions,
        candidates,
        resolved_values,
        candidates_by_mention,
        field_name: str | None = None,
    ):
        candidates = candidates or []
        resolved_values = resolved_values or []
        candidates_by_mention = candidates_by_mention or {}

        for mention in mentions:
            if NLUValidator._is_generic_reference(
                mention
            ):
                continue

            if (
                field_name == "categories"
                and
                NLUValidator._is_non_category_constraint_phrase(
                    mention
                )
            ):
                continue

            if mention in candidates:
                continue

            if mention in resolved_values:
                continue

            mention_candidates = (
                candidates_by_mention.get(
                    mention,
                    []
                )
            )
            if any(
                candidate in resolved_values
                for candidate in mention_candidates
            ):
                continue

            if not mention:
                continue

            if mention not in target:
                target.append(
                    mention
                )

    @staticmethod
    def _is_generic_reference(
        mention: str
    ) -> bool:
        return mention.casefold().strip() in {
            "автор",
            "автора",
            "авторка",
            "книга",
            "книгу",
            "твір",
            "твори",
            "вона",
            "він",
            "його",
            "її",
        }

    @staticmethod
    def _is_non_category_constraint_phrase(
        mention: str
    ) -> bool:
        text = mention.casefold().strip()

        if re.search(r"\b\d{4}\b", text):
            return True

        stems = [
            "паперов",
            "електрон",
            "аудіо",
            "українськ",
            "англійськ",
            "німецьк",
            "французьк",
            "польськ",
            "російськ",
            "мов",
            "сторін",
        ]

        return any(
            stem in text
            for stem in stems
        )

    @staticmethod
    def _matches_semantic_text(
        mention: str,
        semantic_text: str | None,
    ) -> bool:
        if not semantic_text:
            return False

        mention_tokens = NLUValidator._informative_mention_tokens(
            mention
        )
        semantic_tokens = set(
            FuzzyMatcher.canonical_key(
                semantic_text
            )
        )
        return bool(mention_tokens) and all(
            token in semantic_tokens
            for token in mention_tokens
        )

    @staticmethod
    def _generic_mention_matches_resolved(
        mention: str,
        resolved_values: list[str],
    ) -> bool:
        mention_tokens = NLUValidator._informative_mention_tokens(
            mention
        )
        if not mention_tokens:
            return False
        return any(
            all(
                token in FuzzyMatcher.canonical_key(value)
                for token in mention_tokens
            )
            for value in resolved_values
        )

    @staticmethod
    def _informative_mention_tokens(
        value: str,
    ) -> tuple[str, ...]:
        generic = {
            token
            for phrase in (
                "книга",
                "книжка",
                "жанр",
                "категорія",
                "про",
                "у",
                "в",
                "на",
            )
            for token in FuzzyMatcher.canonical_key(phrase)
        }
        return tuple(
            token
            for token in FuzzyMatcher.canonical_key(value)
            if token not in generic
        )

    @staticmethod
    def _order_values_by_utterance(
        values,
        utterance: str
    ):
        raw = NLUValidator._normalize_text(
            utterance
        )

        return sorted(
            values,
            key=lambda value: NLUValidator._position_in_text(
                value,
                raw,
            )
        )

    @staticmethod
    def _position_in_text(
        value: str,
        normalized_text: str
    ) -> int:
        key = NLUValidator._semantic_key(
            value
        )
        words = re.findall(
            r"[\w']+",
            normalized_text
        )

        for index, word in enumerate(
            words
        ):
            if NLUValidator._semantic_key(
                word
            ) == key:
                return index

        return len(words)

    @staticmethod
    def _semantic_key(
        value: str
    ) -> str:
        text = NLUValidator._normalize_text(
            value
        )
        words = re.findall(
            r"[\w']+",
            text
        )
        if not words:
            return text

        word = words[0]
        for suffix in (
            "ою",
            "ею",
            "єю",
            "ам",
            "ям",
            "ах",
            "ях",
            "у",
            "ю",
            "а",
            "я",
            "и",
            "і",
            "ї",
            "е",
        ):
            if (
                word.endswith(suffix)
                and
                len(word) > len(suffix) + 2
            ):
                return word[:-len(suffix)]

        return word

    @staticmethod
    def _normalize_text(
        value: str
    ) -> str:
        return (
            value
            .casefold()
            .replace("’", "'")
            .replace("`", "'")
            .replace("ʼ", "'")
        )

    @staticmethod
    def _mention_resolved_by_candidates(
        mention: str,
        resolved_values,
        candidates_by_mention,
    ) -> bool:
        mention_candidates = (
            candidates_by_mention.get(
                mention,
                []
            )
        )

        return any(
            candidate in resolved_values
            for candidate in mention_candidates
        )

    @staticmethod
    def validate_allowed_values(
        parsed: ParsedUtterance,
        allowed_languages,
        allowed_periods,
        allowed_types,
        allowed_authors,
        allowed_books,
        allowed_categories,
        allowed_series,
        allowed_publishers
    ):

        (
            parsed.structured_constraints.languages,
            invalid_languages,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.languages,
            allowed_languages,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.languages,
            invalid_languages,
        )

        (
            parsed.structured_constraints.periods,
            invalid_periods,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.periods,
            allowed_periods,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.periods,
            invalid_periods,
        )

        (
            parsed.structured_constraints.types,
            invalid_types,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.types,
            allowed_types,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.types,
            invalid_types,
        )

        (
            parsed.structured_constraints.authors,
            invalid_authors,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.authors,
            allowed_authors,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.authors,
            invalid_authors,
        )

        (
            parsed.structured_constraints.categories,
            invalid_categories,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.categories,
            allowed_categories,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.categories,
            invalid_categories,
        )

        (
            parsed.structured_constraints.series,
            invalid_series,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.series,
            allowed_series,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.series,
            invalid_series,
        )

        (
            parsed.structured_constraints.publishers,
            invalid_publishers,
        ) = NLUValidator._split_allowed(
            parsed.structured_constraints.publishers,
            allowed_publishers,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.publishers,
            invalid_publishers,
        )

        (
            parsed.books,
            invalid_books,
        ) = NLUValidator._split_allowed(
            parsed.books,
            allowed_books,
        )
        NLUValidator._append_unique(
            parsed.unresolved_entities.books,
            invalid_books,
        )

        return parsed
