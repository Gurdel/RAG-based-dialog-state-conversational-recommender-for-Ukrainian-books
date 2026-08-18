import json

from openai import OpenAI

from RAG.config.settings import settings

from RAG.nlu.schemas import ParsedUtterance

from RAG.nlu.prompts import build_system_prompt

from RAG.nlu.metadata_provider import MetadataProvider

from RAG.nlu.retrieval.candidate_retriever import (
    CandidateRetriever
)

from RAG.nlu.validator import NLUValidator

from RAG.nlu.entity_extraction.mention_extractor import MentionExtractor
from RAG.debug import compact_data, debug_print


client = OpenAI(
    api_key=settings.OPENAI_API_KEY
)


class NLUParser:

    _CONTEXT_CANDIDATE_KEYS = {
        "authors": (
            "current_focus_authors",
        ),
        "books": (
            "current_focus_books",
            "last_recommended_books",
            "last_liked_books",
        ),
    }

    def __init__(self):

        self.metadata = MetadataProvider(settings.BOOKS_DB_PATH)
        self.languages = self.metadata.get_languages()
        self.periods = self.metadata.get_periods()
        self.types = self.metadata.get_types()

        self.candidates = CandidateRetriever(
            settings.BOOKS_DB_PATH
        )

        self.mention_extractor = MentionExtractor()

    def parse(
        self,
        utterance: str,
        dialog_context: dict | None = None,
    ) -> ParsedUtterance:
        possible_mentions = self.mention_extractor.extract(utterance)
        possible_mentions = (
            self.candidates
            .enrich_exact_category_mentions(
                possible_mentions,
                utterance,
            )
        )

        candidates = self.candidates.retrieve(possible_mentions)
        candidates = self._add_context_candidates(
            candidates,
            dialog_context,
        )
        compact_context = compact_data(
            dialog_context or {}
        )
        if compact_context:
            debug_print(
                "nlu.context",
                compact_context,
            )

        system_prompt = build_system_prompt(
            languages=self.languages,
            periods=self.periods,
            types=self.types,
            author_candidates=candidates.get("authors"),
            book_candidates=candidates.get("books"),
            category_candidates=candidates.get("categories"),
            series_candidates=candidates.get("series"),
            publisher_candidates=candidates.get("publishers"),
            dialog_context=dialog_context,
        )
        response = client.chat.completions.create(
            model=settings.OPENAI_NLU_MODEL,
            **(
                {
                    "reasoning_effort": (
                        settings.OPENAI_NLU_REASONING_EFFORT
                    )
                }
                if settings.OPENAI_NLU_REASONING_EFFORT
                else {}
            ),
            # temperature=0.1,
            response_format={
                "type": "json_object"
            },
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": utterance
                }
            ]
        )
        content = (
            response
            .choices[0]
            .message
            .content
        )

        data = json.loads(content)

        parsed = ParsedUtterance(**data)
        debug_print(
            "nlu.llm",
            {
                "model": settings.OPENAI_NLU_MODEL,
                "frame": parsed,
            },
        )
        parsed = (
            NLUValidator
            .validate_allowed_values(
                parsed=parsed,
                allowed_languages=self.languages,
                allowed_periods=self.periods,
                allowed_types=self.types,
                allowed_authors=candidates.get("authors"),
                allowed_books=candidates.get("books"),
                allowed_categories=candidates.get("categories"),
                allowed_series=candidates.get("series"),
                allowed_publishers=candidates.get("publishers"),
            )
        )
        parsed = (
            NLUValidator
            .normalize_temporal_constraints(
                parsed
            )
        )
        parsed = (
            NLUValidator
            .normalize_semantic_query(
                parsed
            )
        )
        parsed = (
            NLUValidator
            .promote_exact_metadata_candidates(
                parsed=parsed,
                mentions=possible_mentions,
                candidates=candidates,
            )
        )
        parsed = (
            NLUValidator
            .preserve_unresolved_mentions(
                parsed=parsed,
                mentions=possible_mentions,
                candidates=candidates,
            )
        )
        parsed = (
            NLUValidator
            .cleanup_unresolved_entities(
                parsed=parsed,
                candidates=candidates,
            )
        )
        parsed = (
            NLUValidator
            .normalize_intent(
                parsed,
                dialog_context=dialog_context,
            )
        )
        return parsed

    @classmethod
    def _add_context_candidates(
        cls,
        candidates: dict,
        dialog_context: dict | None,
    ) -> dict:
        """Allow validator to accept canonical entities restored from state."""
        context = dialog_context or {}
        enriched = dict(candidates)
        pending_candidates = context.get(
            "pending_candidates",
            {},
        ) or {}

        for field in (
            "authors",
            "books",
            "categories",
            "series",
            "publishers",
        ):
            contextual_values = []
            for key in cls._CONTEXT_CANDIDATE_KEYS.get(
                field,
                (),
            ):
                contextual_values.extend(
                    context.get(key, []) or []
                )
            contextual_values.extend(
                pending_candidates.get(
                    field,
                    [],
                )
                or []
            )
            enriched[field] = list(
                dict.fromkeys(
                    [
                        *(candidates.get(field) or []),
                        *contextual_values,
                    ]
                )
            )

        return enriched
