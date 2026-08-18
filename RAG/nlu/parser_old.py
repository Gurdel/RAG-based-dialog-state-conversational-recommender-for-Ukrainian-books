import json

from openai import OpenAI

from RAG.config.settings import settings

from RAG.nlu.schemas import ParsedUtterance

from RAG.nlu.prompts import build_system_prompt

from RAG.nlu.metadata_provider import MetadataProvider

from RAG.nlu.candidate_retriever_old import (
    CandidateRetriever
)

from RAG.nlu.validator import NLUValidator


client = OpenAI(
    api_key=settings.OPENAI_API_KEY
)


class NLUParser:

    def __init__(self):

        self.metadata = MetadataProvider(
            settings.BOOKS_DB_PATH
        )

        self.candidates = CandidateRetriever(
            settings.BOOKS_DB_PATH
        )

    def parse(
        self,
        utterance: str
    ) -> ParsedUtterance:

        languages = (
            self.metadata.get_languages()
        )

        periods = (
            self.metadata.get_periods()
        )

        types = (
            self.metadata.get_types()
        )

        author_candidates = (
            self.candidates
            .retrieve_author_candidates(
                utterance
            )
        )

        book_candidates = (
            self.candidates
            .retrieve_book_candidates(
                utterance
            )
        )

        category_candidates = (
            self.candidates
            .retrieve_category_candidates(
                utterance
            )
        )

        series_candidates = (
            self.candidates
            .retrieve_series_candidates(
                utterance
            )
        )

        publisher_candidates = (
            self.candidates
            .retrieve_publishers_candidates(
                utterance
            )
        )

        system_prompt = build_system_prompt(
            languages=languages,
            periods=periods,
            types=types,
            author_candidates=author_candidates,
            book_candidates=book_candidates,
            category_candidates=category_candidates,
            series_candidates=series_candidates,
            publisher_candidates=publisher_candidates
        )

        print('DEBUG: NLUParser: system_prompt =', system_prompt)

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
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

        print('DEBUG: NLUParser: response =', response)

        content = (
            response
            .choices[0]
            .message
            .content
        )

        data = json.loads(content)

        print('DEBUG: NLUParser: data =', data)

        parsed = ParsedUtterance(**data)

        parsed = (
            NLUValidator
            .validate_allowed_values(
                parsed=parsed,
                allowed_languages=languages,
                allowed_periods=periods,
                allowed_types=types,
                allowed_authors=author_candidates,
                allowed_books=book_candidates,
                allowed_categories=category_candidates,
                allowed_series=series_candidates,
                allowed_publishers=publisher_candidates
            )
        )

        return parsed
