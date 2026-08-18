import json

from openai import OpenAI

from RAG.config.settings import settings

from RAG.nlu.entity_extraction.mention_prompts import (
    MENTION_PROMPT
)

from RAG.nlu.entity_extraction.mention_schemas import (
    MentionExtraction
)
from RAG.debug import debug_print


client = OpenAI(
    api_key=settings.OPENAI_API_KEY
)


class MentionExtractor:

    def extract(
        self,
        utterance: str
    ) -> MentionExtraction:

        response = client.chat.completions.create(
            model=settings.OPENAI_MENTION_MODEL,
            **(
                {
                    "reasoning_effort": (
                        settings.OPENAI_MENTION_REASONING_EFFORT
                    )
                }
                if settings.OPENAI_MENTION_REASONING_EFFORT
                else {}
            ),
            # temperature=0,
            response_format={
                "type": "json_object"
            },
            messages=[
                {
                    "role": "system",
                    "content": MENTION_PROMPT
                },
                {
                    "role": "user",
                    "content": utterance
                }
            ]
        )

        data = json.loads(
            response.choices[0]
            .message.content
        )

        mentions = MentionExtraction(**data)
        debug_print(
            "nlu.mentions",
            {
                "model": settings.OPENAI_MENTION_MODEL,
                "values": mentions,
            },
        )
        return mentions
