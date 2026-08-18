from openai import OpenAI

from RAG.debug import debug_event


class LLMClient:

    def __init__(
        self,
        api_key: str,
        model: str
    ):

        self.client = OpenAI(
            api_key=api_key
        )

        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        debug_event(
            "nlg",
            f"response generation → LLM {self.model}",
        )

        response = (
            self.client.chat.completions.create(
                model=self.model,
                # temperature=0.3,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ]
            )
        )

        text = (
            response
            .choices[0]
            .message.content
        )
        return text
