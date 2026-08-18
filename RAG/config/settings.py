import os
from pathlib import Path

from dotenv import load_dotenv

RAG_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

load_dotenv(RAG_ENV_PATH)
load_dotenv()


class Settings:

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    BOOKS_DB_PATH = os.getenv("BOOKS_DB_PATH")
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH")

    # OPENAI_MODEL remains a backward-compatible override for deployments
    # that have not split models by pipeline role yet.
    OPENAI_MODEL = (
        os.getenv("OPENAI_MODEL")
        or "gpt-5-mini"
    )

    OPENAI_MENTION_MODEL = (
        os.getenv("OPENAI_MENTION_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-5.6-luna"
    )
    OPENAI_NLU_MODEL = (
        os.getenv("OPENAI_NLU_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-5.6-terra"
    )
    OPENAI_NLG_MODEL = (
        os.getenv("OPENAI_NLG_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-5-mini"
    )

    OPENAI_MENTION_REASONING_EFFORT = (
        os.getenv("OPENAI_MENTION_REASONING_EFFORT")
        or (
            "none"
            if OPENAI_MENTION_MODEL.startswith("gpt-5.6")
            else None
        )
    )
    OPENAI_NLU_REASONING_EFFORT = (
        os.getenv("OPENAI_NLU_REASONING_EFFORT")
        or (
            "low"
            if OPENAI_NLU_MODEL.startswith("gpt-5.6")
            else None
        )
    )

    DEFAULT_USER_ID = int(
        os.getenv(
            "DEFAULT_USER_ID",
            "1"
        )
    )


settings = Settings()
