from RAG.dm.schemas import (
    ClarificationResult,
    NoResultsResult,
)


class ClarificationService:
    def profile_cold_start(
        self
    ):
        return ClarificationResult(
            question=(
                "Я ще не знаю ваших книжкових уподобань. "
                "Назвіть кілька книг, які вам сподобалися, "
                "або додайте фільтри — наприклад жанр, "
                "автора, тему чи літературний період."
            ),
            missing_fields=[
                "books",
                "categories",
                "semantic_query.text",
            ],
            pending_action="profile_cold_start",
        )

    # Too many books
    def too_many_results(
        self,
        count: int
    ):
        if count > 1000:

            return ClarificationResult(
                question=(
                    "Можете уточнити жанр або тему книги?"
                ),
                missing_fields=[
                    "categories",
                    "semantic_query.text",
                ]
            )
        if count > 300:

            return ClarificationResult(
                question=(
                    "Вас цікавить сучасна чи класична література?"
                ),
                missing_fields=[
                    "periods",
                ]
            )
        return None

    # No books
    def no_results(
        self
    ):
        return NoResultsResult(
            reason=(
                "За такими умовами книги не знайдено. "
                "Можливо змінимо критерії пошуку?"
            )
        )
