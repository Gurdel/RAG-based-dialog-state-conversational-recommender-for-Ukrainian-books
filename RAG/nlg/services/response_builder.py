from RAG.nlg.schemas import (
    AuthorForNLG,
    BookForNLG,
    RecommendationContext
)


class ResponseBuilder:

    def build_books_block(
        self,
        context: RecommendationContext
    ) -> str:

        blocks = []

        for idx, book in enumerate(
            context.books,
            start=1
        ):
            blocks.append(
                self._build_book_details(
                    book,
                    idx
                )
            )

        return "\n".join(blocks)

    def build_book_details_block(
        self,
        books: list[BookForNLG]
    ) -> str:
        return "\n\n".join(
            self._build_book_details(
                book,
                idx
            )
            for idx, book in enumerate(
                books,
                start=1
            )
        )

    def build_recommendation_history(
        self,
        books: list[BookForNLG],
        message: str | None = None,
    ) -> str:
        lines = [
            message
            or "Ось останні унікальні твори, які я вам рекомендував."
        ]

        for idx, book in enumerate(books, start=1):
            authors = (
                f" — {', '.join(book.authors)}"
                if book.authors
                else ""
            )
            details = [
                value
                for value in (
                    book.type,
                    str(book.year) if book.year else None,
                )
                if value
            ]
            suffix = (
                f" ({', '.join(details)})"
                if details
                else ""
            )
            lines.append(
                f"{idx}. {book.name}{authors}{suffix}"
            )

        return "\n".join(lines)

    def build_authors_block(
        self,
        authors: list[AuthorForNLG]
    ) -> str:
        blocks = []

        for idx, author in enumerate(
            authors,
            start=1
        ):
            fields = [
                f"{idx}. {author.name}",
                f"Повне ім'я: {author.full_name or ''}",
                f"Дата народження: {author.date_of_birth or ''}",
                f"Кількість творів у базі: {author.items_count or ''}",
                f"Біографія: {author.biography or ''}",
                f"Додаткова інформація: {author.additional_info or ''}",
            ]
            blocks.append(
                "\n".join(fields)
            )

        return "\n\n".join(blocks)

    def _build_book_details(
        self,
        book: BookForNLG,
        idx: int
    ) -> str:
        fields = [f"{idx}. {book.name}"]
        optional_fields = (
            ("Автори", ", ".join(book.authors)),
            ("Категорії", ", ".join(book.categories)),
            (
                "Опис",
                book.description or "Опис відсутній у базі.",
            ),
            ("Тип", book.type),
            ("Мова", book.language),
            ("Видавництво", book.publisher),
            ("Серія", book.series),
            ("Період", book.period),
            ("Рік", book.year),
            ("Сторінок", book.pages),
            ("Формат", book.format),
            ("Тип палітурки", book.binding_type),
        )
        fields.extend(
            f"{label}: {value}"
            for label, value in optional_fields
            if value not in (None, "", [])
        )

        return "\n".join(fields)
