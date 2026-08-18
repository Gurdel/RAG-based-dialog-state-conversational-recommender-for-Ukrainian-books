from RAG.dm.repositories.books_repository import (
    BooksRepository
)

from RAG.config.settings import settings

from RAG.nlu.schemas import (
    StructuredConstraints
)

repo = BooksRepository(
    settings.BOOKS_DB_PATH
)

constraints = StructuredConstraints(
    authors=[
        "Сергій Жадан"
    ],
    languages=[
        "Українська",
        "Сербська",
    ]
)

result = repo.search_book_ids(
    constraints
)

print(result[:10])
