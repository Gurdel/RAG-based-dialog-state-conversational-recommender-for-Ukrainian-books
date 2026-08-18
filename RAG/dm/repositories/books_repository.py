import sqlite3
import re
import unicodedata

from RAG.dm.sql_builder import SQLQueryBuilder
from RAG.nlu.retrieval.fuzzy_matcher import FuzzyMatcher
from RAG.nlu.retrieval.metadata_loader import MetadataLoader
from RAG.debug import debug_event

from RAG.nlu.schemas import (
    StructuredConstraints
)


class BooksRepository:

    _SQLITE_BATCH_SIZE = 800

    def __init__(
        self,
        db_path: str
    ):

        self.db_path = db_path
        self.metadata_loader = MetadataLoader(
            db_path
        )

    def suggest_metadata(
        self,
        entity_type: str,
        values: list[str],
        limit: int = 5,
    ) -> list[str]:
        loaders = {
            "authors": self.metadata_loader.load_authors,
            "books": self.metadata_loader.load_books,
            "categories": self.metadata_loader.load_categories,
            "series": self.metadata_loader.load_series,
            "publishers": self.metadata_loader.load_publishers,
            "languages": self.metadata_loader.load_languages,
            "periods": self.metadata_loader.load_periods,
            "types": self.metadata_loader.load_types,
        }
        loader = loaders.get(
            entity_type
        )
        if loader is None:
            return []

        choices = loader()
        suggestions_by_value = []
        for value in values:
            suggestions_by_value.append(
                FuzzyMatcher.suggest(
                    value,
                    choices,
                    limit=limit,
                    strict=(entity_type == "books"),
                )
            )

        suggestions = []
        for rank in range(limit):
            for value_suggestions in suggestions_by_value:
                if rank >= len(value_suggestions):
                    continue
                suggestion = value_suggestions[rank]
                if suggestion not in suggestions:
                    suggestions.append(
                        suggestion
                    )
                if len(suggestions) >= limit:
                    break
            if len(suggestions) >= limit:
                break

        debug_event(
            "dm",
            (
                f"metadata suggestions → field={entity_type}, "
                f"count={len(suggestions)}"
            ),
        )
        return suggestions


    def search_book_ids(
        self,
        constraints: StructuredConstraints
    ) -> list[str]:

        query, params = (
            SQLQueryBuilder.build(
                constraints
            )
        )

        conn = sqlite3.connect(
            self.db_path
        )

        rows = conn.execute(
            query,
            params
        ).fetchall()

        conn.close()

        debug_event(
            "sql",
            f"query ✓ rows={len(rows)}",
        )

        return [
            row[0]
            for row in rows
        ]

    @staticmethod
    def _normalize_work_component(
        value: str,
    ) -> str:
        normalized = unicodedata.normalize(
            "NFKC",
            value or "",
        ).casefold()
        normalized = (
            normalized
            .replace("’", "'")
            .replace("ʼ", "'")
            .replace("`", "'")
            .replace("i", "і")
        )
        return " ".join(
            re.findall(
                r"[\w']+",
                normalized,
                flags=re.UNICODE,
            )
        )

    def get_work_keys(
        self,
        book_ids: list[str],
    ) -> dict[str, str]:
        unique_ids = list(
            dict.fromkeys(book_ids)
        )
        if not unique_ids:
            return {}

        titles: dict[str, str] = {}
        authors: dict[str, list[str]] = {}
        conn = sqlite3.connect(
            self.db_path
        )
        try:
            for start in range(
                0,
                len(unique_ids),
                self._SQLITE_BATCH_SIZE,
            ):
                batch = unique_ids[
                    start:
                    start + self._SQLITE_BATCH_SIZE
                ]
                placeholders = ",".join(
                    ["?"] * len(batch)
                )
                rows = conn.execute(
                    f"""
                    SELECT
                        b.id,
                        b.name,
                        a.name
                    FROM books b
                    LEFT JOIN book_authors ba
                        ON ba.book_id = b.id
                    LEFT JOIN authors a
                        ON a.id = ba.author_id
                    WHERE b.id IN ({placeholders})
                    ORDER BY b.id, a.name
                    """,
                    batch,
                ).fetchall()

                for book_id, title, author in rows:
                    titles[book_id] = title or ""
                    if author:
                        authors.setdefault(
                            book_id,
                            [],
                        ).append(author)
        finally:
            conn.close()

        keys = {}
        for book_id in unique_ids:
            title_key = self._normalize_work_component(
                titles.get(book_id, book_id)
            )
            author_key = "|".join(
                sorted(
                    {
                        self._normalize_work_component(author)
                        for author in authors.get(book_id, [])
                    }
                )
            )
            keys[book_id] = (
                f"{title_key}::{author_key}"
            )

        return keys

    def deduplicate_book_ids(
        self,
        book_ids: list[str],
        limit: int | None = None,
    ) -> list[str]:
        work_keys = self.get_work_keys(
            book_ids
        )
        selected = []
        seen = set()
        for book_id in book_ids:
            work_key = work_keys.get(
                book_id,
                book_id,
            )
            if work_key in seen:
                continue
            seen.add(work_key)
            selected.append(book_id)
            if (
                limit is not None
                and len(selected) >= limit
            ):
                break

        return selected


    def get_books(
        self,
        book_ids: list[str]
    ):

        if not book_ids:
            return []

        placeholders = ",".join(
            ["?"] * len(book_ids)
        )

        query = f"""
        SELECT
            b.id,
            b.name,
            b.description,
            b.code,
            b.isbn,
            b.language,
            b.type,
            b.year,
            b.pages,
            b.format,
            b.images,
            b.paper_type,
            b.binding_type,
            b.weight,
            b.circulation,
            p.name AS publisher,
            pr.name AS period,
            s.name AS series
        FROM books b
        LEFT JOIN publishers p
            ON p.id = b.publisher_id
        LEFT JOIN periods pr
            ON pr.id = b.period_id
        LEFT JOIN series s
            ON s.id = b.series_id
        WHERE b.id IN ({placeholders})
        """

        conn = sqlite3.connect(
            self.db_path
        )

        rows = conn.execute(
            query,
            book_ids
        ).fetchall()

        conn.close()

        books = []

        for row in rows:

            books.append(
                {
                    "id": row[0],
                    "name": row[1],
                    "description": row[2],
                    "code": row[3],
                    "isbn": row[4],
                    "language": row[5],
                    "type": row[6],
                    "year": row[7],
                    "pages": row[8],
                    "format": row[9],
                    "images": row[10],
                    "paper_type": row[11],
                    "binding_type": row[12],
                    "weight": row[13],
                    "circulation": row[14],
                    "publisher": row[15],
                    "period": row[16],
                    "series": row[17],
                }
            )

        by_id = {
            book["id"]: book
            for book in books
        }

        return [
            by_id[book_id]
            for book_id in book_ids
            if book_id in by_id
        ]


    def get_books_for_nlg(
        self,
        book_ids: list[str]
    ):
        books = self.get_books(
            book_ids
        )

        for book in books:
            book["authors"] = (
                self.get_book_authors(
                    book["id"]
                )
            )
            book["categories"] = (
                self.get_book_categories(
                    book["id"]
                )
            )

        return books


    def get_book_ids_by_names(
        self,
        book_names: list[str]
    ) -> list[str]:
        book_ids = []

        for book_name in book_names:
            book_id = self.get_book_id_by_name(
                book_name
            )
            if book_id:
                book_ids.append(
                    book_id
                )

        return book_ids


    def get_book_authors(
        self,
        book_id: str
    ) -> list[str]:

        conn = sqlite3.connect(
            self.db_path
        )

        rows = conn.execute(
            """
            SELECT a.name

            FROM authors a

            JOIN book_authors ba
                ON ba.author_id = a.id

            WHERE ba.book_id = ?
            """,
            (book_id,)
        ).fetchall()

        conn.close()

        return [
            row[0]
            for row in rows
        ]


    def get_book_categories(
        self,
        book_id: str
    ) -> list[str]:

        conn = sqlite3.connect(
            self.db_path
        )

        rows = conn.execute(
            """
            SELECT c.name

            FROM categories c

            JOIN book_categories bc
                ON bc.category_id = c.id

            WHERE bc.book_id = ?
            """,
            (book_id,)
        ).fetchall()

        conn.close()

        return [
            row[0]
            for row in rows
        ]


    def get_authors_by_names(
        self,
        author_names: list[str]
    ):
        if not author_names:
            return []

        placeholders = ",".join(
            ["?"] * len(author_names)
        )

        conn = sqlite3.connect(
            self.db_path
        )

        rows = conn.execute(
            f"""
            SELECT
                id,
                name,
                biography,
                full_name,
                date_of_birth,
                additional_info,
                items_count
            FROM authors
            WHERE name IN ({placeholders})
            """,
            author_names
        ).fetchall()

        conn.close()

        authors = []
        for row in rows:
            authors.append(
                {
                    "id": row[0],
                    "name": row[1],
                    "biography": row[2],
                    "full_name": row[3],
                    "date_of_birth": row[4],
                    "additional_info": row[5],
                    "items_count": row[6],
                }
            )

        by_name = {
            author["name"]: author
            for author in authors
        }

        return [
            by_name[name]
            for name in author_names
            if name in by_name
        ]


    def get_author_names_for_books(
        self,
        book_ids: list[str]
    ) -> list[str]:
        names = []

        for book_id in book_ids:
            names.extend(
                self.get_book_authors(
                    book_id
                )
            )

        return list(
            dict.fromkeys(
                names
            )
        )


    def filter_author_names(
        self,
        query: str,
        author_names: list[str]
    ) -> list[str]:
        direct_matches = FuzzyMatcher.alias_matches(
            query,
            author_names,
        )
        if direct_matches:
            return direct_matches

        tokens = [
            token
            for token in re.findall(
                r"[\w']+",
                FuzzyMatcher.normalize(query),
            )
            if len(token) >= 4
        ]
        scored = []
        for index, name in enumerate(author_names):
            score = sum(
                bool(
                    FuzzyMatcher.alias_matches(
                        token,
                        [name],
                        limit=1,
                    )
                )
                for token in tokens
            )
            if score:
                scored.append(
                    (
                        score,
                        index,
                        name,
                    )
                )

        if not scored:
            return []

        best_score = max(
            score
            for score, _, _ in scored
        )
        return [
            name
            for score, _, name in scored
            if score == best_score
        ]


    # TODO: do we need this function since search_book_ids() should cover the same logic?
    # TODO: if yes, modify WHERE statement since LOWER is not working
    def get_book_id_by_name(
        self,
        book_name: str
    ) -> str | None:

        conn = sqlite3.connect(
            self.db_path
        )

        row = conn.execute(
            """
            SELECT id

            FROM books

            WHERE name = ?
                OR name = ? COLLATE NOCASE

            LIMIT 1
            """,
            (
                book_name,
                book_name,
            )
        ).fetchone()

        conn.close()

        if row:
            return row[0]

        return None
