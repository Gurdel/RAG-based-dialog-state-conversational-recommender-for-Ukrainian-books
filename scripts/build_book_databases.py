#!/usr/bin/env python3
"""Build the SQLite catalog and Chroma book index from the public CSV.

The default output paths match ``RAG/env_example.txt``::

    python scripts/build_book_databases.py

Use ``--skip-chroma`` when only the relational database is needed. Existing
outputs are never replaced unless ``--force`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPOSITORY_ROOT / "data" / "books_public_denormalized.csv"
DEFAULT_SQLITE = REPOSITORY_ROOT / "data" / "gold" / "sqlite" / "books_v3.db"
DEFAULT_CHROMA = REPOSITORY_ROOT / "data" / "gold" / "chroma" / "books"

REQUIRED_COLUMNS = {
    "id",
    "name",
    "description",
    "isbn",
    "language",
    "type",
    "year",
    "pages",
    "format",
    "images",
    "paper_type",
    "binding_type",
    "weight",
    "circulation",
    "publisher_id",
    "publisher_name",
    "period_id",
    "period_name",
    "series_id",
    "series_name",
    "author_ids",
    "author_names",
    "author_full_names",
    "author_birth_dates",
    "category_ids",
    "category_names",
}

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE publishers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE periods (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE series (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE authors (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    biography TEXT,
    full_name TEXT,
    date_of_birth TEXT,
    additional_info TEXT,
    items_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE categories (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE books (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    code TEXT,
    isbn TEXT,
    language TEXT,
    type TEXT,
    year INTEGER,
    pages INTEGER,
    format TEXT,
    images TEXT,
    paper_type TEXT,
    binding_type TEXT,
    weight REAL,
    circulation TEXT,
    publisher_id TEXT REFERENCES publishers(id),
    period_id TEXT REFERENCES periods(id),
    series_id TEXT REFERENCES series(id)
);

CREATE TABLE book_authors (
    book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    author_id TEXT NOT NULL REFERENCES authors(id),
    PRIMARY KEY (book_id, author_id)
);

CREATE TABLE book_categories (
    book_id TEXT NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    category_id TEXT NOT NULL REFERENCES categories(id),
    PRIMARY KEY (book_id, category_id)
);

CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE,
    display_name TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE user_ratings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    book_id TEXT NOT NULL REFERENCES books(id),
    rating INTEGER NOT NULL CHECK (rating >= -2 AND rating <= 2),
    UNIQUE (user_id, book_id)
);

CREATE TABLE user_interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    book_id TEXT NOT NULL REFERENCES books(id),
    interaction_type TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_books_name ON books(name);
CREATE INDEX idx_books_publisher_id ON books(publisher_id);
CREATE INDEX idx_books_period_id ON books(period_id);
CREATE INDEX idx_books_series_id ON books(series_id);
CREATE INDEX idx_books_year ON books(year);
CREATE INDEX idx_books_pages ON books(pages);
CREATE INDEX idx_authors_name ON authors(name);
CREATE INDEX idx_categories_name ON categories(name);
CREATE INDEX idx_book_authors_author_id ON book_authors(author_id);
CREATE INDEX idx_book_categories_category_id ON book_categories(category_id);
CREATE INDEX idx_user_interactions_user_type_id
    ON user_interactions(user_id, interaction_type, id DESC);
"""


@dataclass
class Entity:
    id: str
    name: str
    full_name: str | None = None
    date_of_birth: str | None = None


@dataclass
class EntityIndex:
    kind: str
    entities: dict[str, Entity] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    conflicts: int = 0

    @staticmethod
    def _name_key(value: str) -> str:
        return " ".join(value.casefold().split())

    def add(
        self,
        entity_id: str | None,
        name: str | None,
        *,
        full_name: str | None = None,
        date_of_birth: str | None = None,
    ) -> str | None:
        clean_name = clean_text(name)
        if not clean_name or looks_like_id(clean_name):
            return None

        name_key = self._name_key(clean_name)
        clean_id = clean_identifier(entity_id)
        known_id = self.names.get(name_key)
        if clean_id is None:
            if known_id is not None:
                known = self.entities[known_id]
                if not known.full_name:
                    known.full_name = clean_text(full_name)
                if not known.date_of_birth:
                    known.date_of_birth = clean_text(date_of_birth)
                return known.id
            digest = hashlib.sha256(clean_name.encode("utf-8")).hexdigest()[:16]
            clean_id = f"name:{digest}"
        elif known_id and known_id.startswith("name:") and known_id != clean_id:
            synthetic = self.entities.pop(known_id)
            self.names[name_key] = clean_id
            full_name = clean_text(full_name) or synthetic.full_name
            date_of_birth = clean_text(date_of_birth) or synthetic.date_of_birth

        existing = self.entities.get(clean_id)
        if existing is not None:
            if self._name_key(existing.name) != self._name_key(clean_name):
                return existing.id
            if not existing.full_name:
                existing.full_name = clean_text(full_name)
            if not existing.date_of_birth:
                existing.date_of_birth = clean_text(date_of_birth)
            return existing.id

        entity = Entity(
            id=clean_id,
            name=clean_name,
            full_name=clean_text(full_name),
            date_of_birth=clean_text(date_of_birth),
        )
        self.entities[clean_id] = entity
        self.names.setdefault(name_key, clean_id)
        return clean_id

    def id_for(self, identifier: str | None, name: str | None) -> str | None:
        clean_id = clean_identifier(identifier)
        if clean_id in self.entities:
            return clean_id
        clean_name = clean_text(name)
        if clean_name:
            return self.names.get(self._name_key(clean_name))
        return None


@dataclass
class Catalog:
    rows: list[dict[str, str | None]]
    publishers: EntityIndex
    periods: EntityIndex
    series: EntityIndex
    authors: EntityIndex
    categories: EntityIndex
    warnings: Counter[str]


def clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(value.strip().split())
    return cleaned or None


def split_values(value: str | None) -> list[str]:
    if value is None:
        return []
    return [part.strip() for part in value.split(";")]


def looks_like_id(value: str | None) -> bool:
    if not value:
        return False
    parts = [part.strip() for part in value.split(";") if part.strip()]
    return bool(parts) and all(part.isdigit() for part in parts)


def clean_identifier(value: str | None) -> str | None:
    cleaned = clean_text(value)
    return cleaned if cleaned and cleaned.isdigit() else None


def optional_number(value: str | None, *, integer: bool) -> int | float | None:
    cleaned = clean_text(value)
    if cleaned is None:
        return None
    try:
        number = float(cleaned.replace(" ", ""))
    except ValueError:
        return None
    if integer:
        return int(number) if number.is_integer() else None
    return number


def read_csv(path: Path) -> list[dict[str, str | None]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
        rows = list(reader)

    if not rows:
        raise ValueError("CSV contains no book rows")
    ids = [clean_text(row.get("id")) for row in rows]
    if any(book_id is None for book_id in ids):
        raise ValueError("Every CSV row must have a book id")
    duplicate_ids = [item for item, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise ValueError(f"CSV contains duplicate book ids: {duplicate_ids[:5]}")
    return rows


def aligned(values: Sequence[str], index: int) -> str | None:
    if index >= len(values):
        return None
    return clean_text(values[index])


def collect_scalar(
    rows: Iterable[dict[str, str | None]],
    index: EntityIndex,
    id_field: str,
    name_field: str,
) -> None:
    votes: dict[str, Counter[str]] = {}
    for row in rows:
        identifier = clean_identifier(row.get(id_field))
        name = clean_text(row.get(name_field))
        if identifier and name and not looks_like_id(name):
            votes.setdefault(identifier, Counter())[name] += 1
    for identifier, candidates in votes.items():
        name = sorted(candidates.items(), key=lambda item: (-item[1], item[0].casefold()))[0][0]
        index.add(identifier, name)
        index.conflicts += max(0, len(candidates) - 1)
    for row in rows:
        name = clean_text(row.get(name_field))
        if name and not looks_like_id(name):
            index.add(None, name)


def collect_many(
    rows: Iterable[dict[str, str | None]],
    index: EntityIndex,
    id_field: str,
    name_field: str,
    *,
    full_name_field: str | None = None,
    birth_field: str | None = None,
) -> None:
    votes: dict[str, Counter[str]] = {}
    for row in rows:
        identifiers = split_values(row.get(id_field))
        names = split_values(row.get(name_field))
        for position in range(max(len(identifiers), len(names))):
            identifier = aligned(identifiers, position)
            name = aligned(names, position)
            if identifier and identifier.isdigit() and name and not looks_like_id(name):
                votes.setdefault(identifier, Counter())[name] += 1

    for identifier, candidates in votes.items():
        name = sorted(candidates.items(), key=lambda item: (-item[1], item[0].casefold()))[0][0]
        index.add(identifier, name)
        index.conflicts += max(0, len(candidates) - 1)

    # Preserve names that only occur in malformed/name-only rows. When a
    # canonical numeric id for that name was learned above, add() reuses it.
    for row in rows:
        for value in (*split_values(row.get(id_field)), *split_values(row.get(name_field))):
            if value and not value.isdigit():
                index.add(None, value)

    # Author enrichment is reliable only for single-author rows. Multi-author
    # full-name/date arrays are not guaranteed to share the id ordering.
    if full_name_field or birth_field:
        for row in rows:
            resolved_ids = [
                identifier
                for identifier in split_values(row.get(id_field))
                if identifier in index.entities
            ]
            full_names = [value for value in split_values(row.get(full_name_field)) if value] if full_name_field else []
            births = [value for value in split_values(row.get(birth_field)) if value] if birth_field else []
            if len(resolved_ids) != 1:
                continue
            entity = index.entities[resolved_ids[0]]
            index.add(
                entity.id,
                entity.name,
                full_name=full_names[0] if len(full_names) == 1 else None,
                date_of_birth=births[0] if len(births) == 1 else None,
            )


def make_catalog(rows: list[dict[str, str | None]]) -> Catalog:
    catalog = Catalog(
        rows=rows,
        publishers=EntityIndex("publisher"),
        periods=EntityIndex("period"),
        series=EntityIndex("series"),
        authors=EntityIndex("author"),
        categories=EntityIndex("category"),
        warnings=Counter(),
    )
    collect_scalar(rows, catalog.publishers, "publisher_id", "publisher_name")
    collect_scalar(rows, catalog.periods, "period_id", "period_name")
    collect_scalar(rows, catalog.series, "series_id", "series_name")
    collect_many(
        rows,
        catalog.authors,
        "author_ids",
        "author_names",
        full_name_field="author_full_names",
        birth_field="author_birth_dates",
    )
    collect_many(rows, catalog.categories, "category_ids", "category_names")

    return catalog


def resolve_scalar(
    row: dict[str, str | None],
    index: EntityIndex,
    id_field: str,
    name_field: str,
    warnings: Counter[str],
) -> str | None:
    result = index.id_for(row.get(id_field), row.get(name_field))
    if result is None and (clean_text(row.get(id_field)) or clean_text(row.get(name_field))):
        warnings[f"unresolved_{index.kind}"] += 1
    return result


def resolve_many(
    row: dict[str, str | None],
    index: EntityIndex,
    id_field: str,
    name_field: str,
    warnings: Counter[str],
) -> list[str]:
    identifiers = split_values(row.get(id_field))
    names = split_values(row.get(name_field))
    resolved: list[str] = []
    for identifier in identifiers:
        entity_id = index.id_for(identifier, None)
        if entity_id and entity_id not in resolved:
            resolved.append(entity_id)
    if not resolved:
        # Recover name-only rows and textual values shifted into the id column.
        # When numeric ids are present they remain authoritative: the parallel
        # name list is not consistently ordered in this CSV export.
        for value in (*identifiers, *names):
            if value and not value.isdigit():
                entity_id = index.id_for(None, value)
                if entity_id and entity_id not in resolved:
                    resolved.append(entity_id)

    if not resolved and any(value for value in (*identifiers, *names)):
        warnings[f"unresolved_{index.kind}"] += 1
    return resolved


def entity_rows(index: EntityIndex) -> Iterator[tuple[str, str]]:
    for entity in index.entities.values():
        yield entity.id, entity.name


def create_sqlite(catalog: Catalog, output: Path) -> dict[str, int]:
    connection = sqlite3.connect(output)
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        connection.executescript(SCHEMA)
        connection.executemany(
            "INSERT INTO publishers (id, name) VALUES (?, ?)",
            entity_rows(catalog.publishers),
        )
        connection.executemany(
            "INSERT INTO periods (id, name) VALUES (?, ?)",
            entity_rows(catalog.periods),
        )
        connection.executemany(
            "INSERT INTO series (id, name) VALUES (?, ?)",
            entity_rows(catalog.series),
        )
        connection.executemany(
            "INSERT INTO categories (id, name) VALUES (?, ?)",
            entity_rows(catalog.categories),
        )
        connection.executemany(
            """
            INSERT INTO authors (
                id, name, biography, full_name, date_of_birth,
                additional_info, items_count
            ) VALUES (?, ?, NULL, ?, ?, NULL, 0)
            """,
            (
                (entity.id, entity.name, entity.full_name, entity.date_of_birth)
                for entity in catalog.authors.entities.values()
            ),
        )

        book_authors: list[tuple[str, str]] = []
        book_categories: list[tuple[str, str]] = []
        for row in catalog.rows:
            book_id = clean_text(row.get("id"))
            name = clean_text(row.get("name"))
            if book_id is None or name is None:
                raise ValueError("Every book must have a non-empty id and name")

            publisher_id = resolve_scalar(
                row, catalog.publishers, "publisher_id", "publisher_name", catalog.warnings
            )
            period_id = resolve_scalar(
                row, catalog.periods, "period_id", "period_name", catalog.warnings
            )
            series_id = resolve_scalar(
                row, catalog.series, "series_id", "series_name", catalog.warnings
            )
            connection.execute(
                """
                INSERT INTO books (
                    id, name, description, code, isbn, language, type, year,
                    pages, format, images, paper_type, binding_type, weight,
                    circulation, publisher_id, period_id, series_id
                ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    book_id,
                    name,
                    clean_text(row.get("description")),
                    clean_text(row.get("isbn")),
                    clean_text(row.get("language")),
                    clean_text(row.get("type")),
                    optional_number(row.get("year"), integer=True),
                    optional_number(row.get("pages"), integer=True),
                    clean_text(row.get("format")),
                    clean_text(row.get("images")),
                    clean_text(row.get("paper_type")),
                    clean_text(row.get("binding_type")),
                    optional_number(row.get("weight"), integer=False),
                    clean_text(row.get("circulation")),
                    publisher_id,
                    period_id,
                    series_id,
                ),
            )
            book_authors.extend(
                (book_id, author_id)
                for author_id in resolve_many(
                    row,
                    catalog.authors,
                    "author_ids",
                    "author_names",
                    catalog.warnings,
                )
            )
            book_categories.extend(
                (book_id, category_id)
                for category_id in resolve_many(
                    row,
                    catalog.categories,
                    "category_ids",
                    "category_names",
                    catalog.warnings,
                )
            )

        connection.executemany(
            "INSERT OR IGNORE INTO book_authors (book_id, author_id) VALUES (?, ?)",
            book_authors,
        )
        connection.executemany(
            "INSERT OR IGNORE INTO book_categories (book_id, category_id) VALUES (?, ?)",
            book_categories,
        )
        connection.execute(
            """
            UPDATE authors
            SET items_count = (
                SELECT COUNT(*) FROM book_authors WHERE author_id = authors.id
            )
            """
        )
        connection.execute("ANALYZE")
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        if foreign_key_errors:
            raise RuntimeError(f"SQLite foreign-key validation failed: {foreign_key_errors[:5]}")
        connection.commit()

        counts = {}
        for table in (
            "books",
            "authors",
            "categories",
            "publishers",
            "periods",
            "series",
            "book_authors",
            "book_categories",
        ):
            counts[table] = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return counts
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def batched(values: Sequence[dict], size: int) -> Iterator[Sequence[dict]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def chroma_documents(sqlite_path: Path, max_description_chars: int) -> list[dict]:
    connection = sqlite3.connect(sqlite_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT
                b.id,
                b.name,
                b.description,
                b.language,
                b.type,
                b.year,
                GROUP_CONCAT(DISTINCT a.name) AS authors,
                GROUP_CONCAT(DISTINCT c.name) AS categories
            FROM books b
            LEFT JOIN book_authors ba ON ba.book_id = b.id
            LEFT JOIN authors a ON a.id = ba.author_id
            LEFT JOIN book_categories bc ON bc.book_id = b.id
            LEFT JOIN categories c ON c.id = bc.category_id
            GROUP BY b.id
            ORDER BY CAST(b.id AS INTEGER), b.id
            """
        ).fetchall()
    finally:
        connection.close()

    documents = []
    for row in rows:
        parts = [f"Назва: {row['name']}"]
        if row["authors"]:
            parts.append(f"Автори: {row['authors']}")
        if row["categories"]:
            parts.append(f"Категорії: {row['categories']}")
        if row["description"]:
            parts.append(f"Опис: {row['description'][:max_description_chars]}")
        metadata = {
            key: value
            for key, value in {
                "name": row["name"],
                "language": row["language"],
                "type": row["type"],
                "year": row["year"],
            }.items()
            if value is not None and value != ""
        }
        documents.append(
            {"id": str(row["id"]), "document": "\n".join(parts), "metadata": metadata}
        )
    return documents


def create_chroma(
    sqlite_path: Path,
    output: Path,
    *,
    batch_size: int,
    max_description_chars: int,
) -> int:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "chromadb is not installed; install requirements.txt or use --skip-chroma"
        ) from exc

    client = chromadb.PersistentClient(path=str(output))
    collection = client.create_collection(
        "books",
        metadata={"hnsw:space": "cosine", "source": "books_public_denormalized.csv"},
    )
    documents = chroma_documents(sqlite_path, max_description_chars)
    total_batches = (len(documents) + batch_size - 1) // batch_size
    for batch_number, batch in enumerate(batched(documents, batch_size), start=1):
        collection.add(
            ids=[item["id"] for item in batch],
            documents=[item["document"] for item in batch],
            metadatas=[item["metadata"] for item in batch],
        )
        print(
            f"[chroma] batch {batch_number}/{total_batches}: "
            f"{min(batch_number * batch_size, len(documents))}/{len(documents)}",
            flush=True,
        )
    count = collection.count()
    if count != len(documents):
        raise RuntimeError(f"Chroma validation failed: expected {len(documents)}, got {count}")
    return count


def validate_output_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    forbidden = {Path(resolved.anchor), Path.home().resolve(), REPOSITORY_ROOT.resolve()}
    if resolved in forbidden:
        raise ValueError(f"Refusing to use unsafe output path: {resolved}")
    return resolved


def temporary_sibling(target: Path) -> Path:
    return target.parent / f".{target.name}.build-{uuid.uuid4().hex}"


def prepare_target(target: Path, force: bool) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to replace symbolic link: {target}")
    if target.exists() and not force:
        raise FileExistsError(f"Output already exists: {target}. Pass --force to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)


def install_file(staged: Path, target: Path) -> None:
    os.replace(staged, target)


def install_directory(staged: Path, target: Path) -> None:
    backup = target.parent / f".{target.name}.backup-{uuid.uuid4().hex}"
    if target.exists():
        target.rename(backup)
    try:
        staged.rename(target)
    except Exception:
        if backup.exists():
            backup.rename(target)
        raise
    if backup.exists():
        if backup.is_dir():
            shutil.rmtree(backup)
        else:
            backup.unlink()


def build(args: argparse.Namespace) -> dict:
    csv_path = args.csv.expanduser().resolve()
    sqlite_path = validate_output_path(args.sqlite)
    chroma_path = validate_output_path(args.chroma)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if csv_path == sqlite_path:
        raise ValueError("CSV and SQLite output paths must differ")

    prepare_target(sqlite_path, args.force)
    if not args.skip_chroma:
        prepare_target(chroma_path, args.force)

    rows = read_csv(csv_path)
    catalog = make_catalog(rows)
    sqlite_staged = temporary_sibling(sqlite_path)
    chroma_staged = temporary_sibling(chroma_path)
    result: dict = {"source_rows": len(rows)}

    try:
        print(f"[sqlite] building {sqlite_path}", flush=True)
        result["sqlite"] = create_sqlite(catalog, sqlite_staged)
        install_file(sqlite_staged, sqlite_path)
        print(f"[sqlite] ready: {sqlite_path}", flush=True)

        if not args.skip_chroma:
            print(f"[chroma] building {chroma_path}", flush=True)
            result["chroma_books"] = create_chroma(
                sqlite_path,
                chroma_staged,
                batch_size=args.batch_size,
                max_description_chars=args.max_description_chars,
            )
            install_directory(chroma_staged, chroma_path)
            print(f"[chroma] ready: {chroma_path}", flush=True)
    finally:
        if sqlite_staged.exists():
            sqlite_staged.unlink()
        if chroma_staged.exists():
            shutil.rmtree(chroma_staged)

    result["warnings"] = dict(sorted(catalog.warnings.items()))
    result["entity_name_conflicts"] = {
        index.kind: index.conflicts
        for index in (
            catalog.publishers,
            catalog.periods,
            catalog.series,
            catalog.authors,
            catalog.categories,
        )
        if index.conflicts
    }
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    parser.add_argument("--chroma", type=Path, default=DEFAULT_CHROMA)
    parser.add_argument(
        "--skip-chroma",
        action="store_true",
        help="Build only SQLite; this does not download an embedding model.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing output databases after a successful staged build.",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--max-description-chars", type=int, default=6000)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_description_chars < 0:
        parser.error("--max-description-chars cannot be negative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    try:
        result = build(parse_args(argv))
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
