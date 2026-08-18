import sqlite3


class CandidateRetriever:

    def __init__(self, db_path: str):

        self.db_path = db_path

    def _search(
        self,
        query: str,
        sql: str,
        limit: int = 10,
    ):

        conn = sqlite3.connect(self.db_path)

        rows = conn.execute(
            sql,
            (
                f"%{query.lower()}%",
                limit
            )
        ).fetchall()

        conn.close()

        return [r[0] for r in rows]

    def retrieve_author_candidates(
        self,
        utterance: str,
        limit: int = 10,
    ):

        sql = """
        SELECT DISTINCT name
        FROM authors
        WHERE LOWER(name) LIKE ?
        LIMIT ?
        """

        return self._search(
            utterance.lower(),
            sql,
            limit,
        )

    def retrieve_book_candidates(
        self,
        utterance: str,
        limit: int = 10,
    ):

        sql = """
        SELECT DISTINCT name
        FROM books
        WHERE LOWER(name) LIKE ?
        LIMIT ?
        """

        return self._search(
            utterance.lower(),
            sql,
            limit,
        )

    def retrieve_series_candidates(
        self,
        utterance: str,
        limit: int = 10,
    ):

        sql = """
        SELECT DISTINCT name
        FROM series
        WHERE LOWER(name) LIKE ?
        LIMIT ?
        """

        return self._search(
            utterance.lower(),
            sql,
            limit,
        )

    def retrieve_publishers_candidates(
        self,
        utterance: str,
        limit: int = 10,
    ):

        sql = """
        SELECT DISTINCT name
        FROM publishers
        WHERE LOWER(name) LIKE ?
        LIMIT ?
        """

        return self._search(
            utterance.lower(),
            sql,
            limit,
        )

    def retrieve_category_candidates(
        self,
        utterance: str,
        limit: int = 10,
    ):

        sql = """
        SELECT DISTINCT name
        FROM categories
        WHERE LOWER(name) LIKE ?
        LIMIT ?
        """

        return self._search(
            utterance.lower(),
            sql,
            limit,
        )
