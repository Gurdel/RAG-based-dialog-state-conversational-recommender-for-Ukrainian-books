import sqlite3


class MetadataLoader:

    def __init__(
        self,
        db_path: str
    ):

        self.db_path = db_path

    def _fetch_list(
        self,
        query: str
    ):

        conn = sqlite3.connect(self.db_path)

        rows = conn.execute(query).fetchall()

        conn.close()

        return sorted([
            r[0]
            for r in rows
            if r[0]
        ])

    def load_authors(self):

        return self._fetch_list(
            """
            SELECT DISTINCT name
            FROM authors
            """
        )

    def load_books(self):

        return self._fetch_list(
            """
            SELECT DISTINCT name
            FROM books
            """
        )

    def load_publishers(self):

        return self._fetch_list(
            """
            SELECT DISTINCT name
            FROM publishers
            """
        )

    def load_series(self):

        return self._fetch_list(
            """
            SELECT DISTINCT name
            FROM series
            """
        )

    def load_categories(self):

        return self._fetch_list(
            """
            SELECT DISTINCT name
            FROM categories
            """
        )


# TODO: delete in case of redudancy compared to the ../metadata_provider.py

    def load_languages(self):

        data = self._fetch_list(
            """
            SELECT DISTINCT language
            FROM books
            WHERE language IS NOT NULL
            """
        )
        res = set()
        for r in data:
            res.update(r.split(' , '))
        return sorted(res)

    def load_periods(self):

        return self._fetch_list(
            """
            SELECT DISTINCT name
            FROM periods
            """
        )

    def get_types(self):

        return self._fetch_list(
            """
            SELECT DISTINCT type
            FROM books
            WHERE type IS NOT NULL
            """
        )

    def load_types(self):
        return self.get_types()
