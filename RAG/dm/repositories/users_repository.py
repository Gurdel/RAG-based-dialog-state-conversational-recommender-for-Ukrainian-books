import sqlite3


class UsersRepository:

    def __init__(
        self,
        db_path: str
    ):

        self.db_path = db_path

        self._backfill_users_from_activity()
        self._ensure_indexes()

    def _connect(self):
        conn = sqlite3.connect(
            self.db_path
        )
        conn.execute(
            "PRAGMA foreign_keys = ON"
        )
        return conn

    @staticmethod
    def _ensure_user(
        conn,
        user_id: int
    ):
        conn.execute(
            """
            INSERT INTO users (id)
            VALUES (?)
            ON CONFLICT(id) DO NOTHING
            """,
            (user_id,)
        )

    def _backfill_users_from_activity(self):
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO users (id)
                SELECT DISTINCT user_id
                FROM user_ratings
                WHERE true
                ON CONFLICT(id) DO NOTHING
                """
            )
            conn.execute(
                """
                INSERT INTO users (id)
                SELECT DISTINCT user_id
                FROM user_interactions
                WHERE true
                ON CONFLICT(id) DO NOTHING
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _ensure_indexes(self):
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    idx_user_interactions_user_type_id
                ON user_interactions (
                    user_id,
                    interaction_type,
                    id DESC
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def ensure_user(
        self,
        user_id: int
    ):
        conn = self._connect()
        try:
            self._ensure_user(
                conn,
                user_id
            )
            conn.commit()
        finally:
            conn.close()

    def get_user_ratings(
        self,
        user_id: int
    ):

        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT
                    book_id,
                    rating
                FROM user_ratings
                WHERE user_id = ?
                """,
                (user_id,)
            ).fetchall()
        finally:
            conn.close()

        return [
            {
                "book_id": row[0],
                "rating": row[1]
            }
            for row in rows
        ]

    def save_rating(
        self,
        user_id: int,
        book_id: str,
        rating: int
    ):

        conn = self._connect()
        try:
            self._ensure_user(
                conn,
                user_id
            )
            conn.execute(
                """
                INSERT INTO user_ratings
                (
                    user_id,
                    book_id,
                    rating
                )
                VALUES (?, ?, ?)

                ON CONFLICT(
                    user_id,
                    book_id
                )
                DO UPDATE SET

                rating=excluded.rating
                """,
                (
                    user_id,
                    book_id,
                    rating
                )
            )
            conn.commit()
        finally:
            conn.close()

    def add_interaction(
        self,
        user_id: int,
        book_id: str,
        interaction_type: str
    ):

        conn = self._connect()
        try:
            self._ensure_user(
                conn,
                user_id
            )
            conn.execute(
                """
                INSERT INTO user_interactions
                (
                    user_id,
                    book_id,
                    interaction_type
                )
                VALUES (?, ?, ?)
                """,
                (
                    user_id,
                    book_id,
                    interaction_type
                )
            )
            conn.commit()
        finally:
            conn.close()

    def get_interaction_book_ids(
        self,
        user_id: int,
        interaction_type: str | None = None,
        limit: int | None = None,
    ) -> list[str]:
        where = ["user_id = ?"]
        params: list = [user_id]
        if interaction_type:
            where.append(
                "interaction_type = ?"
            )
            params.append(interaction_type)

        query = f"""
            SELECT book_id
            FROM user_interactions
            WHERE {' AND '.join(where)}
            ORDER BY id DESC
        """
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        conn = self._connect()
        try:
            rows = conn.execute(
                query,
                params,
            ).fetchall()
        finally:
            conn.close()

        return [
            row[0]
            for row in rows
        ]

    def add_interactions(
        self,
        user_id: int,
        book_ids: list[str],
        interaction_type: str,
    ) -> None:
        if not book_ids:
            return

        conn = self._connect()
        try:
            self._ensure_user(
                conn,
                user_id,
            )
            conn.executemany(
                """
                INSERT INTO user_interactions
                (
                    user_id,
                    book_id,
                    interaction_type
                )
                VALUES (?, ?, ?)
                """,
                [
                    (
                        user_id,
                        book_id,
                        interaction_type,
                    )
                    for book_id in book_ids
                ],
            )
            conn.commit()
        finally:
            conn.close()
