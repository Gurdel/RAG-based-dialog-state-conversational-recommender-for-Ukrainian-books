from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def isolated_chroma_copy(
    source_path: str
) -> tuple[TemporaryDirectory, str]:
    temporary_directory = TemporaryDirectory(
        prefix="rag-evaluation-chroma-"
    )
    target_path = (
        Path(temporary_directory.name)
        / "books"
    )
    shutil.copytree(
        source_path,
        target_path,
    )
    return (
        temporary_directory,
        str(target_path),
    )


class InMemoryUsersRepository:

    def __init__(self):
        self.users = set()
        self.ratings = {}
        self.interactions = []

    def ensure_user(
        self,
        user_id: int
    ):
        self.users.add(
            user_id
        )

    def get_user_ratings(
        self,
        user_id: int
    ):
        return [
            {
                "book_id": book_id,
                "rating": rating,
            }
            for book_id, rating in (
                self.ratings
                .get(
                    user_id,
                    {}
                )
                .items()
            )
        ]

    def save_rating(
        self,
        user_id: int,
        book_id: str,
        rating: int
    ):
        self.ensure_user(
            user_id
        )
        self.ratings.setdefault(
            user_id,
            {}
        )[book_id] = rating

    def add_interaction(
        self,
        user_id: int,
        book_id: str,
        interaction_type: str
    ):
        self.ensure_user(
            user_id
        )
        self.interactions.append(
            {
                "user_id": user_id,
                "book_id": book_id,
                "interaction_type": interaction_type,
            }
        )

    def get_interaction_book_ids(
        self,
        user_id: int,
        interaction_type: str | None = None,
        limit: int | None = None,
    ) -> list[str]:
        book_ids = [
            interaction["book_id"]
            for interaction in reversed(
                self.interactions
            )
            if interaction["user_id"] == user_id
            and (
                interaction_type is None
                or interaction["interaction_type"]
                == interaction_type
            )
        ]
        return (
            book_ids[:limit]
            if limit is not None
            else book_ids
        )

    def add_interactions(
        self,
        user_id: int,
        book_ids: list[str],
        interaction_type: str,
    ) -> None:
        for book_id in book_ids:
            self.add_interaction(
                user_id,
                book_id,
                interaction_type,
            )

    def reset_user(
        self,
        user_id: int
    ):
        self.users.discard(
            user_id
        )
        self.ratings.pop(
            user_id,
            None,
        )
        self.interactions = [
            interaction
            for interaction in self.interactions
            if interaction["user_id"] != user_id
        ]
