from RAG.dm.repositories.users_repository import (
    UsersRepository
)

from RAG.dm.user_profile_service import (
    UserProfileService
)
from RAG.debug import debug_event


class InteractionService:

    def __init__(
        self,
        users_repository: UsersRepository,
        profile_service: UserProfileService
    ):

        self.users_repository = (
            users_repository
        )

        self.profile_service = (
            profile_service
        )

    def ensure_user(
        self,
        user_id: int
    ):
        self.users_repository.ensure_user(
            user_id
        )

    def save_rating(
        self,
        user_id: int,
        book_id: str,
        rating: int
    ):

        debug_event(
            "interaction",
            f"save rating → book={book_id}, rating={rating}",
        )

        self.users_repository.save_rating(
            user_id,
            book_id,
            rating
        )

        self.profile_service.rebuild_profile(
            user_id
        )

    def add_interaction(
        self,
        user_id: int,
        book_id: str,
        interaction_type: str
    ):

        debug_event(
            "interaction",
            f"save interaction → book={book_id}, type={interaction_type}",
        )

        self.users_repository.add_interaction(
            user_id,
            book_id,
            interaction_type
        )

    def record_recommendations(
        self,
        user_id: int,
        book_ids: list[str],
    ) -> None:
        if not book_ids:
            return

        debug_event(
            "interaction",
            f"save recommendations → count={len(book_ids)}",
        )
        self.users_repository.add_interactions(
            user_id,
            book_ids,
            "recommend",
        )

    def get_recommended_book_ids(
        self,
        user_id: int,
        limit: int | None = None,
    ) -> list[str]:
        return (
            self.users_repository
            .get_interaction_book_ids(
                user_id,
                interaction_type="recommend",
                limit=limit,
            )
        )
