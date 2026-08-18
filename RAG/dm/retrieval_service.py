from RAG.dm.schemas import (
    RetrievalResult,
)

from RAG.dm.repositories.books_repository import (
    BooksRepository,
)

from RAG.dm.repositories.chroma_repository import (
    ChromaRepository,
)

from RAG.dm.ranking_service import (
    RankingService,
)

from RAG.dm.clarification_service import (
    ClarificationService,
)

from RAG.nlu.schemas import ParsedUtterance
from RAG.debug import debug_event


class RetrievalService:

    MAX_SQL_RESULTS = 100

    DEFAULT_RECOMMENDATION_COUNT = 5

    MIN_CANDIDATE_POOL_SIZE = 25

    CANDIDATE_POOL_MULTIPLIER = 5

    def __init__(
        self,
        books_repository: BooksRepository,
        chroma_repository: ChromaRepository,
        ranking_service: RankingService,
        clarification_service: ClarificationService,
        users_repository=None,
    ):

        self.books_repository = (
            books_repository
        )

        self.chroma_repository = (
            chroma_repository
        )

        self.ranking_service = (
            ranking_service
        )

        self.clarification_service = (
            clarification_service
        )

        self.users_repository = (
            users_repository
        )

    def recommend(
        self,
        user_id: int,
        parsed: ParsedUtterance
    ) -> RetrievalResult:

        has_constraints = any([
            parsed.structured_constraints.authors,
            parsed.structured_constraints.categories,
            parsed.structured_constraints.series,
            parsed.structured_constraints.publishers,
            parsed.structured_constraints.languages,
            parsed.structured_constraints.periods,
            parsed.structured_constraints.types,
            parsed.structured_constraints.year_from,
            parsed.structured_constraints.year_to,
            parsed.structured_constraints.pages_min,
            parsed.structured_constraints.pages_max
        ])

        semantic_text = self._semantic_text(
            parsed
        )

        has_semantic = bool(
            semantic_text
        )

        # -------------------------
        # similar book
        # -------------------------

        if (
            parsed.intent == "similar_book"
            and
            parsed.books
        ):

            debug_event(
                "dm",
                "retrieval route → similar book",
            )

            return self._recommend_similar_books(
                user_id,
                parsed,
                self._requested_count(
                    parsed
                )
            )

        # -------------------------
        # similar author
        # -------------------------

        if (
            parsed.intent == "similar_book"
            and
            parsed.structured_constraints.authors
        ):

            debug_event(
                "dm",
                "retrieval route → similar author",
            )

            return self._recommend_similar_author(
                user_id,
                parsed
            )

        # -------------------------
        # hybrid
        # -------------------------

        if (
            has_constraints
            and
            has_semantic
        ):

            debug_event(
                "dm",
                "retrieval route → hybrid SQL + Chroma",
            )

            return self._hybrid_search(
                user_id,
                parsed
            )

        # -------------------------
        # sql
        # -------------------------

        if has_constraints:

            debug_event(
                "dm",
                "retrieval route → SQL",
            )

            return self._sql_search(
                user_id,
                parsed
            )

        # -------------------------
        # semantic
        # -------------------------

        if has_semantic:

            debug_event(
                "dm",
                "retrieval route → Chroma semantic",
            )

            return self._semantic_search(
                user_id,
                parsed,
                self._requested_count(
                    parsed
                )
            )

        # -------------------------
        # profile
        # -------------------------

        debug_event(
            "dm",
            "retrieval route → user profile",
        )
        return self._profile_recommendation(
            user_id,
            self._requested_count(
                parsed
            )
        )

    def _sql_search(
        self,
        user_id,
        parsed
    ):
        limit = self._requested_count(
            parsed
        )

        book_ids = (
            self.books_repository
            .search_book_ids(
                parsed.structured_constraints
            )
        )

        if not book_ids:
            return (
                self.clarification_service
                .no_results()
            )

        if len(book_ids) > limit:
            return self._rank_by_profile(
                user_id,
                book_ids,
                limit,
                reason="too_many_structured_constraints",
                retrieval_type="hybrid",
            )

        selected, total_found = self._novelty_first(
            user_id,
            book_ids,
            limit,
        )

        return RetrievalResult(
            book_ids=selected,
            retrieval_type="sql",
            reason="structured_constraints",
            total_found=total_found,
            requested_count=limit,
            too_many_results=(
                total_found > limit
            ),
        )
    

    def _semantic_search(
        self,
        user_id,
        parsed,
        limit
    ):
        semantic_text = self._semantic_text(
            parsed
        )

        results = (
            self.chroma_repository
            .semantic_search(
                semantic_text,
                top_k=self._candidate_pool_size(
                    limit
                )
            )
        )

        selected, total_found = self._novelty_first(
            user_id,
            [
                r["id"]
                for r in results
            ],
            limit,
        )

        return RetrievalResult(
            book_ids=selected,
            retrieval_type="semantic",
            reason="semantic_query",
            total_found=total_found,
            requested_count=limit,
        )


    def _hybrid_search(
        self,
        user_id,
        parsed
    ):
        semantic_text = self._semantic_text(
            parsed
        )
        limit = self._requested_count(
            parsed
        )

        sql_book_ids = (
            self.books_repository
            .search_book_ids(
                parsed.structured_constraints
            )
        )

        if not sql_book_ids:
            # return RetrievalResult(
            #     book_ids=[],
            #     retrieval_type="hybrid",
            #     reason="no_books_found"
            # )
            return (
                self.clarification_service
                .no_results()
            )

        semantic_results = (
            self.chroma_repository
            .semantic_search(
                semantic_text,
                candidate_book_ids=sql_book_ids,
                top_k=self._candidate_pool_size(
                    limit
                )
            )
        )

        if semantic_results:

            selected, _ = self._novelty_first(
                user_id,
                [
                    item["id"]
                    for item in semantic_results
                ],
                limit,
            )
            unique_sql_count = len(
                self.books_repository
                .deduplicate_book_ids(
                    sql_book_ids
                )
            )

            return RetrievalResult(
                book_ids=selected,
                retrieval_type="hybrid",
                reason=(
                    "too_many_semantic_and_constraints"
                    if unique_sql_count > limit
                    else
                    "semantic_and_constraints"
                ),
                total_found=unique_sql_count,
                requested_count=limit,
                too_many_results=(
                    unique_sql_count > limit
                ),
            )

        return self._rank_by_profile(
            user_id,
            sql_book_ids,
            limit,
            reason=(
                "too_many_structured_constraints"
                if len(sql_book_ids) > limit
                else
                "structured_constraints"
            ),
            retrieval_type="hybrid",
        )


    def _rank_by_profile(
        self,
        user_id,
        candidate_book_ids,
        limit,
        reason="profile_ranking",
        retrieval_type="profile",
    ):

        user_embedding = (
            self.chroma_repository
            .get_user_embedding(
                user_id
            )
        )
        if user_embedding is None:
            selected, total_found = self._novelty_first(
                user_id,
                candidate_book_ids,
                limit,
            )
            return RetrievalResult(
                book_ids=selected,
                retrieval_type=retrieval_type,
                reason=reason,
                total_found=total_found,
                requested_count=limit,
                too_many_results=(
                    total_found > limit
                ),
            )

        embeddings = (
            self.chroma_repository
            .get_book_embeddings(
                candidate_book_ids
            )
        )

        ranked = (
            self.ranking_service
            .rank_books(
                user_embedding,
                embeddings
            )
        )

        selected, total_found = self._novelty_first(
            user_id,
            [
                book_id
                for book_id, _ in ranked
            ],
            limit,
        )

        return RetrievalResult(
            book_ids=selected,
            retrieval_type=retrieval_type,
            reason=reason,
            total_found=total_found,
            requested_count=limit,
            too_many_results=(
                total_found > limit
            ),
        )


    def _profile_recommendation(
        self,
        user_id,
        limit
    ):
        user_embedding = (
            self.chroma_repository
            .get_user_embedding(
                user_id
            )
        )
        if user_embedding is None:
            debug_event(
                "profile",
                "missing user embedding",
            )
            return (
                self.clarification_service
                .profile_cold_start()
            )

        result = (
            # Chroma's collection query is used directly here because this
            # path returns book ids rather than scored repository objects.
            self.chroma_repository
            .books_collection
            .query(
                query_embeddings=[
                    user_embedding
                ],
                n_results=self._candidate_pool_size(
                    limit
                )
            )
        )
        selected, total_found = self._novelty_first(
            user_id,
            result["ids"][0],
            limit,
        )
        debug_event(
            "chroma",
            (
                f"profile query → top_k={limit}, "
                f"results={len(selected)}"
            ),
        )

        return RetrievalResult(
            book_ids=selected,
            retrieval_type="profile",
            reason="user_embedding",
            total_found=total_found,
            requested_count=limit,
        )


    def _recommend_similar_books(
        self,
        user_id,
        parsed,
        limit
    ):

        book_name = (
            parsed.books[0]
        )

        book_id = (
            self.books_repository
            .get_book_id_by_name(
                book_name
            )
        )

        if not book_id:
            # return RetrievalResult(
            #     book_ids=[],
            #     retrieval_type="similar_book",
            #     reason="book_not_found"
            # )
            return (
                self.clarification_service
                .no_results()
            )

        similar_books = (
            self.chroma_repository
            .recommend_similar_book(
                book_id,
                top_k=self._candidate_pool_size(
                    limit
                )
            )
        )

        similar_ids = [
            item["id"]
            for item in similar_books
        ]
        work_keys = (
            self.books_repository
            .get_work_keys(
                [book_id, *similar_ids]
            )
        )
        source_work_key = work_keys.get(
            book_id
        )
        if source_work_key:
            similar_ids = [
                candidate_id
                for candidate_id in similar_ids
                if work_keys.get(candidate_id)
                != source_work_key
            ]

        selected, total_found = self._novelty_first(
            user_id,
            similar_ids,
            limit,
        )

        return RetrievalResult(
            book_ids=selected,
            retrieval_type="similar_book",
            reason=book_name,
            total_found=total_found,
            requested_count=limit,
        )


    def _recommend_similar_author(
        self,
        user_id,
        parsed
    ):
        limit = self._requested_count(
            parsed
        )

        author = (
            parsed.structured_constraints.authors[0]
        )

        constraints = (
            parsed.structured_constraints
        )

        constraints.authors = [
            author
        ]

        ids = (
            self.books_repository
            .search_book_ids(
                constraints
            )
        )

        selected, total_found = self._novelty_first(
            user_id,
            ids,
            limit,
        )

        return RetrievalResult(
            book_ids=selected,
            retrieval_type="author",
            reason=author,
            total_found=total_found,
            requested_count=limit,
            too_many_results=(
                total_found > limit
            ),
        )

    def _candidate_pool_size(
        self,
        limit: int,
    ) -> int:
        return max(
            self.MIN_CANDIDATE_POOL_SIZE,
            limit * self.CANDIDATE_POOL_MULTIPLIER,
        )

    def _novelty_first(
        self,
        user_id: int | None,
        candidate_book_ids: list[str],
        limit: int,
    ) -> tuple[list[str], int]:
        unique_candidates = (
            self.books_repository
            .deduplicate_book_ids(
                candidate_book_ids
            )
        )
        if (
            not unique_candidates
            or self.users_repository is None
            or user_id is None
        ):
            return (
                unique_candidates[:limit],
                len(unique_candidates),
            )

        recommended_ids = (
            self.users_repository
            .get_interaction_book_ids(
                user_id,
                interaction_type="recommend",
            )
        )
        rated_ids = [
            rating["book_id"]
            for rating in self.users_repository.get_user_ratings(
                user_id
            )
        ]
        recommended_work_keys = set(
            self.books_repository
            .get_work_keys(
                recommended_ids
            )
            .values()
        )
        rated_work_keys = set(
            self.books_repository
            .get_work_keys(
                rated_ids
            )
            .values()
        )
        candidate_work_keys = (
            self.books_repository
            .get_work_keys(
                unique_candidates
            )
        )

        unseen = []
        seen = []
        for book_id in unique_candidates:
            work_key = candidate_work_keys.get(
                book_id,
                book_id,
            )
            if work_key in rated_work_keys:
                continue
            target = (
                seen
                if work_key in recommended_work_keys
                else unseen
            )
            target.append(book_id)

        selected = [
            *unseen,
            *seen,
        ][:limit]
        debug_event(
            "dm",
            (
                f"novelty filter → unique={len(unique_candidates)}, "
                f"rated_excluded={len(rated_work_keys)}, "
                f"unseen={len(unseen)}, selected={len(selected)}"
            ),
        )
        return selected, len(unseen) + len(seen)

    def _requested_count(
        self,
        parsed: ParsedUtterance
    ) -> int:
        if parsed.requested_count is None:
            return self.DEFAULT_RECOMMENDATION_COUNT

        return max(
            1,
            min(
                parsed.requested_count,
                20
            )
        )


    def _semantic_text(
        self,
        parsed: ParsedUtterance
    ) -> str:
        return (
            parsed.semantic_query.text
            or ""
        ).strip()
