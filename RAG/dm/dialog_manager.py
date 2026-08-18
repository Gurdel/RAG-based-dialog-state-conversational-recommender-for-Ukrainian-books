from rapidfuzz import fuzz

from RAG.dm.schemas import (
    DialogResponse
)

from RAG.dm.utils import (
    merge_constraints,
    merge_semantic_query,
)
from RAG.nlu.retrieval.fuzzy_matcher import FuzzyMatcher
from RAG.nlu.schemas import (
    SemanticQuery,
    StructuredConstraints,
    UnresolvedEntities,
)
from RAG.debug import debug_event


class DialogManager:
    def __init__(
        self,
        retrieval_service,
        interaction_service,
        state_repository
    ):
        self.retrieval_service = (
            retrieval_service
        )

        self.interaction_service = (
            interaction_service
        )

        self.state_repository = (
            state_repository
        )


    def handle(
        self,
        user_id,
        parsed
    ):
        state = (
            self.state_repository
            .get(user_id)
        )

        if (
            state.pending_action in ("author_query", "book_query")
            and parsed.intent == "clarification_answer"
        ):
            parsed.intent = state.pending_action

        if state.pending_action == "relax_constraints":
            field = self._constraint_relaxation_field(
                parsed.raw_utterance,
                state.pending_slots,
            )
            if field:
                self._apply_constraint_relaxation(
                    parsed,
                    state,
                    field,
                )

        if parsed.intent == "greeting":
            return DialogResponse(
                action="message",
                message=(
                    "Привіт! Я допоможу підібрати українські "
                    "книги. Можете написати, що хочеться "
                    "почитати."
                )
            )

        if parsed.intent == "acknowledgement":
            return DialogResponse(
                action="message",
                message=(
                    "Будь ласка! Якщо захочете ще щось почитати, "
                    "я допоможу з новою добіркою."
                ),
                reason="acknowledgement",
            )

        if parsed.intent == "unknown":
            return DialogResponse(
                action="message",
                message=(
                    "Не зовсім зрозумів запит. Спробуйте "
                    "описати жанр, тему, автора або книгу, "
                    "на яку орієнтуватися."
                )
            )

        if parsed.intent == "recommendation_history":
            return self._handle_recommendation_history(
                user_id,
                state,
            )

        if parsed.intent == "explain_recommendation":
            return self._handle_recommendation_explanation(
                state
            )

        if (
            state.pending_action
            in (
                "feedback_like",
                "feedback_dislike",
            )
            and
            parsed.books
        ):
            parsed.intent = state.pending_action

        if (
            state.pending_action == "profile_cold_start"
            and parsed.intent == "feedback_like"
            and parsed.books
        ):
            parsed.intent = "clarification_answer"

        if state.pending_action == "resolve_metadata":
            if parsed.intent in (
                "recommend_book",
                "similar_book",
            ):
                self._clear_pending(
                    state
                )
            else:
                resume_action = (
                    state.pending_resume_action
                    or "recommend_book"
                )
                if resume_action == "profile_cold_start":
                    state.pending_action = "profile_cold_start"
                    state.pending_resume_action = None
                    state.pending_slots = [
                        "books",
                        "categories",
                        "semantic_query.text",
                    ]
                    state.pending_candidates = {}
                if resume_action in (
                    "book_query",
                    "author_query",
                    "similar_book",
                ):
                    parsed.intent = resume_action
                else:
                    parsed.intent = "clarification_answer"

        self._reconcile_contextual_entities(
            parsed,
            state,
        )

        if parsed.intent in (
            "recommend_book",
            "similar_book",
        ) and state.pending_action != "resolve_metadata":
            self._start_new_search(
                state
            )

        if parsed.intent == "book_query":
            return self._handle_book_query(
                parsed,
                state
            )

        if parsed.intent == "author_query":
            return self._handle_author_query(
                parsed,
                state
            )

        cold_start_notice = None
        cold_start_book_ids = self._apply_profile_cold_start_books(
            user_id,
            parsed,
            state,
        )
        if (
            cold_start_book_ids
            and parsed.unresolved_entities.books
        ):
            cold_start_notice = self._partial_cold_start_notice(
                parsed.books,
                parsed.unresolved_entities.books,
            )
            parsed.unresolved_entities.books = []

        if parsed.intent in (
            "recommend_book",
            "similar_book",
            "clarification_answer",
        ):
            unresolved_response = (
                self._unresolved_recommendation_response(
                    parsed,
                    state,
                )
            )
            if unresolved_response:
                if (
                    unresolved_response.action == "recommend"
                    and unresolved_response.recommendation_ids
                ):
                    state.last_recommended_books = (
                        unresolved_response
                        .recommendation_ids
                    )
                    self._set_focus_books(
                        state,
                        unresolved_response
                        .recommendation_ids[:1],
                    )
                    state.recommendation_count += 1
                    self.interaction_service.record_recommendations(
                        user_id,
                        unresolved_response.recommendation_ids,
                    )
                    self._clear_pending(
                        state
                    )
                self.state_repository.save(
                    state
                )
                return unresolved_response

        state.current_constraints = (
            merge_constraints(
                state.current_constraints,
                parsed.structured_constraints
            )
        )
        parsed.structured_constraints = (
            state.current_constraints
        )

        state.current_semantic_query = (
            merge_semantic_query(
                state.current_semantic_query,
                parsed.semantic_query
            )
        )
        parsed.semantic_query = (
            state.current_semantic_query
        )

        # Recommendation request
        if parsed.intent in (
            "recommend_book",
            "similar_book",
            "clarification_answer",
        ):
            result = (
                self.retrieval_service
                .recommend(
                    user_id,
                    parsed
                )
            )
            if result.response_type == "clarification":
                self._set_pending(
                    state,
                    result.pending_action,
                    result.missing_fields,
                )
                self.state_repository.save(
                    state
                )
                return DialogResponse(
                    action="clarification",
                    message=(
                        f"{cold_start_notice} {result.question}"
                        if cold_start_notice
                        else result.question
                    ),
                    pending_action=state.pending_action,
                    pending_slots=state.pending_slots,
                )
            
            if result.response_type == "no_results":
                message = self._no_results_message(
                    parsed,
                    fallback=result.reason,
                )
                active_fields = self._active_constraint_fields(
                    parsed
                )
                self._set_pending(
                    state,
                    "relax_constraints",
                    active_fields,
                )
                self.state_repository.save(
                    state
                )
                return DialogResponse(
                    action="no_results",
                    message=message,
                    reason="no_matching_constraint_combination",
                    pending_action=state.pending_action,
                    pending_slots=state.pending_slots,
                )

            if result.book_ids:
                state.last_recommended_books = (
                    result.book_ids
                )
                self._set_focus_books(
                    state,
                    result.book_ids[:1]
                )
                self.interaction_service.record_recommendations(
                    user_id,
                    result.book_ids,
                )

            state.recommendation_count += 1
            self._clear_pending(
                state
            )

            self.state_repository.save(
                state
            )

            return DialogResponse(
                action="recommend",
                message=cold_start_notice,
                recommendation_ids=result.book_ids,
                retrieval_type=result.retrieval_type,
                reason=result.reason,
                total_found=result.total_found,
                requested_count=result.requested_count,
                too_many_results=result.too_many_results,
            )
    
        # Like book
        if parsed.intent == (
            "feedback_like"
        ):
            book_ids = self._resolve_feedback_book_ids(
                parsed,
                state
            )
            if not book_ids:
                self._set_pending(
                    state,
                    "feedback_like",
                    ["books"],
                )
                self.state_repository.save(
                    state
                )
                return DialogResponse(
                    action="message",
                    message=
                    "Яку саме книгу ви оцінюєте?",
                    pending_action=state.pending_action,
                    pending_slots=state.pending_slots,
                )
            
            for book_id in book_ids:
                self.interaction_service.save_rating(
                    user_id,
                    book_id,
                    2
                )
            state.last_liked_book_ids = book_ids
            self._set_focus_books(
                state,
                book_ids[:1]
            )
            self._clear_pending(
                state
            )
            self.state_repository.save(
                state
            )
            return DialogResponse(
                action="message",
                message="Оцінку збережено.",
                payload={
                    "books": (
                        self.retrieval_service
                        .books_repository
                        .get_books_for_nlg(
                            book_ids
                        )
                    )
                }
            )
        
        # Dislike book
        if parsed.intent == (
            "feedback_dislike"
        ):
            book_ids = self._resolve_feedback_book_ids(
                parsed,
                state
            )
            if not book_ids:
                self._set_pending(
                    state,
                    "feedback_dislike",
                    ["books"],
                )
                self.state_repository.save(
                    state
                )
                return DialogResponse(
                    action="message",
                    message=
                    "Яку саме книгу ви оцінюєте?",
                    pending_action=state.pending_action,
                    pending_slots=state.pending_slots,
                )
            
            for book_id in book_ids:
                self.interaction_service.save_rating(
                    user_id,
                    book_id,
                    -2
                )
            self._set_focus_books(
                state,
                book_ids[:1]
            )
            self._clear_pending(
                state
            )
            self.state_repository.save(
                state
            )
            return DialogResponse(
                action="message",
                message="Оцінку збережено.",
                payload={
                    "books": (
                        self.retrieval_service
                        .books_repository
                        .get_books_for_nlg(
                            book_ids
                        )
                    )
                }
            )

        # Fallback
        return DialogResponse(
            action="message",
            message="Не вдалося обробити запит.",
        )

    def _handle_recommendation_history(
        self,
        user_id: int,
        state,
    ) -> DialogResponse:
        history_ids = (
            self.interaction_service
            .get_recommended_book_ids(
                user_id,
                limit=100,
            )
        )
        history_ids = (
            self.retrieval_service
            .books_repository
            .deduplicate_book_ids(
                history_ids,
                limit=10,
            )
        )
        if not history_ids:
            return DialogResponse(
                action="message",
                message=(
                    "Я ще не рекомендував вам книг. "
                    "Опишіть, що хочете почитати, і я підберу варіанти."
                ),
                reason="empty_recommendation_history",
            )

        state.last_recommended_books = history_ids
        self._set_focus_books(
            state,
            history_ids[:1],
        )
        self.state_repository.save(
            state
        )
        return DialogResponse(
            action="message",
            message=(
                "Ось останні унікальні твори, які я вам рекомендував."
            ),
            reason="recommendation_history",
            payload={
                "books": (
                    self.retrieval_service
                    .books_repository
                    .get_books_for_nlg(
                        history_ids
                    )
                )
            },
        )

    def _handle_recommendation_explanation(
        self,
        state,
    ) -> DialogResponse:
        book_ids = list(state.last_recommended_books)
        if not book_ids:
            return DialogResponse(
                action="message",
                message=(
                    "Я ще не сформував добірку, яку можна пояснити. "
                    "Спочатку попросіть рекомендацію книг."
                ),
                reason="empty_recommendation_explanation",
            )

        books = (
            self.retrieval_service
            .books_repository
            .get_books_for_nlg(book_ids)
        )
        return DialogResponse(
            action="message",
            message=(
                "Поясни, чому ці книги могли потрапити до останньої "
                "добірки, використовуючи лише надані метадані."
            ),
            reason="recommendation_explanation",
            payload={"books": books},
        )

    def _handle_book_query(
        self,
        parsed,
        state
    ) -> DialogResponse:
        if parsed.unresolved_entities.books:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "books",
                parsed.unresolved_entities.books,
            )

        if not parsed.books:
            self._set_pending(
                state,
                "book_query",
                ["books"],
            )
            self.state_repository.save(
                state
            )
            return DialogResponse(
                action="message",
                message="Про яку саме книгу ви хочете дізнатися?",
                pending_action=state.pending_action,
                pending_slots=state.pending_slots,
            )

        book_ids = (
            self.retrieval_service
            .books_repository
            .get_book_ids_by_names(
                parsed.books
            )
        )
        books = (
            self.retrieval_service
            .books_repository
            .get_books_for_nlg(
                book_ids[:3]
            )
        )

        if not books:
            return DialogResponse(
                action="no_results",
                message="Не знайшов такої книги в базі.",
                reason="Не знайшов такої книги в базі.",
            )

        self._set_focus_books(
            state,
            book_ids[:1]
        )
        self._clear_pending(
            state
        )
        self.state_repository.save(
            state
        )

        return DialogResponse(
            action="message",
            message="Користувач запитує інформацію про книгу.",
            payload={
                "books": books
            }
        )

    def _handle_author_query(
        self,
        parsed,
        state
    ) -> DialogResponse:
        if parsed.unresolved_entities.authors:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "authors",
                parsed.unresolved_entities.authors,
            )

        authors = self._resolve_author_names(
            parsed,
            state
        )
        if not authors:
            self._set_pending(
                state,
                "author_query",
                ["authors"],
            )
            self.state_repository.save(
                state
            )
            return DialogResponse(
                action="message",
                message="Про якого саме автора ви хочете дізнатися?",
                pending_action=state.pending_action,
                pending_slots=state.pending_slots,
            )

        parsed.structured_constraints.authors = authors

        book_ids = (
            self.retrieval_service
            .books_repository
            .search_book_ids(
                parsed.structured_constraints
            )
        )
        books = (
            self.retrieval_service
            .books_repository
            .get_books(
                book_ids[:5]
            )
        )

        if not books:
            return DialogResponse(
                action="no_results",
                message="Не знайшов книг цього автора в базі.",
                reason="Не знайшов книг цього автора в базі.",
            )

        author_infos = (
            self.retrieval_service
            .books_repository
            .get_authors_by_names(
                authors
            )
        )

        state.last_mentioned_author_names = authors
        state.current_focus_author_names = authors[:1]
        if len(authors) > 1:
            self._set_pending(
                state,
                "author_query",
                ["authors"],
                {
                    "authors": authors
                }
            )
        else:
            self._clear_pending(
                state
            )
        self.state_repository.save(
            state
        )

        return DialogResponse(
            action="message",
            message=(
                "Користувач запитує інформацію про автора."
            ),
            payload={
                "authors": author_infos,
                "books": books,
            },
            pending_action=state.pending_action,
            pending_slots=state.pending_slots,
            pending_candidates=state.pending_candidates,
        )

    def _start_new_search(
        self,
        state,
    ) -> None:
        """Discard filters from the previous search, preserving dialog focus."""
        state.current_constraints = (
            StructuredConstraints()
        )
        state.current_semantic_query = (
            SemanticQuery()
        )
        self._clear_pending(
            state
        )

    @staticmethod
    def _active_constraint_fields(
        parsed,
    ) -> list[str]:
        constraints = parsed.structured_constraints
        fields = []
        for field in (
            "authors",
            "categories",
            "series",
            "publishers",
            "languages",
            "periods",
            "types",
        ):
            if getattr(constraints, field):
                fields.append(field)

        if (
            constraints.year_from is not None
            or constraints.year_to is not None
        ):
            fields.append("years")
        if (
            constraints.pages_min is not None
            or constraints.pages_max is not None
        ):
            fields.append("pages")
        if parsed.semantic_query.text:
            fields.append("semantic_query")

        return fields

    @classmethod
    def _constraint_relaxation_field(
        cls,
        utterance: str,
        allowed_fields: list[str],
    ) -> str | None:
        aliases = {
            "authors": [
                "автор", "автора", "автори", "авторів",
            ],
            "categories": [
                "жанр", "жанри", "жанрах", "жанру",
                "категорія", "категорії", "категоріях",
            ],
            "series": [
                "серія", "серії", "серіях",
            ],
            "publishers": [
                "видавництво", "видавництва", "видавництвах",
            ],
            "languages": [
                "мова", "мови", "мовах",
            ],
            "periods": [
                "період", "періоди", "періодах",
            ],
            "types": [
                "тип", "типи", "формат", "формати",
            ],
            "years": [
                "рік", "роки", "роках",
            ],
            "pages": [
                "сторінки", "сторінок", "обсяг",
            ],
            "semantic_query": [
                "опис", "тема", "настрій",
            ],
        }
        tokens = FuzzyMatcher.normalize(
            utterance
        ).split()

        for field in allowed_fields:
            field_aliases = aliases.get(field, [])
            for token in tokens:
                if any(
                    fuzz.ratio(
                        token,
                        FuzzyMatcher.normalize(alias),
                    ) >= 75
                    for alias in field_aliases
                ):
                    return field

        return None

    def _apply_constraint_relaxation(
        self,
        parsed,
        state,
        field: str,
    ) -> None:
        if field in (
            "authors",
            "categories",
            "series",
            "publishers",
            "languages",
            "periods",
            "types",
        ):
            setattr(
                state.current_constraints,
                field,
                [],
            )
        elif field == "years":
            state.current_constraints.year_from = None
            state.current_constraints.year_to = None
        elif field == "pages":
            state.current_constraints.pages_min = None
            state.current_constraints.pages_max = None
        elif field == "semantic_query":
            state.current_semantic_query = SemanticQuery()

        parsed.intent = "clarification_answer"
        parsed.structured_constraints = StructuredConstraints()
        parsed.semantic_query = SemanticQuery()
        parsed.books = []
        parsed.unresolved_entities = UnresolvedEntities()
        self._clear_pending(
            state
        )
        debug_event(
            "dm",
            f"relax constraints → removed={field}",
        )

    def _reconcile_contextual_entities(
        self,
        parsed,
        state,
    ) -> None:
        self._promote_contextual_values(
            parsed.unresolved_entities.authors,
            parsed.structured_constraints.authors,
            self._contextual_author_names(
                state
            ),
        )
        self._promote_contextual_values(
            parsed.unresolved_entities.books,
            parsed.books,
            self._contextual_book_names(
                state
            ),
        )

    def _contextual_author_names(
        self,
        state,
    ) -> list[str]:
        book_ids = list(
            dict.fromkeys(
                [
                    *state.current_focus_book_ids,
                    *state.last_liked_book_ids,
                ]
            )
        )
        book_authors = (
            self.retrieval_service
            .books_repository
            .get_author_names_for_books(
                book_ids
            )
            if book_ids
            else []
        )
        return list(
            dict.fromkeys(
                [
                    *state.current_focus_author_names,
                    *state.last_mentioned_author_names,
                    *state.pending_candidates.get(
                        "authors",
                        [],
                    ),
                    *book_authors,
                ]
            )
        )

    def _contextual_book_names(
        self,
        state,
    ) -> list[str]:
        book_ids = list(
            dict.fromkeys(
                [
                    *state.current_focus_book_ids,
                    *state.last_liked_book_ids,
                    *state.last_recommended_books[:5],
                ]
            )
        )
        books = (
            self.retrieval_service
            .books_repository
            .get_books(
                book_ids
            )
            if book_ids
            else []
        )
        return list(
            dict.fromkeys(
                [
                    *[
                        book["name"]
                        for book in books
                    ],
                    *state.pending_candidates.get(
                        "books",
                        [],
                    ),
                ]
            )
        )

    @staticmethod
    def _promote_contextual_values(
        unresolved_values: list[str],
        resolved_values: list[str],
        contextual_values: list[str],
    ) -> None:
        remaining = []
        for value in unresolved_values:
            aliases = FuzzyMatcher.alias_matches(
                value,
                contextual_values,
            )
            if aliases:
                for alias in aliases:
                    if alias not in resolved_values:
                        resolved_values.append(
                            alias
                        )
            else:
                remaining.append(
                    value
                )

        unresolved_values[:] = remaining

    def _resolve_feedback_book_ids(
        self,
        parsed,
        state
    ) -> list[str]:
        if parsed.books:
            book_ids = (
                self.retrieval_service
                .books_repository
                .get_book_ids_by_names(
                    parsed.books
                )
            )
            if book_ids:
                return book_ids

        if state.current_focus_book_ids:
            return state.current_focus_book_ids

        if state.last_selected_books:
            return state.last_selected_books

        if state.last_selected_book:
            return [
                state.last_selected_book
            ]

        return []

    def _apply_profile_cold_start_books(
        self,
        user_id: int,
        parsed,
        state,
    ):
        if (
            state.pending_action != "profile_cold_start"
            or parsed.intent != "clarification_answer"
            or not parsed.books
        ):
            return []

        book_ids = (
            self.retrieval_service
            .books_repository
            .get_book_ids_by_names(
                parsed.books
            )
        )
        if not book_ids:
            return []

        for book_id in book_ids:
            self.interaction_service.save_rating(
                user_id,
                book_id,
                2,
            )

        state.last_liked_book_ids = book_ids
        self._set_focus_books(
            state,
            book_ids[:1],
        )
        return book_ids

    @staticmethod
    def _partial_cold_start_notice(
        resolved_books: list[str],
        unresolved_books: list[str],
    ) -> str:
        resolved = ", ".join(
            f"«{name}»"
            for name in resolved_books
        )
        unresolved = ", ".join(
            f"«{name}»"
            for name in unresolved_books
        )
        return (
            f"Врахував у ваших уподобаннях: {resolved}. "
            f"Не знайшов у базі: {unresolved}. "
            "Рекомендації нижче побудовано за знайденими книгами."
        )

    def _resolve_author_names(
        self,
        parsed,
        state
    ) -> list[str]:
        authors = list(
            parsed.structured_constraints.authors
        )

        if authors:
            contextual = [
                author
                for author in authors
                if author in state.current_focus_author_names
                or author in state.last_mentioned_author_names
                or author in state.pending_candidates.get(
                    "authors",
                    []
                )
            ]
            return contextual or authors

        if (
            state.pending_action == "author_query"
            and
            state.pending_candidates.get("authors")
        ):
            matches = (
                self.retrieval_service
                .books_repository
                .filter_author_names(
                    parsed.raw_utterance,
                    state.pending_candidates["authors"]
                )
            )
            if matches:
                return matches

        if (
            self._is_implicit_author_reference(
                parsed.raw_utterance
            )
            and
            state.current_focus_author_names
        ):
            return state.current_focus_author_names

        if (
            self._is_implicit_author_reference(
                parsed.raw_utterance
            )
            and
            state.current_focus_book_ids
        ):
            return (
                self.retrieval_service
                .books_repository
                .get_author_names_for_books(
                    state.current_focus_book_ids
                )
            )

        if (
            self._is_implicit_author_reference(
                parsed.raw_utterance
            )
            and
            state.last_liked_book_ids
        ):
            return (
                self.retrieval_service
                .books_repository
                .get_author_names_for_books(
                    state.last_liked_book_ids
                )
            )

        return []

    def _unresolved_entity_response(
        self,
        entity_type: str,
        values: list[str],
    ) -> DialogResponse:
        labels = {
            "authors": ("автора", "авторів"),
            "books": ("книгу", "книг"),
            "categories": ("категорію", "категорій"),
            "series": ("серію", "серій"),
            "publishers": ("видавництво", "видавництв"),
            "languages": ("мову", "мов"),
            "periods": ("період", "періодів"),
            "types": ("тип видання", "типів видання"),
        }
        singular, plural = labels.get(
            entity_type,
            ("сутність", "сутності")
        )
        quoted_values = [
            f"«{value}»"
            for value in values
        ]
        if len(quoted_values) == 1:
            message = (
                f"Не знайшов {singular} "
                f"{quoted_values[0]} в базі."
            )
        else:
            message = (
                f"Не знайшов таких {plural}: "
                + ", ".join(quoted_values)
                + " в базі."
            )

        return DialogResponse(
            action="no_results",
            message=message,
            reason=(
                f"explicit_unresolved_{entity_type}"
            ),
            payload={
                "unresolved_entities": {
                    entity_type: values
                }
            }
        )

    @staticmethod
    def _no_results_message(
        parsed,
        fallback: str | None = None,
    ) -> str:
        constraints = parsed.structured_constraints

        if (
            len(constraints.authors) == 1
            and len(constraints.categories) == 1
            and not any(
                [
                    constraints.series,
                    constraints.publishers,
                    constraints.languages,
                    constraints.periods,
                    constraints.types,
                    constraints.year_from is not None,
                    constraints.year_to is not None,
                    constraints.pages_min is not None,
                    constraints.pages_max is not None,
                    parsed.semantic_query.text,
                ]
            )
        ):
            author = constraints.authors[0]
            category = constraints.categories[0]
            return (
                f"Не знайшов у базі книг жанру «{category}» "
                f"автора «{author}». Пошукати книги жанру "
                f"«{category}» інших авторів чи книги автора "
                f"«{author}» в інших жанрах?"
            )

        def quoted(values: list[str]) -> str:
            return ", ".join(
                f"«{value}»"
                for value in values
            )

        conditions = []
        fields = (
            ("автор", constraints.authors),
            ("жанр/категорія", constraints.categories),
            ("серія", constraints.series),
            ("видавництво", constraints.publishers),
            ("мова", constraints.languages),
            ("літературний період", constraints.periods),
            ("тип видання", constraints.types),
        )
        for label, values in fields:
            if values:
                conditions.append(
                    f"{label} — {quoted(values)}"
                )

        if constraints.year_from is not None:
            conditions.append(
                f"рік від {constraints.year_from}"
            )
        if constraints.year_to is not None:
            conditions.append(
                f"рік до {constraints.year_to}"
            )
        if constraints.pages_min is not None:
            conditions.append(
                f"сторінок від {constraints.pages_min}"
            )
        if constraints.pages_max is not None:
            conditions.append(
                f"сторінок до {constraints.pages_max}"
            )
        if parsed.semantic_query.text:
            conditions.append(
                f"опис — «{parsed.semantic_query.text}»"
            )

        if not conditions:
            return fallback or "Книг не знайдено."

        return (
            "Не знайшов у базі книг, що одночасно відповідають "
            f"умовам: {'; '.join(conditions)}. "
            "Спробувати пошук без однієї з цих умов?"
        )

    def _unresolved_recommendation_response(
        self,
        parsed,
        state,
    ) -> DialogResponse | None:
        unresolved = parsed.unresolved_entities

        if unresolved.authors:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "authors",
                unresolved.authors,
            )

        elif unresolved.books:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "books",
                unresolved.books,
            )

        elif unresolved.series:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "series",
                unresolved.series,
            )

        elif unresolved.publishers:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "publishers",
                unresolved.publishers,
            )

        elif unresolved.categories:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "categories",
                unresolved.categories,
            )

        elif unresolved.periods:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "periods",
                unresolved.periods,
            )

        elif unresolved.languages:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "languages",
                unresolved.languages,
            )

        elif unresolved.types:
            return self._metadata_suggestion_response(
                parsed,
                state,
                "types",
                unresolved.types,
            )

        return None

    def _metadata_suggestion_response(
        self,
        parsed,
        state,
        entity_type: str,
        values: list[str],
    ) -> DialogResponse:
        entity_response = self._unresolved_entity_response(
            entity_type,
            values,
        )
        suggestions = (
            self.retrieval_service
            .books_repository
            .suggest_metadata(
                entity_type,
                values,
                limit=5,
            )
        )
        if not suggestions:
            if state.pending_action == "profile_cold_start":
                message = (
                    f"{entity_response.message} "
                    "Назвіть іншу книгу з нашого каталогу або додайте "
                    "жанр чи тему, які вам подобаються."
                )
                return DialogResponse(
                    action="clarification",
                    message=message,
                    payload=entity_response.payload,
                    pending_action=state.pending_action,
                    pending_slots=state.pending_slots,
                )
            return entity_response

        state.current_constraints = merge_constraints(
            state.current_constraints,
            parsed.structured_constraints,
        )
        state.current_semantic_query = merge_semantic_query(
            state.current_semantic_query,
            parsed.semantic_query,
        )
        self._set_pending(
            state,
            "resolve_metadata",
            [entity_type],
            {entity_type: suggestions},
            resume_action=(
                "profile_cold_start"
                if state.pending_action == "profile_cold_start"
                else parsed.intent
            ),
        )
        self.state_repository.save(
            state
        )

        quoted = ", ".join(
            f"«{suggestion}»"
            for suggestion in suggestions
        )
        return DialogResponse(
            action="clarification",
            message=(
                f"{entity_response.message} "
                f"Можливо, ви мали на увазі: {quoted}?"
            ),
            payload=entity_response.payload,
            pending_action=state.pending_action,
            pending_slots=state.pending_slots,
            pending_candidates=state.pending_candidates,
        )

    def _is_implicit_author_reference(
        self,
        utterance: str
    ) -> bool:
        text = utterance.casefold()
        markers = [
            "автор",
            "автора",
            "авторка",
            "авторку",
            "його",
            "нього",
            "неї",
            "він",
            "вона",
            "доробок",
            "що ще написав",
            "що ще написала",
        ]

        return any(
            marker in text
            for marker in markers
        )

    def _set_focus_books(
        self,
        state,
        book_ids: list[str]
    ):
        state.current_focus_book_ids = book_ids
        state.last_mentioned_book_ids = book_ids
        state.current_focus_author_names = (
            self.retrieval_service
            .books_repository
            .get_author_names_for_books(
                book_ids
            )
        )

    def _set_pending(
        self,
        state,
        action: str,
        slots: list[str],
        candidates: dict[str, list[str]] | None = None,
        resume_action: str | None = None,
    ):
        state.pending_action = action
        state.pending_resume_action = resume_action
        state.pending_slots = slots
        state.pending_candidates = candidates or {}

    def _clear_pending(
        self,
        state
    ):
        state.pending_action = None
        state.pending_resume_action = None
        state.pending_slots = []
        state.pending_candidates = {}
