from typing import Optional

import chromadb

from RAG.debug import debug_event


class ChromaRepository:

    def __init__(
        self,
        chroma_path: str,
        persist_user_profiles: bool = True,
    ):

        self.client = chromadb.PersistentClient(
            path=chroma_path
        )

        self.books_collection = (
            self.client.get_collection(
                "books"
            )
        )

        self.persist_user_profiles = (
            persist_user_profiles
        )
        self._user_embeddings = {}
        self.users_collection = (
            self.client.get_or_create_collection(
                "users"
            )
            if persist_user_profiles
            else None
        )

    # -----------------------------
    # BOOK SEARCH
    # -----------------------------

    def semantic_search(
        self,
        query_text: str,
        candidate_book_ids: Optional[list[str]] = None,
        top_k: int = 20
    ):

        if not query_text:
            return []

        scope = (
            len(candidate_book_ids)
            if candidate_book_ids
            else "all"
        )
        candidate_set = (
            set(candidate_book_ids)
            if candidate_book_ids
            else None
        )
        if candidate_set:
            results = self.books_collection.query(
                query_texts=[query_text],
                n_results=self.books_collection.count(),
            )
        else:
            results = self.books_collection.query(
                query_texts=[query_text],
                n_results=top_k,
            )

        ids = results["ids"][0]
        distances = results["distances"][0]

        books = [
            {
                "id": book_id,
                "distance": distance
            }
            for book_id, distance
            in zip(ids, distances)
            if (
                candidate_set is None
                or book_id in candidate_set
            )
        ]

        books.sort(
            key=lambda x: x["distance"]
        )

        debug_event(
            "chroma",
            (
                f"semantic query → scope={scope}, top_k={top_k}, "
                f"results={len(books[:top_k])}"
            ),
        )

        return books[:top_k]

    # -----------------------------
    # EMBEDDINGS
    # -----------------------------

    def get_book_embeddings(
        self,
        book_ids: list[str]
    ):

        if not book_ids:
            return {}

        debug_event(
            "chroma",
            f"load book embeddings → count={len(book_ids)}",
        )

        result = self.books_collection.get(
            ids=book_ids,
            include=["embeddings"]
        )

        return {
            book_id: embedding
            for book_id, embedding
            in zip(
                result["ids"],
                result["embeddings"]
            )
        }
    

    def query_by_embedding(
        self,
        embedding,
        top_k: int = 20
    ):

        result = (
            self.books_collection.query(
                query_embeddings=[
                    embedding
                ],
                n_results=top_k
            )
        )

        neighbours = [
            {
                "id": book_id,
                "distance": distance
            }
            for (
                book_id,
                distance
            )
            in zip(
                result["ids"][0],
                result["distances"][0]
            )
        ]
        debug_event(
            "chroma",
            f"vector query → top_k={top_k}, results={len(neighbours)}",
        )
        return neighbours
    

    def recommend_similar_book(
        self,
        book_id: str,
        top_k: int = 20
    ):

        result = self.books_collection.get(
            ids=[book_id],
            include=["embeddings"]
        )

        if not result["ids"]:
            return []

        embedding = (
            result["embeddings"][0]
        )

        neighbours = (
            self.query_by_embedding(
                embedding,
                top_k=top_k + 1
            )
        )

        neighbours = [
            item
            for item in neighbours
            if item["id"] != book_id
        ]

        return neighbours[:top_k]


    # -----------------------------
    # USER PROFILE
    # -----------------------------

    def get_user_embedding(
        self,
        user_id: int
    ):
        if not self.persist_user_profiles:
            embedding = self._nonzero_embedding_or_none(
                self._user_embeddings.get(
                    user_id
                )
            )
            debug_event(
                "profile",
                f"load user embedding ✓ found={'yes' if embedding is not None else 'no'}",
            )
            return embedding

        result = self.users_collection.get(
            ids=[str(user_id)],
            include=["embeddings"]
        )

        if not result["ids"]:
            debug_event(
                "profile",
                "load user embedding ✓ found=no",
            )
            return None

        embedding = self._nonzero_embedding_or_none(
            result["embeddings"][0]
        )
        if embedding is None:
            self.users_collection.delete(
                ids=[str(user_id)]
            )

        debug_event(
            "profile",
            f"load user embedding ✓ found={'yes' if embedding is not None else 'no'}",
        )

        return embedding

    @staticmethod
    def _nonzero_embedding_or_none(
        embedding
    ):
        if embedding is None:
            return None

        if not any(
            float(value) != 0.0
            for value in embedding
        ):
            return None

        return embedding

    def upsert_user_embedding(
        self,
        user_id: int,
        embedding: list[float]
    ):
        if not self.persist_user_profiles:
            self._user_embeddings[user_id] = list(
                embedding
            )
            return

        self.users_collection.upsert(
            ids=[str(user_id)],
            embeddings=[embedding]
        )
        debug_event(
            "profile",
            f"user embedding saved → dim={len(embedding)}",
        )

    def reset_user_embedding(
        self,
        user_id: int
    ):
        if not self.persist_user_profiles:
            self._user_embeddings.pop(
                user_id,
                None,
            )
            return

        self.users_collection.delete(
            ids=[str(user_id)]
        )
        debug_event(
            "profile",
            "user embedding removed",
        )
