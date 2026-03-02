"""Retriever implementation for RAG."""

from typing import List, Optional, Any
import logging

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from .vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGRetriever:
    """Retriever for fetching relevant documents."""

    def __init__(self, vector_store: VectorStore, search_kwargs: Optional[dict] = None):
        """
        Initialize the retriever.

        Args:
            vector_store: VectorStore instance
            search_kwargs: Additional search parameters
        """
        self.vector_store = vector_store
        self.search_kwargs = search_kwargs or {"k": 4}

    def retrieve(self, query: str, **kwargs) -> List[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query
            **kwargs: Override search parameters

        Returns:
            List of relevant Document objects
        """
        search_params = {**self.search_kwargs, **kwargs}
        k = search_params.get("k", 4)

        logger.info(f"Retrieving {k} documents for query: {query[:50]}...")
        results = self.vector_store.similarity_search(query, k=k)
        return results

    def retrieve_with_scores(self, query: str, **kwargs) -> List[tuple[Document, float]]:
        """
        Retrieve relevant documents with similarity scores.

        Args:
            query: Search query
            **kwargs: Override search parameters

        Returns:
            List of (Document, score) tuples
        """
        search_params = {**self.search_kwargs, **kwargs}
        k = search_params.get("k", 4)

        logger.info(f"Retrieving {k} documents with scores for query: {query[:50]}...")
        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results

    def retrieve_diverse(self, query: str, **kwargs) -> List[Document]:
        """
        Retrieve diverse relevant documents using MMR.

        Args:
            query: Search query
            **kwargs: Override search parameters

        Returns:
            List of diverse Document objects
        """
        search_params = {**self.search_kwargs, **kwargs}
        k = search_params.get("k", 4)
        fetch_k = search_params.get("fetch_k", 20)

        logger.info(f"Retrieving {k} diverse documents for query: {query[:50]}...")
        results = self.vector_store.max_marginal_relevance_search(
            query, k=k, fetch_k=fetch_k
        )
        return results

    def format_retrieved_docs(
        self, docs: List[Document], with_metadata: bool = True
    ) -> str:
        """
        Format retrieved documents into a string.

        Args:
            docs: List of Document objects
            with_metadata: Whether to include metadata

        Returns:
            Formatted string of documents
        """
        formatted = []
        for i, doc in enumerate(docs, 1):
            text = doc.page_content
            if with_metadata and doc.metadata:
                source = doc.metadata.get("source", "unknown")
                formatted.append(f"[Document {i}] Source: {source}\n{text}")
            else:
                formatted.append(f"[Document {i}]\n{text}")
        return "\n\n".join(formatted)

    def get_context_for_query(self, query: str, **kwargs) -> str:
        """
        Get formatted context string for a query.

        Args:
            query: Search query
            **kwargs: Search parameters

        Returns:
            Formatted context string
        """
        docs = self.retrieve(query, **kwargs)
        return self.format_retrieved_docs(docs)


class LangChainRetriever(BaseRetriever):
    """LangChain compatible retriever wrapper."""

    def __init__(self, rag_retriever: RAGRetriever):
        """
        Initialize the LangChain retriever.

        Args:
            rag_retriever: RAGRetriever instance
        """
        super().__init__()
        self.rag_retriever = rag_retriever

    def _get_relevant_documents(self, query: str) -> List[Document]:
        """
        Get relevant documents for a query.

        Args:
            query: Search query

        Returns:
            List of relevant Document objects
        """
        return self.rag_retriever.retrieve(query)
