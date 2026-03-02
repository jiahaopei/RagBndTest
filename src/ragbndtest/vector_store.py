"""Vector store implementation for RAG."""

import os
from pathlib import Path
from typing import List, Optional, Any
import logging

import faiss
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """Vector store for document embeddings."""

    def __init__(
        self,
        embedding_model: Optional[str] = None,
        store_path: Optional[str] = None,
    ):
        """
        Initialize the vector store.

        Args:
            embedding_model: Name of the embedding model (default: text-embedding-ada-002)
            store_path: Path to save/load the vector store
        """
        self.embedding_model = embedding_model or "text-embedding-ada-002"
        self.store_path = store_path
        self.embeddings = OpenAIEmbeddings(model=self.embedding_model)
        self.vector_store: Optional[FAISS] = None

    def from_documents(self, documents: List[Document]) -> FAISS:
        """
        Create vector store from documents.

        Args:
            documents: List of Document objects

        Returns:
            FAISS vector store
        """
        logger.info(f"Creating vector store from {len(documents)} documents...")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        return self.vector_store

    def from_texts(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> FAISS:
        """
        Create vector store from texts.

        Args:
            texts: List of text strings
            metadatas: Optional list of metadata dictionaries

        Returns:
            FAISS vector store
        """
        logger.info(f"Creating vector store from {len(texts)} texts...")
        self.vector_store = FAISS.from_texts(texts, self.embeddings, metadatas)
        return self.vector_store

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to existing vector store.

        Args:
            documents: List of Document objects
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call from_documents() first.")

        logger.info(f"Adding {len(documents)} documents to vector store...")
        self.vector_store.add_documents(documents)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """
        Search for similar documents.

        Args:
            query: Search query
            k: Number of results to return
            filter: Optional metadata filter

        Returns:
            List of similar Document objects
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")

        results = self.vector_store.similarity_search(query, k=k, filter=filter)
        return results

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> List[tuple[Document, float]]:
        """
        Search for similar documents with similarity scores.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of (Document, score) tuples
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")

        results = self.vector_store.similarity_search_with_score(query, k=k)
        return results

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
    ) -> List[Document]:
        """
        Search for diverse similar documents using MMR.

        Args:
            query: Search query
            k: Number of results to return
            fetch_k: Number of documents to fetch for diversity

        Returns:
            List of diverse Document objects
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")

        results = self.vector_store.max_marginal_relevance_search(
            query, k=k, fetch_k=fetch_k
        )
        return results

    def save(self, path: Optional[str] = None) -> None:
        """
        Save the vector store to disk.

        Args:
            path: Path to save the store (uses self.store_path if not provided)
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")

        save_path = path or self.store_path
        if save_path is None:
            raise ValueError("No save path specified.")

        logger.info(f"Saving vector store to {save_path}...")
        self.vector_store.save_local(save_path)

    def load(self, path: Optional[str] = None) -> FAISS:
        """
        Load the vector store from disk.

        Args:
            path: Path to load the store from (uses self.store_path if not provided)

        Returns:
            Loaded FAISS vector store
        """
        load_path = path or self.store_path
        if load_path is None:
            raise ValueError("No load path specified.")

        logger.info(f"Loading vector store from {load_path}...")
        self.vector_store = FAISS.load_local(
            load_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        return self.vector_store


class ChromaVectorStore:
    """ChromaDB vector store implementation."""

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: Optional[str] = None,
    ):
        """
        Initialize the ChromaDB vector store.

        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.vector_store = None

        from langchain_community.vectorstores import Chroma
        from langchain_openai import OpenAIEmbeddings

        self.embeddings = OpenAIEmbeddings()
        self.Chroma = Chroma

    def from_documents(self, documents: List[Document]) -> Any:
        """
        Create vector store from documents.

        Args:
            documents: List of Document objects

        Returns:
            ChromaDB vector store
        """
        logger.info(f"Creating ChromaDB store from {len(documents)} documents...")
        self.vector_store = self.Chroma.from_documents(
            documents,
            self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory,
        )
        return self.vector_store

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """
        Search for similar documents.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of similar Document objects
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")

        results = self.vector_store.similarity_search(query, k=k)
        return results

    def persist(self) -> None:
        """Persist the database to disk."""
        if self.vector_store is None:
            raise ValueError("Vector store not initialized.")

        if self.persist_directory:
            logger.info(f"Persisting ChromaDB to {self.persist_directory}...")
            self.vector_store.persist()
