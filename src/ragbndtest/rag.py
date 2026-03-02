"""Main RAG implementation."""

from typing import List, Optional
import logging

from langchain_core.documents import Document

from .config import RAGConfig
from .document_loader import LocalDirectoryLoader
from .vector_store import VectorStore, ChromaVectorStore
from .retriever import RAGRetriever
from .llm import RAGGenerator, StreamingRAGGenerator, RAGChain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAG:
    """Main RAG class combining all components."""

    def __init__(self, config: Optional[RAGConfig] = None):
        """
        Initialize the RAG system.

        Args:
            config: RAGConfig instance (optional, loads from env by default)
        """
        self.config = config or RAGConfig.from_env()
        self.loader: Optional[LocalDirectoryLoader] = None
        self.vector_store: Optional[VectorStore] = None
        self.retriever: Optional[RAGRetriever] = None
        self.generator: Optional[RAGGenerator] = None
        self.chain: Optional[RAGChain] = None

        self._initialized = False

    def initialize(self) -> None:
        """Initialize all RAG components."""
        if self._initialized:
            logger.info("RAG already initialized")
            return

        logger.info("Initializing RAG system...")

        # Initialize document loader
        self.loader = LocalDirectoryLoader(
            directory=self.config.document_loader.directory,
            recursive=self.config.document_loader.recursive,
        )

        # Initialize vector store
        if self.config.vector_store.type == "chroma":
            self.vector_store = ChromaVectorStore(
                collection_name="rag_documents",
                persist_directory=self.config.vector_store.store_path,
            )
        else:
            self.vector_store = VectorStore(
                embedding_model=self.config.vector_store.embedding_model,
                store_path=self.config.vector_store.store_path,
            )

        # Initialize generator
        if self.config.llm.streaming:
            self.generator = StreamingRAGGenerator(
                model=self.config.llm.model,
                temperature=self.config.llm.temperature,
                api_key=self.config.llm.api_key,
            )
        else:
            self.generator = RAGGenerator(
                model=self.config.llm.model,
                temperature=self.config.llm.temperature,
                api_key=self.config.llm.api_key,
            )

        self._initialized = True
        logger.info("RAG system initialized")

    def index_documents(self, documents: Optional[List[Document]] = None) -> None:
        """
        Index documents into the vector store.

        Args:
            documents: Optional list of documents to index. If None, loads from configured directory.
        """
        if not self._initialized:
            self.initialize()

        if documents is None:
            logger.info("Loading documents from configured directory...")
            documents = self.loader.load()

        logger.info(f"Indexing {len(documents)} documents...")
        self.vector_store.from_documents(documents)

        # Save vector store if path is configured
        if self.config.vector_store.store_path:
            self.vector_store.save()

        # Initialize retriever with the vector store
        self.retriever = RAGRetriever(
            self.vector_store,
            search_kwargs={"k": self.config.retriever.search_k},
        )

        # Initialize chain
        self.chain = RAGChain(
            retriever=self.retriever,
            generator=self.generator,
        )

        logger.info("Documents indexed successfully")

    def load_index(self) -> None:
        """Load existing vector store index."""
        if not self._initialized:
            self.initialize()

        if not self.config.vector_store.store_path:
            raise ValueError("Vector store path not configured")

        logger.info(f"Loading index from {self.config.vector_store.store_path}...")
        self.vector_store.load()

        # Initialize retriever with the vector store
        self.retriever = RAGRetriever(
            self.vector_store,
            search_kwargs={"k": self.config.retriever.search_k},
        )

        # Initialize chain
        self.chain = RAGChain(
            retriever=self.retriever,
            generator=self.generator,
        )

        logger.info("Index loaded successfully")

    def query(self, query: str, **kwargs) -> str:
        """
        Query the RAG system.

        Args:
            query: User's query
            **kwargs: Additional parameters

        Returns:
            Generated response
        """
        if self.retriever is None or self.generator is None:
            raise ValueError("RAG not initialized. Call index_documents() or load_index() first.")

        # Use the chain if available
        if self.chain is not None:
            return self.chain.invoke(query, **kwargs)

        # Otherwise, manually retrieve and generate
        docs = self.retriever.retrieve(query, **kwargs)
        context = self.retriever.format_retrieved_docs(docs)
        return self.generator.generate(query, context, **kwargs)

    def query_stream(self, query: str, **kwargs):
        """
        Query the RAG system with streaming output.

        Args:
            query: User's query
            **kwargs: Additional parameters

        Yields:
            Response chunks
        """
        if self.retriever is None or self.generator is None:
            raise ValueError("RAG not initialized. Call index_documents() or load_index() first.")

        if not isinstance(self.generator, StreamingRAGGenerator):
            raise ValueError("Streaming generator not configured")

        docs = self.retriever.retrieve(query, **kwargs)
        context = self.retriever.format_retrieved_docs(docs)

        for chunk in self.generator.generate_stream(query, context, **kwargs):
            yield chunk

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the existing index.

        Args:
            documents: List of documents to add
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        self.vector_store.add_documents(documents)

        if self.config.vector_store.store_path:
            self.vector_store.save()

        logger.info(f"Added {len(documents)} documents to index")


def create_rag(config: Optional[RAGConfig] = None) -> RAG:
    """
    Create a RAG instance.

    Args:
        config: Optional RAGConfig instance

    Returns:
        RAG instance
    """
    return RAG(config)
