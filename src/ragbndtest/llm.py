"""LLM integration for RAG generation."""

import os
from typing import Optional, List
import logging

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGGenerator:
    """Generate responses using LLM with retrieved context."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        api_key: Optional[str] = None,
    ):
        """
        Initialize the RAG generator.

        Args:
            model: Name of the LLM model
            temperature: Sampling temperature
            api_key: OpenAI API key (optional, uses OPENAI_API_KEY env var by default)
        """
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

        self.model = ChatOpenAI(
            model=model,
            temperature=temperature,
        )
        self.parser = StrOutputParser()

    def generate(
        self,
        query: str,
        context: str,
        prompt_template: Optional[str] = None,
    ) -> str:
        """
        Generate a response based on the query and context.

        Args:
            query: User's query
            context: Retrieved document context
            prompt_template: Optional custom prompt template

        Returns:
            Generated response
        """
        if prompt_template is None:
            prompt_template = """You are a helpful assistant that answers questions based on the provided context.

Context:
{context}

Question: {question}

Answer:"""

        prompt = ChatPromptTemplate.from_template(prompt_template)
        chain = prompt | self.model | self.parser

        logger.info(f"Generating response for query: {query[:50]}...")
        response = chain.invoke({"context": context, "question": query})
        return response

    def generate_with_sources(
        self,
        query: str,
        context: str,
        sources: List[str],
        prompt_template: Optional[str] = None,
    ) -> str:
        """
        Generate a response with source citations.

        Args:
            query: User's query
            context: Retrieved document context
            sources: List of source file paths
            prompt_template: Optional custom prompt template

        Returns:
            Generated response with source citations
        """
        if prompt_template is None:
            prompt_template = """You are a helpful assistant that answers questions based on the provided context.

Context:
{context}

Question: {question}

Answer:"""

        prompt = ChatPromptTemplate.from_template(prompt_template)
        chain = prompt | self.model | self.parser

        logger.info(f"Generating response with sources for query: {query[:50]}...")
        response = chain.invoke({"context": context, "question": query})

        # Add sources to the response
        if sources:
            response += "\n\nSources:\n"
            for i, source in enumerate(sources, 1):
                response += f"{i}. {source}\n"

        return response


class StreamingRAGGenerator(RAGGenerator):
    """Streaming RAG generator for real-time output."""

    def generate_stream(self, query: str, context: str, prompt_template: Optional[str] = None):
        """
        Generate a streaming response.

        Args:
            query: User's query
            context: Retrieved document context
            prompt_template: Optional custom prompt template

        Yields:
            Response chunks
        """
        if prompt_template is None:
            prompt_template = """You are a helpful assistant that answers questions based on the provided context.

Context:
{context}

Question: {question}

Answer:"""

        prompt = ChatPromptTemplate.from_template(prompt_template)
        chain = prompt | self.model | self.parser

        logger.info(f"Generating streaming response for query: {query[:50]}...")

        for chunk in chain.stream({"context": context, "question": query}):
            yield chunk


class RAGChain:
    """Complete RAG chain combining retriever and generator."""

    def __init__(
        self,
        retriever: "RAGRetriever",
        generator: RAGGenerator,
        include_sources: bool = True,
    ):
        """
        Initialize the RAG chain.

        Args:
            retriever: RAGRetriever instance
            generator: RAGGenerator instance
            include_sources: Whether to include source citations
        """
        self.retriever = retriever
        self.generator = generator
        self.include_sources = include_sources

    def invoke(self, query: str, **kwargs) -> str:
        """
        Invoke the RAG chain.

        Args:
            query: User's query
            **kwargs: Additional parameters for retrieval/generation

        Returns:
            Generated response
        """
        # Retrieve context
        docs = self.retriever.retrieve(query, **kwargs)
        context = self.retriever.format_retrieved_docs(docs)

        # Extract sources
        sources = []
        if self.include_sources:
            for doc in docs:
                if "source" in doc.metadata:
                    sources.append(doc.metadata["source"])

        # Generate response
        if sources and self.include_sources:
            response = self.generator.generate_with_sources(
                query, context, sources, **kwargs
            )
        else:
            response = self.generator.generate(query, context, **kwargs)

        return response

    def invoke_stream(self, query: str, **kwargs):
        """
        Invoke the RAG chain with streaming.

        Args:
            query: User's query
            **kwargs: Additional parameters for retrieval/generation

        Yields:
            Response chunks
        """
        # Retrieve context
        docs = self.retriever.retrieve(query, **kwargs)
        context = self.retriever.format_retrieved_docs(docs)

        # Stream response
        for chunk in response := self.generator.generate_stream(query, context, **kwargs):
            yield chunk
