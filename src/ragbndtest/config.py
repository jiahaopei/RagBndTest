"""Configuration management for RAG."""

import os
from pathlib import Path
from typing import Optional
import logging

from dotenv import load_dotenv
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreConfig(BaseModel):
    """Configuration for vector store."""

    type: str = Field(default="faiss", description="Vector store type: 'faiss' or 'chroma'")
    store_path: Optional[str] = Field(default=None, description="Path to save/load vector store")
    embedding_model: str = Field(default="text-embedding-ada-002", description="OpenAI embedding model")


class RetrieverConfig(BaseModel):
    """Configuration for retriever."""

    search_k: int = Field(default=4, description="Number of documents to retrieve")
    fetch_k: int = Field(default=20, description="Number of documents to fetch for MMR")
    use_mmr: bool = Field(default=False, description="Whether to use MMR for diversity")


class LLMConfig(BaseModel):
    """Configuration for LLM."""

    model: str = Field(default="gpt-3.5-turbo", description="OpenAI model name")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    api_key: Optional[str] = Field(default=None, description="OpenAI API key")
    streaming: bool = Field(default=False, description="Enable streaming output")


class DocumentLoaderConfig(BaseModel):
    """Configuration for document loader."""

    directory: str = Field(default="data/docs", description="Directory containing documents")
    recursive: bool = Field(default=True, description="Search subdirectories recursively")
    chunk_size: int = Field(default=1000, description="Text chunk size")
    chunk_overlap: int = Field(default=200, description="Text chunk overlap")


class RAGConfig(BaseModel):
    """Complete RAG configuration."""

    document_loader: DocumentLoaderConfig = Field(default_factory=DocumentLoaderConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> "RAGConfig":
        """
        Load configuration from environment variables.

        Args:
            env_file: Path to .env file (optional)

        Returns:
            RAGConfig instance
        """
        if env_file:
            load_dotenv(env_file)
            logger.info(f"Loaded environment from {env_file}")
        else:
            # Try to load .env from common locations
            dotfiles = [
                ".env",
                os.path.join(os.getcwd(), ".env"),
                os.path.join(os.path.dirname(__file__), "../../.env"),
            ]
            for dotfile in dotfiles:
                if os.path.exists(dotfile):
                    load_dotenv(dotfile)
                    logger.info(f"Loaded environment from {dotfile}")
                    break

        return cls(
            document_loader=DocumentLoaderConfig(
                directory=os.getenv("DOCS_DIR", "data/docs"),
                recursive=os.getenv("DOCS_RECURSIVE", "true").lower() == "true",
                chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            ),
            vector_store=VectorStoreConfig(
                type=os.getenv("VECTOR_STORE_TYPE", "faiss"),
                store_path=os.getenv("VECTOR_STORE_PATH"),
                embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002"),
            ),
            retriever=RetrieverConfig(
                search_k=int(os.getenv("RETRIEVER_K", "4")),
                fetch_k=int(os.getenv("RETRIEVER_FETCH_K", "20")),
                use_mmr=os.getenv("USE_MMR", "false").lower() == "true",
            ),
            llm=LLMConfig(
                model=os.getenv("LLM_MODEL", "gpt-3.5-turbo"),
                temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
                api_key=os.getenv("OPENAI_API_KEY"),
                streaming=os.getenv("LLM_STREAMING", "false").lower() == "true",
            ),
        )

    @classmethod
    def from_yaml(cls, yaml_file: str) -> "RAGConfig":
        """
        Load configuration from a YAML file.

        Args:
            yaml_file: Path to YAML configuration file

        Returns:
            RAGConfig instance
        """
        import yaml

        with open(yaml_file, "r") as f:
            data = yaml.safe_load(f)

        return cls(**data)

    def to_yaml(self, yaml_file: str) -> None:
        """
        Save configuration to a YAML file.

        Args:
            yaml_file: Path to save the configuration
        """
        import yaml

        with open(yaml_file, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)

        logger.info(f"Saved configuration to {yaml_file}")

    def validate_config(self) -> bool:
        """
        Validate the configuration.

        Returns:
            True if configuration is valid

        Raises:
            ValueError: If configuration is invalid
        """
        # Validate document directory exists
        if not os.path.exists(self.document_loader.directory):
            raise ValueError(
                f"Document directory does not exist: {self.document_loader.directory}"
            )

        # Validate API key is set
        if not self.llm.api_key and not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OpenAI API key not set. Set OPENAI_API_KEY environment variable or llm.api_key in config."
            )

        logger.info("Configuration validated successfully")
        return True


def get_config(env_file: Optional[str] = None) -> RAGConfig:
    """
    Get RAG configuration.

    Args:
        env_file: Path to .env file (optional)

    Returns:
        RAGConfig instance
    """
    return RAGConfig.from_env(env_file)
