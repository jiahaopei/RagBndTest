"""Document loader for local directory knowledge base."""

import os
from pathlib import Path
from typing import List, Optional, Iterator
import logging

from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredMarkdownLoader,
    PyPDFLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LocalDirectoryLoader:
    """Load documents from a local directory."""

    SUPPORTED_EXTENSIONS = {
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
    }

    def __init__(self, directory: str, recursive: bool = True):
        """
        Initialize the loader.

        Args:
            directory: Path to the directory containing documents
            recursive: Whether to search subdirectories recursively
        """
        self.directory = Path(directory)
        self.recursive = recursive

        if not self.directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        if not self.directory.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {directory}")

    def get_file_paths(self) -> List[Path]:
        """Get all supported file paths in the directory."""
        files = []

        if self.recursive:
            pattern = "**/*"
        else:
            pattern = "*"

        for file_path in self.directory.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                files.append(file_path)

        logger.info(f"Found {len(files)} supported documents in {self.directory}")
        return files

    def load(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
        """
        Load all documents from the directory.

        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Number of characters to overlap between chunks

        Returns:
            List of Document objects
        """
        all_documents = []
        file_paths = self.get_file_paths()

        for file_path in file_paths:
            try:
                loader_class = self.SUPPORTED_EXTENSIONS[file_path.suffix.lower()]
                loader = loader_class(str(file_path))

                # Load and add metadata
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = str(file_path)
                    doc.metadata["filename"] = file_path.name
                    doc.metadata["extension"] = file_path.suffix.lower()
                all_documents.extend(docs)

                logger.info(f"Loaded {len(docs)} documents from {file_path.name}")
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
                continue

        return all_documents

    def load_lazy(self) -> Iterator[List[Document]]:
        """
        Load documents lazily (one file at a time).

        Yields:
            List of Document objects for each file
        """
        file_paths = self.get_file_paths()

        for file_path in file_paths:
            try:
                loader_class = self.SUPPORTED_EXTENSIONS[file_path.suffix.lower()]
                loader = loader_class(str(file_path))

                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = str(file_path)
                    doc.metadata["filename"] = file_path.name
                    doc.metadata["extension"] = file_path.suffix.lower()

                logger.info(f"Loaded {len(docs)} documents from {file_path.name}")
                yield docs
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
                continue


def load_documents(directory: str, recursive: bool = True) -> List[Document]:
    """
    Convenience function to load documents from a directory.

    Args:
        directory: Path to the directory
        recursive: Whether to search subdirectories

    Returns:
        List of Document objects
    """
    loader = LocalDirectoryLoader(directory, recursive)
    return loader.load()
